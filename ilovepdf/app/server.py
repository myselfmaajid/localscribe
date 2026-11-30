"""FastAPI backend for LocalPDF OCR Studio.

Provides asynchronous PDF/image-to-Word OCR conversion, persistent job storage,
inline page block editing, side-by-side preview images, and DOCX/TXT/MD exports.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

from app.docx_builder import build_docx_bytes, build_markdown, build_txt
from app.ocr_engine import check_capabilities, process_document

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
DATA_DIR = APP_DIR / "data"
JOBS_DIR = DATA_DIR / "jobs"
UPLOADS_DIR = DATA_DIR / "uploads"

for _d in (STATIC_DIR, DATA_DIR, JOBS_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}

app = FastAPI(title="LocalPDF OCR Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_JOB_LOCK = threading.Lock()
_EXECUTOR = ThreadPoolExecutor(max_workers=2)


# ---------------------------------------------------------------------------
# Atomic JSON job persistence
# ---------------------------------------------------------------------------

def _job_file(job_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", job_id)
    return JOBS_DIR / f"{safe}.json"


def _job_work_dir(job_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", job_id)
    return UPLOADS_DIR / safe


def _save_job(job: dict[str, Any]) -> None:
    path = _job_file(job["id"])
    tmp = path.with_suffix(".json.tmp")
    with _JOB_LOCK:
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)


def _load_job(job_id: str) -> Optional[dict[str, Any]]:
    path = _job_file(job_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _list_jobs() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for p in JOBS_DIR.glob("*.json"):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            items.append(
                {
                    "id": j["id"],
                    "filename": j.get("filename", "document.pdf"),
                    "status": j.get("status", "unknown"),
                    "progress": j.get("progress", 0),
                    "message": j.get("message", ""),
                    "created_at": j.get("created_at", 0),
                    "page_count": j.get("page_count", 0),
                    "ocr_pages": j.get("ocr_pages", 0),
                    "digital_pages": j.get("digital_pages", 0),
                    "word_count": j.get("word_count", 0),
                    "ocr_engine": j.get("ocr_engine", "windows_ocr"),
                    "mode": j.get("mode", "auto"),
                    "error": j.get("error"),
                }
            )
        except Exception:
            continue
    items.sort(key=lambda x: x.get("created_at", 0), reverse=True)
    return items


def _recover_interrupted_jobs() -> None:
    for p in JOBS_DIR.glob("*.json"):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            if j.get("status") in ("queued", "processing"):
                j["status"] = "failed"
                j["error"] = "Interrupted by server restart. Please re-upload to convert."
                j["message"] = "Interrupted"
                _save_job(j)
        except Exception:
            continue


_recover_interrupted_jobs()


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

def _run_conversion_job(
    job_id: str,
    input_path: Path,
    work_dir: Path,
    mode: str,
    ocr_engine: str,
    language: str,
    dpi: int,
    enhance_scan: bool,
    deskew: bool,
    gemini_api_key: Optional[str],
) -> None:
    job = _load_job(job_id)
    if not job:
        return

    t0 = time.time()
    job["status"] = "processing"
    job["progress"] = 2
    job["message"] = "Starting document analysis..."
    _save_job(job)

    def on_progress(pct: int, msg: str) -> None:
        cur = _load_job(job_id)
        if not cur:
            return
        cur["progress"] = max(0, min(99, int(pct)))
        cur["message"] = msg
        _save_job(cur)

    try:
        pages = process_document(
            input_path=input_path,
            work_dir=work_dir,
            mode=mode,
            ocr_engine=ocr_engine,
            language=language,
            dpi=dpi,
            enhance_scan=enhance_scan,
            deskew=deskew,
            gemini_api_key=gemini_api_key,
            progress_cb=on_progress,
        )
        page_dicts = [p.to_dict() for p in pages]
        ocr_pages = sum(1 for p in pages if p.method_used != "digital")
        digital_pages = sum(1 for p in pages if p.method_used == "digital")
        total_words = sum(len(p.raw_text.split()) for p in pages)

        cur = _load_job(job_id) or job
        cur["status"] = "completed"
        cur["progress"] = 100
        cur["message"] = f"Done in {time.time() - t0:.1f}s — {len(pages)} page(s), {total_words:,} words extracted."
        cur["elapsed_seconds"] = round(time.time() - t0, 2)
        cur["page_count"] = len(pages)
        cur["ocr_pages"] = ocr_pages
        cur["digital_pages"] = digital_pages
        cur["word_count"] = total_words
        cur["pages"] = page_dicts
        cur["error"] = None
        _save_job(cur)
    except Exception as exc:
        cur = _load_job(job_id) or job
        cur["status"] = "failed"
        cur["progress"] = 0
        cur["message"] = "Conversion failed"
        cur["error"] = str(exc)
        _save_job(cur)


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class BlockUpdate(BaseModel):
    kind: str = "paragraph"
    text: str = ""
    bold: bool = False
    italic: bool = False
    underline: bool = False
    font_name: str = ""
    font_size: float = 11.0
    color: str = "#000000"
    align: str = ""
    direction: str = ""
    space_before: float = 0.0
    space_after: float = 4.0
    line_spacing: float = 1.15
    left_indent_in: float = 0.0
    right_indent_in: float = 0.0
    first_line_indent_in: float = 0.0
    height_pt: float = 0.0
    runs: list[dict[str, Any]] = []
    rows: list[list[Any]] = []
    col_widths_pct: list[float] = []
    bordered: bool = True


class PageUpdateRequest(BaseModel):
    blocks: list[BlockUpdate]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "capabilities": check_capabilities()}


@app.post("/api/convert")
async def convert_file(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    ocr_engine: str = Form("windows_ocr"),
    language: str = Form("en-US"),
    dpi: int = Form(250),
    enhance_scan: bool = Form(True),
    deskew: bool = Form(True),
    gemini_api_key: Optional[str] = Form(None),
) -> dict[str, Any]:
    orig_name = file.filename or "document.pdf"
    suffix = Path(orig_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Supported: PDF, PNG, JPG, WEBP, TIFF, BMP.",
        )

    if mode not in ("auto", "force_ocr", "digital_only"):
        mode = "auto"
    if ocr_engine not in ("windows_ocr", "rapidocr", "gemini"):
        ocr_engine = "windows_ocr"
    dpi = max(120, min(400, int(dpi)))

    job_id = uuid.uuid4().hex[:12]
    work_dir = _job_work_dir(job_id)
    work_dir.mkdir(parents=True, exist_ok=True)

    safe_stem = re.sub(r"[^a-zA-Z0-9._ -]", "_", Path(orig_name).stem).strip() or "document"
    input_path = work_dir / f"source{suffix}"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    input_path.write_bytes(content)

    job = {
        "id": job_id,
        "filename": orig_name,
        "stem": safe_stem,
        "status": "queued",
        "progress": 0,
        "message": "Queued for conversion...",
        "created_at": time.time(),
        "mode": mode,
        "ocr_engine": ocr_engine,
        "language": language,
        "dpi": dpi,
        "enhance_scan": enhance_scan,
        "deskew": deskew,
        "page_count": 0,
        "ocr_pages": 0,
        "digital_pages": 0,
        "word_count": 0,
        "pages": [],
        "error": None,
    }
    _save_job(job)

    _EXECUTOR.submit(
        _run_conversion_job,
        job_id,
        input_path,
        work_dir,
        mode,
        ocr_engine,
        language,
        dpi,
        enhance_scan,
        deskew,
        gemini_api_key,
    )

    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs")
async def list_jobs() -> dict[str, Any]:
    return {"jobs": _list_jobs()}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job = _load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.put("/api/jobs/{job_id}/pages/{page_number}")
async def update_page_blocks(
    job_id: str,
    page_number: int,
    body: PageUpdateRequest,
) -> dict[str, Any]:
    job = _load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    pages = job.get("pages", [])
    target = next((p for p in pages if p.get("page_number") == page_number), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Page {page_number} not found.")

    new_blocks = [b.model_dump() for b in body.blocks]
    target["blocks"] = new_blocks

    # Recompute raw_text and word count
    parts: list[str] = []
    for b in new_blocks:
        if b["kind"] == "spacer":
            continue
        if b["kind"] in ("table", "layout_grid") and b.get("rows"):
            parts.append(
                "\n".join(
                    " | ".join(
                        (c.get("text", "") if isinstance(c, dict) else str(c or "")).strip()
                        for c in r
                    )
                    for r in b["rows"]
                )
            )
        elif b.get("text", "").strip():
            parts.append(b["text"].strip())
    target["raw_text"] = "\n\n".join(parts)
    target["char_count"] = len(target["raw_text"])

    job["word_count"] = sum(len((p.get("raw_text") or "").split()) for p in pages)
    _save_job(job)
    return {"status": "saved", "word_count": job["word_count"], "page": target}


@app.get("/api/jobs/{job_id}/page_image/{filename}")
async def get_page_image(job_id: str, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    if not re.match(r"^page_\d{3}\.png$", safe_name):
        raise HTTPException(status_code=400, detail="Invalid page image name.")
    img_path = _job_work_dir(job_id) / safe_name
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Page preview not found.")
    return FileResponse(str(img_path), media_type="image/png")


@app.get("/api/jobs/{job_id}/export/{fmt}")
async def export_job(
    job_id: str,
    fmt: str,
    page_breaks: bool = Query(True),
) -> Response:
    job = _load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.get("status") != "completed":
        raise HTTPException(status_code=400, detail="Job is not completed yet.")

    stem = job.get("stem") or Path(job.get("filename", "document")).stem
    pages = job.get("pages", [])
    fmt = fmt.lower()

    if fmt == "docx":
        data = build_docx_bytes(pages, title=stem, include_page_breaks=page_breaks)
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{stem}_editable.docx"'},
        )
    if fmt == "txt":
        text = build_txt(pages, include_page_headers=(len(pages) > 1))
        return Response(
            content=text.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}.txt"'},
        )
    if fmt == "md":
        md = build_markdown(pages)
        return Response(
            content=md.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}.md"'},
        )
    if fmt == "json":
        payload = json.dumps(
            {"filename": job.get("filename"), "pages": pages},
            ensure_ascii=False,
            indent=2,
        )
        return Response(
            content=payload.encode("utf-8"),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}.json"'},
        )

    raise HTTPException(status_code=400, detail=f"Unsupported export format '{fmt}'.")


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str) -> dict[str, Any]:
    jfile = _job_file(job_id)
    wdir = _job_work_dir(job_id)
    if jfile.exists():
        jfile.unlink()
    if wdir.exists():
        shutil.rmtree(wdir, ignore_errors=True)
    return {"status": "deleted", "job_id": job_id}
