"""
VeriScholar v4 FastAPI Backend Server.
Includes Plagiarism, AI Detection, Separate Report Exports (Similarity / AI / Combined),
Closed-Loop Academic Humanizer & Originality Rewriter, and Word (.docx) Export.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import (
    get_admin_password,
    get_core_api_key,
    get_gemini_api_key,
    get_groq_api_key,
    get_mistral_api_key,
    get_optional_key,
    get_serper_api_key,
    get_tavily_api_key,
)
from .report_generator import generate_pdf_bytes, render_report_html
from .telemetry_logger import get_diagnostics_summary, log_diagnostic_event

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
JOBS_DIR = DATA_DIR / "jobs"
REFS_DIR = DATA_DIR / "references"

for d in (UPLOADS_DIR, JOBS_DIR, REFS_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VeriScholar — Academic Originality & AI Integrity Studio", version="4.0.0")

_SESSION_COOKIE_NAME = "vs_session"
_SESSION_TTL_SEC = 7 * 24 * 3600
_PUBLIC_PATHS = {"/login", "/api/auth/login", "/api/auth/logout", "/api/health", "/favicon.ico"}


def _sign_session_token(ts_str: str, admin_pw: str) -> str:
    secret = (os.environ.get("VERISCHOLAR_SESSION_SECRET") or admin_pw).encode("utf-8")
    return hmac.new(secret, ts_str.encode("utf-8"), hashlib.sha256).hexdigest()


def _is_valid_session_cookie(token: Optional[str], admin_pw: str) -> bool:
    if not token or "." not in token:
        return False
    ts_str, sig = token.rsplit(".", 1)
    if not ts_str.isdigit():
        return False
    age = time.time() - int(ts_str)
    if age < -60 or age > _SESSION_TTL_SEC:
        return False
    expected = _sign_session_token(ts_str, admin_pw)
    return hmac.compare_digest(sig, expected)


@app.middleware("http")
async def admin_auth_middleware(request: Request, call_next):
    admin_pw = get_admin_password()
    if not admin_pw:
        return await call_next(request)

    path = request.url.path
    if path in _PUBLIC_PATHS or path.startswith("/static/"):
        return await call_next(request)

    cookie_val = request.cookies.get(_SESSION_COOKIE_NAME)
    if _is_valid_session_cookie(cookie_val, admin_pw):
        return await call_next(request)

    if path.startswith("/api/"):
        return JSONResponse({"detail": "Authentication required"}, status_code=401)
    return RedirectResponse(url="/login", status_code=302)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_JOBS_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}


def _save_job(job: Dict[str, Any]) -> None:
    job_id = job["id"]
    with _JOBS_LOCK:
        _JOBS[job_id] = job
    path = JOBS_DIR / f"{job_id}.json"
    tmp = JOBS_DIR / f"{job_id}.json.tmp"
    tmp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    for cache_suffix in ("_ai_cover.pdf", "_sim_cover.pdf"):
        cp = JOBS_DIR / f"{job_id}{cache_suffix}"
        if cp.exists():
            try:
                cp.unlink()
            except Exception:
                pass


def _load_existing_jobs() -> None:
    for p in sorted(JOBS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("status") in ("queued", "running"):
                data["status"] = "failed"
                data["error"] = "Interrupted by server restart"
            _JOBS[data["id"]] = data
        except Exception:
            continue


_load_existing_jobs()


def _job_summary(job: Dict[str, Any]) -> Dict[str, Any]:
    doc = job.get("document") or {}
    ai = job.get("ai_result") or {}
    plag = job.get("plagiarism_result") or {}
    integ = job.get("integrity_result") or {}
    return {
        "id": job["id"],
        "filename": job.get("filename"),
        "status": job.get("status"),
        "progress": job.get("progress", 0),
        "stage": job.get("stage", ""),
        "created_at": job.get("created_at"),
        "word_count": doc.get("word_count", 0),
        "char_count": doc.get("char_count", 0),
        "page_count": doc.get("page_count", 0),
        "overall_ai_percent": ai.get("overall_ai_percent"),
        "turnitin_display": ai.get("turnitin_display"),
        "overall_similarity_percent": plag.get("overall_similarity_percent"),
        "integrity_flags": integ.get("flag_count", 0),
        "error": job.get("error"),
    }


def _run_analysis_worker(
    job_id: str,
    file_path: Optional[Path],
    raw_text: Optional[str],
    filename: str,
    ai_mode: str,
    enable_academic: bool,
    enable_web: bool,
    enable_google_grounding: bool,
    enable_gemini_critic: bool,
    exclude_references: bool,
    exclude_quotes: bool,
    min_match_words: int,
    gemini_api_key: Optional[str],
) -> None:
    def _update(pct: int, stage: str) -> None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if not job:
                return
            job["progress"] = pct
            job["stage"] = stage
            job["status"] = "running"

    try:
        from .ai_detector import analyze_ai_content
        from .document_parser import parse_document
        from .integrity_scanner import scan_document_integrity
        from .plagiarism_engine import analyze_plagiarism

        _update(5, "Reading document structure, word counts & sections...")
        parsed = parse_document(file_path=file_path, raw_text=raw_text, filename=filename)

        _update(10, "Verifying document formatting authenticity...")
        integrity_result = scan_document_integrity(file_path=file_path, full_text=parsed.full_text)

        _update(16, "Analyzing writing patterns & AI authorship probability...")
        ai_result = analyze_ai_content(
            parsed,
            mode=ai_mode,
            gemini_api_key=gemini_api_key,
            enable_gemini_critic=enable_gemini_critic,
            progress_cb=lambda p, _: _update(p, "Evaluating sentence-by-sentence AI writing patterns..."),
        )

        _update(70, "Checking web pages, online PDFs, and academic journals for similarity...")
        plag_result = analyze_plagiarism(
            parsed,
            enable_web=enable_web,
            enable_academic=enable_academic,
            enable_google_grounding=enable_google_grounding,
            gemini_api_key=gemini_api_key,
            ref_dir=REFS_DIR,
            exclude_references=exclude_references,
            exclude_quotes=exclude_quotes,
            min_match_words=min_match_words,
            progress_cb=lambda p, _: _update(p, "Cross-checking matched web & journal sources..."),
        )

        with _JOBS_LOCK:
            job = _JOBS[job_id]
            job["status"] = "completed"
            job["progress"] = 100
            job["stage"] = "Complete"
            job["document"] = parsed.to_dict()
            job["integrity_result"] = integrity_result
            job["ai_result"] = ai_result
            job["plagiarism_result"] = plag_result
            job["completed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _save_job(job)

    except Exception as exc:
        log_diagnostic_event(
            level="ERROR",
            subsystem="server",
            provider="analysis_worker",
            message=f"{type(exc).__name__}: {str(exc)[:300]}",
            job_id=job_id,
            error_type=type(exc).__name__,
        )
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if job:
                job["status"] = "failed"
                job["stage"] = "Failed"
                job["error"] = str(exc)
                _save_job(job)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


_LOGIN_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VeriScholar — Admin Sign In</title>
<style>
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:#0f172a; color:#0f172a; display:flex; align-items:center; justify-content:center; min-height:100vh; padding:16px; }
  .card { width:100%; max-width:380px; background:#fff; border-radius:14px; padding:28px 24px; box-shadow:0 20px 45px rgba(0,0,0,0.35); }
  .brand { font-size:20px; font-weight:800; color:#0f172a; margin-bottom:4px; }
  .sub { font-size:13px; color:#64748b; margin-bottom:18px; }
  label { display:block; font-size:12px; font-weight:600; color:#334155; margin-bottom:6px; }
  input { width:100%; box-sizing:border-box; padding:11px 12px; border:1px solid #cbd5e1; border-radius:8px; font-size:15px; margin-bottom:14px; }
  button { width:100%; padding:11px; border:none; border-radius:8px; background:#3730a3; color:#fff; font-size:15px; font-weight:700; cursor:pointer; }
  button:disabled { opacity:0.6; }
  .err { color:#b91c1c; font-size:12.5px; margin-bottom:10px; display:none; }
</style>
</head>
<body>
  <form class="card" onsubmit="doLogin(event)">
    <div class="brand">🛡️ VeriScholar Studio</div>
    <div class="sub">Enter your admin passcode to access Similarity, AI &amp; Humanizer tools.</div>
    <label for="pw">Admin Passcode</label>
    <input id="pw" type="password" placeholder="Enter VERISCHOLAR_ADMIN_PASSWORD" autocomplete="current-password" required />
    <div id="err" class="err">Invalid passcode.</div>
    <button id="btn" type="submit">Sign In</button>
  </form>
<script>
async function doLogin(e){
  e.preventDefault();
  const btn = document.getElementById('btn');
  const err = document.getElementById('err');
  err.style.display = 'none';
  btn.disabled = true;
  try {
    const res = await fetch('/api/auth/login', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ password: document.getElementById('pw').value })
    });
    if (!res.ok) throw new Error('Invalid passcode');
    window.location.href = '/';
  } catch (ex) {
    err.style.display = 'block';
    btn.disabled = false;
  }
}
</script>
</body>
</html>"""


@app.get("/login", response_class=HTMLResponse)
async def login_page() -> HTMLResponse:
    return HTMLResponse(_LOGIN_HTML)


@app.post("/api/auth/login")
async def api_auth_login(payload: Dict[str, Any] = Body(...)) -> Response:
    admin_pw = get_admin_password()
    if not admin_pw:
        return JSONResponse({"ok": True, "auth_required": False})
    supplied = str(payload.get("password") or "")
    if not hmac.compare_digest(supplied, admin_pw):
        raise HTTPException(status_code=401, detail="Invalid passcode.")
    ts_str = str(int(time.time()))
    token = f"{ts_str}.{_sign_session_token(ts_str, admin_pw)}"
    resp = JSONResponse({"ok": True, "auth_required": True})
    resp.set_cookie(
        key=_SESSION_COOKIE_NAME,
        value=token,
        max_age=_SESSION_TTL_SEC,
        httponly=True,
        samesite="lax",
    )
    return resp


@app.post("/api/auth/logout")
@app.get("/logout")
async def api_auth_logout() -> Response:
    resp = RedirectResponse(url="/login", status_code=302)
    resp.delete_cookie(_SESSION_COOKIE_NAME)
    return resp


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    ref_files = [p.name for p in REFS_DIR.iterdir() if p.is_file()]
    channels = {
        "primary_humanizer_groq": bool(get_groq_api_key()),
        "secondary_humanizer_mistral": bool(get_mistral_api_key()),
        "fallback_humanizer_gemini": bool(get_gemini_api_key()),
        "serper_web_search": bool(get_serper_api_key()),
        "tavily_web_search": bool(get_tavily_api_key()),
        "core_academic_fulltext": bool(get_core_api_key()),
        "offline_base_engine": True,
    }
    return {
        "status": "ok",
        "version": "7.0.0",
        "local_references_count": len(ref_files),
        "jobs_count": len(_JOBS),
        "cloud_ready": any(v for k, v in channels.items() if k != "offline_base_engine"),
        "active_channels": sum(1 for v in channels.values() if v),
    }


@app.get("/api/diagnostics")
async def diagnostics(limit: int = Query(default=60, ge=5, le=250)) -> Dict[str, Any]:
    """Structured diagnostic database summary, provider circuit-breaker states & secret-scrubbed logs."""
    summary = get_diagnostics_summary(limit=limit)
    summary["configured_waterfall"] = {
        "humanizer_chain": [
            {"tier": "1. Primary High-Speed Cloud", "configured": bool(get_groq_api_key())},
            {"tier": "2. Secondary Cross-Tokenizer Cloud", "configured": bool(get_mistral_api_key())},
            {"tier": "3. Tertiary Cloud Backup", "configured": bool(get_gemini_api_key())},
            {"tier": "4. Default Offline Deterministic Base", "configured": True},
        ],
        "plagiarism_chain": [
            {"tier": "1. Google Exact-Phrase Index (Serper)", "configured": bool(get_serper_api_key())},
            {"tier": "2. Real-Time Web Search (Tavily)", "configured": bool(get_tavily_api_key())},
            {"tier": "3. CORE 260M+ Open-Access Full-Text", "configured": bool(get_core_api_key())},
            {"tier": "4. OpenAlex + CrossRef + PubMed/PMC + S2", "configured": True},
            {"tier": "5. Default Offline Reference + Shingle Engine", "configured": True},
        ],
    }
    return summary


@app.post("/api/analyze")
async def create_analysis(
    file: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    title: Optional[str] = Form(default=None),
    ai_mode: str = Form(default="deep"),
    enable_academic: bool = Form(default=True),
    enable_web: bool = Form(default=True),
    enable_google_grounding: bool = Form(default=True),
    enable_gemini_critic: bool = Form(default=False),
    exclude_references: bool = Form(default=True),
    exclude_quotes: bool = Form(default=True),
    min_match_words: int = Form(default=6),
    gemini_api_key: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    if file is None and (not text or not text.strip()):
        raise HTTPException(status_code=400, detail="Provide either a file (.pdf/.docx/.txt) or pasted text.")

    job_id = f"VS-{uuid.uuid4().hex[:9].upper()}"
    saved_path: Optional[Path] = None
    filename = (title or "Pasted_Document.txt").strip()

    if file is not None and file.filename:
        filename = Path(file.filename).name
        ext = Path(filename).suffix.lower()
        if ext not in (".pdf", ".docx", ".txt"):
            raise HTTPException(status_code=400, detail="Unsupported file type. Upload PDF, DOCX, or TXT.")
        saved_path = UPLOADS_DIR / f"{job_id}_{filename}"
        content = await file.read()
        saved_path.write_bytes(content)

    job: Dict[str, Any] = {
        "id": job_id,
        "filename": filename,
        "status": "queued",
        "progress": 1,
        "stage": "Starting scan...",
        "ai_mode": ai_mode,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "document": None,
        "integrity_result": None,
        "ai_result": None,
        "plagiarism_result": None,
        "error": None,
    }
    _save_job(job)

    t = threading.Thread(
        target=_run_analysis_worker,
        args=(
            job_id,
            saved_path,
            text,
            filename,
            ai_mode,
            enable_academic,
            enable_web,
            enable_google_grounding,
            enable_gemini_critic,
            exclude_references,
            exclude_quotes,
            max(4, min(20, min_match_words)),
            gemini_api_key,
        ),
        daemon=True,
    )
    t.start()
    return _job_summary(job)


@app.get("/api/jobs")
async def list_jobs() -> List[Dict[str, Any]]:
    with _JOBS_LOCK:
        items = list(_JOBS.values())
    items.sort(key=lambda j: j.get("created_at") or "", reverse=True)
    return [_job_summary(j) for j in items]


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str) -> Dict[str, str]:
    with _JOBS_LOCK:
        _JOBS.pop(job_id, None)
    p = JOBS_DIR / f"{job_id}.json"
    if p.exists():
        p.unlink()
    return {"deleted": job_id}


@app.get("/api/jobs/{job_id}/report.pdf")
async def download_pdf(
    job_id: str,
    mode: str = Query(default="both", description="plagiarism | ai | both"),
) -> Response:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed report not found")
    pdf_bytes = generate_pdf_bytes(job, mode=mode)
    safe_name = Path(job.get("filename") or job_id).stem
    suffix = "Similarity_Report" if mode == "plagiarism" else ("AI_Report" if mode == "ai" else "Full_Report")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="VeriScholar_{suffix}_{safe_name}.pdf"'},
    )


@app.get("/api/jobs/{job_id}/cover.{fmt}")
async def download_cover(job_id: str, fmt: str) -> Response:
    if fmt not in ("docx", "pdf"):
        raise HTTPException(status_code=404, detail="Use cover.docx or cover.pdf")
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")
    from fastapi.concurrency import run_in_threadpool
    from . import cover_generator as cover_gen
    from .cover_generator import build_cover_docx, build_full_report_pdf

    try:
        if fmt == "docx":
            docx_bytes, stem = await run_in_threadpool(build_cover_docx, job)
            return Response(
                content=docx_bytes,
                media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                headers={"Content-Disposition": f'attachment; filename="{stem}_Cover.docx"'},
            )
        doc_info = job.get("document") or {}
        raw_fname = str(doc_info.get("filename") or job.get("filename") or "Submission")
        stem = Path(re.sub(r"^VS-[0-9A-Za-z]{6,12}_", "", raw_fname)).stem
        cache_pdf = JOBS_DIR / f"{job_id}_ai_cover.pdf"
        job_json = JOBS_DIR / f"{job_id}.json"
        min_mtime = max(
            Path(cover_gen.__file__).stat().st_mtime,
            job_json.stat().st_mtime if job_json.exists() else 0.0,
        )
        if cache_pdf.exists() and cache_pdf.stat().st_size > 0 and cache_pdf.stat().st_mtime >= min_mtime:
            pdf_bytes = cache_pdf.read_bytes()
        else:
            pdf_bytes, stem = await run_in_threadpool(build_full_report_pdf, job, UPLOADS_DIR)
            try:
                cache_pdf.write_bytes(pdf_bytes)
            except Exception:
                pass
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{stem}_Cover.pdf"'},
        )
    except Exception as exc:
        log_diagnostic_event(level="ERROR", subsystem="server", provider="cover_generator",
                             message=f"{type(exc).__name__}: {str(exc)[:300]}", job_id=job_id)
        raise HTTPException(status_code=500, detail=f"Cover generation failed: {type(exc).__name__}")


@app.get("/api/jobs/{job_id}/similarity-cover.{fmt}")
async def download_similarity_cover(job_id: str, fmt: str) -> Response:
    if fmt not in ("docx", "pdf"):
        raise HTTPException(status_code=404, detail="Use similarity-cover.docx or similarity-cover.pdf")
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")
    from fastapi.concurrency import run_in_threadpool
    from . import cover_generator as cover_gen
    from .cover_generator import build_similarity_cover_docx, build_similarity_full_report_pdf

    try:
        if fmt == "docx":
            docx_bytes, stem = await run_in_threadpool(build_similarity_cover_docx, job)
            return Response(
                content=docx_bytes,
                media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                headers={"Content-Disposition": f'attachment; filename="{stem}_Similarity_Cover.docx"'},
            )
        doc_info = job.get("document") or {}
        raw_fname = str(doc_info.get("filename") or job.get("filename") or "Submission")
        stem = Path(re.sub(r"^VS-[0-9A-Za-z]{6,12}_", "", raw_fname)).stem
        cache_pdf = JOBS_DIR / f"{job_id}_sim_cover.pdf"
        job_json = JOBS_DIR / f"{job_id}.json"
        min_mtime = max(
            Path(cover_gen.__file__).stat().st_mtime,
            job_json.stat().st_mtime if job_json.exists() else 0.0,
        )
        if cache_pdf.exists() and cache_pdf.stat().st_size > 0 and cache_pdf.stat().st_mtime >= min_mtime:
            pdf_bytes = cache_pdf.read_bytes()
        else:
            pdf_bytes, stem = await run_in_threadpool(build_similarity_full_report_pdf, job, UPLOADS_DIR)
            try:
                cache_pdf.write_bytes(pdf_bytes)
            except Exception:
                pass
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{stem}_Similarity_Cover.pdf"'},
        )
    except Exception as exc:
        log_diagnostic_event(level="ERROR", subsystem="server", provider="cover_generator",
                             message=f"{type(exc).__name__}: {str(exc)[:300]}", job_id=job_id)
        raise HTTPException(status_code=500, detail=f"Similarity cover generation failed: {type(exc).__name__}")


@app.get("/api/jobs/{job_id}/report.html")
async def download_html(
    job_id: str,
    mode: str = Query(default="both"),
) -> HTMLResponse:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed report not found")
    return HTMLResponse(content=render_report_html(job, mode=mode))


@app.get("/api/jobs/{job_id}/export_docx")
async def download_docx(
    job_id: str,
    tracked: bool = Query(default=False, description="Highlight updated passages in green"),
) -> Response:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")
    from .humanizer import export_job_docx_bytes

    docx_bytes = export_job_docx_bytes(job, highlight_changes=tracked, uploads_dir=UPLOADS_DIR)
    safe_name = Path(job.get("filename") or job_id).stem
    tag = "Tracked_Green_Changes" if tracked else "Final_Clean_Submission"
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_{tag}.docx"'},
    )


@app.post("/api/jobs/{job_id}/insert_citation")
async def api_insert_citation(
    job_id: str,
    payload: Dict[str, Any] = Body(...),
) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")
    from .humanizer import insert_citation_into_job

    sid = int(payload.get("sentence_id", -1))
    style = str(payload.get("style") or "auto")
    use_sandwich = bool(payload.get("use_sandwich", False))
    updated = insert_citation_into_job(job, sentence_id=sid, style=style, use_sandwich=use_sandwich)
    _save_job(updated)
    return updated


@app.post("/api/jobs/{job_id}/humanize_sentence")
async def api_humanize_sentence(
    job_id: str,
    payload: Dict[str, Any] = Body(...),
) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")

    sid = int(payload.get("sentence_id", -1))
    sents = (job.get("document") or {}).get("sentences") or []
    s_obj = next((s for s in sents if s["id"] == sid), None)
    if not s_obj:
        raise HTTPException(status_code=404, detail="Sentence not found")

    plag_matches = (job.get("plagiarism_result") or {}).get("sentence_matches") or []
    pm = next((m for m in plag_matches if m["sentence_id"] == sid), None)
    ctx_before = " ".join(s["text"] for s in sents if sid - 3 <= s["id"] < sid and s.get("qualifies_for_ai"))
    ctx_after = " ".join(s["text"] for s in sents if sid < s["id"] <= sid + 3 and s.get("qualifies_for_ai"))
    from .humanizer import humanize_single_sentence

    reason = "both" if pm else "ai"
    res = humanize_single_sentence(
        sentence_text=s_obj["text"],
        reason=reason,
        matched_source_excerpt=pm.get("source_excerpt", "") if pm else "",
        context_before=ctx_before,
        context_after=ctx_after,
    )
    return res


@app.post("/api/jobs/{job_id}/apply_edit")
async def api_apply_edit(
    job_id: str,
    payload: Dict[str, Any] = Body(...),
) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")

    sid = int(payload.get("sentence_id", -1))
    new_text = str(payload.get("new_text") or "").strip()
    if not new_text:
        raise HTTPException(status_code=400, detail="New text cannot be empty")

    from .humanizer import apply_sentence_edits_and_rescore

    updated = apply_sentence_edits_and_rescore(job, {sid: new_text})
    _save_job(updated)
    return updated


@app.post("/api/jobs/{job_id}/humanize_all")
async def api_humanize_all(
    job_id: str,
    payload: Dict[str, Any] = Body(default={}),
) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")

    from .humanizer import humanize_entire_job

    target = str(payload.get("target") or "both")
    updated, count = humanize_entire_job(job, target=target)
    _save_job(updated)
    return {"updated_sentences": count, "job": updated}


@app.post("/api/jobs/{job_id}/validate")
async def api_validate_job(job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")
    from .humanizer import validate_job_authenticity

    return validate_job_authenticity(job)


@app.get("/api/references")
async def list_references() -> List[Dict[str, Any]]:
    refs = []
    for p in sorted(REFS_DIR.iterdir()):
        if p.is_file():
            refs.append({"name": p.name, "size": p.stat().st_size})
    return refs


@app.post("/api/references")
async def upload_reference(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    name = Path(file.filename).name
    if Path(name).suffix.lower() not in (".pdf", ".docx", ".txt"):
        raise HTTPException(status_code=400, detail="Only PDF, DOCX, and TXT files are supported.")
    dest = REFS_DIR / name
    dest.write_bytes(await file.read())
    return {"name": name, "size": dest.stat().st_size}


@app.delete("/api/references/{name}")
async def delete_reference(name: str) -> Dict[str, str]:
    safe = Path(name).name
    dest = REFS_DIR / safe
    if dest.exists() and dest.is_file():
        dest.unlink()
    return {"deleted": safe}


# ---------------------------------------------------------------------------
# Stealth Humanizer Studio Routes
# ---------------------------------------------------------------------------

@app.get("/humanizer")
async def humanizer_studio_page() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "humanizer.html"))


@app.post("/api/humanizer/check")
async def api_humanizer_check(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    detector_version = str(payload.get("detector_version") or "v2").lower()
    if detector_version not in ("v1", "v2"):
        detector_version = "v2"

    from fastapi.concurrency import run_in_threadpool
    from .stealth_humanizer import scan_text_ai

    return await run_in_threadpool(scan_text_ai, text, detector_version)


@app.post("/api/humanizer/run")
async def api_humanizer_run(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    from fastapi.concurrency import run_in_threadpool
    from .stealth_humanizer import run_stealth_humanizer

    raw_terms = payload.get("protected_terms")
    if isinstance(raw_terms, str):
        protected_terms = [t.strip() for t in raw_terms.split(",") if t.strip()]
    elif isinstance(raw_terms, list):
        protected_terms = [str(t).strip() for t in raw_terms if str(t).strip()]
    else:
        protected_terms = []

    try:
        return await run_in_threadpool(
            run_stealth_humanizer,
            text=text,
            original_text=payload.get("original_text"),
            action=str(payload.get("action") or "humanize"),
            level=int(payload.get("level") or 8),
            model_tier=str(payload.get("model_tier") or "ghost_pro"),
            style=str(payload.get("style") or "auto"),
            readability=str(payload.get("readability") or "university"),
            num_drafts=int(payload.get("num_drafts") or 3),
            detector_version=str(payload.get("detector_version") or "v2"),
            preserve_formatting=bool(payload.get("preserve_formatting", True)),
            lock_sentence_count=bool(payload.get("lock_sentence_count", False)),
            protected_terms=protected_terms,
            target_ai_percent=float(payload.get("target_ai_percent") or 10.0),
            seed_offset=int(payload.get("seed_offset") or 0),
            baseline_ai_percent=payload.get("baseline_ai_percent"),
            save_to_history=bool(payload.get("save_to_history", True)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/humanizer/sentence_alternatives")
async def api_humanizer_sentence_alternatives(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    sentence = str(payload.get("sentence") or "").strip()
    if not sentence:
        raise HTTPException(status_code=400, detail="Sentence cannot be empty.")

    from fastapi.concurrency import run_in_threadpool
    from .stealth_humanizer import generate_sentence_alternatives

    raw_terms = payload.get("protected_terms")
    if isinstance(raw_terms, str):
        protected_terms = [t.strip() for t in raw_terms.split(",") if t.strip()]
    elif isinstance(raw_terms, list):
        protected_terms = [str(t).strip() for t in raw_terms if str(t).strip()]
    else:
        protected_terms = []

    return await run_in_threadpool(
        generate_sentence_alternatives,
        sentence=sentence,
        original_sentence=payload.get("original_sentence"),
        context_before=str(payload.get("context_before") or ""),
        context_after=str(payload.get("context_after") or ""),
        level=int(payload.get("level") or 7),
        style=str(payload.get("style") or "auto"),
        readability=str(payload.get("readability") or "university"),
        protected_terms=protected_terms,
        count=max(1, min(8, int(payload.get("count") or 5))),
        force_offline=bool(payload.get("force_offline", False)),
    )


@app.post("/api/humanizer/extract_file")
async def api_humanizer_extract_file(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    name = Path(file.filename).name
    ext = Path(name).suffix.lower()
    if ext not in (".pdf", ".docx", ".txt"):
        raise HTTPException(status_code=400, detail="Only PDF, DOCX, and TXT files are supported.")
    tmp_path = UPLOADS_DIR / f"SH_TMP_{uuid.uuid4().hex[:8]}_{name}"
    try:
        tmp_path.write_bytes(await file.read())
        from fastapi.concurrency import run_in_threadpool
        from .document_parser import parse_document

        parsed = await run_in_threadpool(parse_document, tmp_path, None, name)
        return {
            "filename": name,
            "text": parsed.full_text,
            "word_count": parsed.word_count,
            "page_count": parsed.page_count,
        }
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


@app.post("/api/humanizer/export_docx")
async def api_humanizer_export_docx(payload: Dict[str, Any] = Body(...)) -> Response:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    title = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(payload.get("title") or "Humanized_Document")).strip("_") or "Humanized_Document"

    from fastapi.concurrency import run_in_threadpool
    from .stealth_humanizer import export_humanized_docx_bytes

    docx_bytes = await run_in_threadpool(export_humanized_docx_bytes, text, title)
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{title}.docx"'},
    )


@app.get("/api/humanizer/history")
async def api_humanizer_history() -> List[Dict[str, Any]]:
    from .stealth_humanizer import load_humanizer_history

    return load_humanizer_history()


@app.delete("/api/humanizer/history/{item_id}")
async def api_humanizer_history_delete(item_id: str) -> Dict[str, Any]:
    from .stealth_humanizer import delete_humanizer_history_entry

    deleted = delete_humanizer_history_entry(item_id)
    return {"deleted": deleted, "id": item_id}


# ---------------------------------------------------------------------------
# Scholarly Anti-Plagiarism, WQU Audit, Closed-Book Paraphrase & Citation Routes
# ---------------------------------------------------------------------------

@app.get("/api/jobs/{job_id}/anti_plagiarism_audit")
async def api_job_anti_plagiarism_audit(job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")
    from fastapi.concurrency import run_in_threadpool
    from .anti_plagiarism import audit_document_originality

    return await run_in_threadpool(audit_document_originality, job, None)


@app.post("/api/jobs/{job_id}/scholarly_paraphrase")
async def api_job_scholarly_paraphrase(
    job_id: str,
    payload: Dict[str, Any] = Body(...),
) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")

    sid = int(payload.get("sentence_id", -1))
    sents = (job.get("document") or {}).get("sentences") or []
    s_obj = next((s for s in sents if s["id"] == sid), None)
    if not s_obj:
        raise HTTPException(status_code=404, detail="Sentence not found")

    plag = job.get("plagiarism_result") or {}
    pm = next((m for m in (plag.get("sentence_matches") or []) if m["sentence_id"] == sid), None)
    src = next((x for x in (plag.get("sources") or []) if pm and x["source_id"] == pm["source_id"]), None)

    from fastapi.concurrency import run_in_threadpool
    from .anti_plagiarism import paraphrase_scholarly_closed_book

    raw_terms = payload.get("protected_terms")
    terms = [str(t).strip() for t in raw_terms] if isinstance(raw_terms, list) else []

    return await run_in_threadpool(
        paraphrase_scholarly_closed_book,
        source_text=s_obj["text"],
        matched_source_excerpt=(pm.get("source_excerpt") or "") if pm else None,
        authors=(src.get("authors") if src else None),
        year=(src.get("year") if src else None),
        page=payload.get("page"),
        source_title=(src.get("title") or "") if src else "",
        source_url=(src.get("url") or "") if src else "",
        citation_style=str(payload.get("citation_style") or "mla"),
        use_citation_sandwich=bool(payload.get("use_citation_sandwich", True)),
        run_google_test=bool(payload.get("run_google_test", False)),
        protected_terms=terms,
        ref_number=max(1, len([s for s in sents if s.get("section") == "reference"]) + 1),
        force_offline=bool(payload.get("force_offline", False)),
    )


@app.post("/api/anti_plagiarism/audit")
async def api_anti_plagiarism_audit(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    from fastapi.concurrency import run_in_threadpool
    from .anti_plagiarism import audit_document_originality

    return await run_in_threadpool(audit_document_originality, None, text)


@app.post("/api/anti_plagiarism/paraphrase")
async def api_anti_plagiarism_paraphrase(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    source_text = str(payload.get("source_text") or payload.get("text") or "").strip()
    if not source_text:
        raise HTTPException(status_code=400, detail="Source text cannot be empty.")
    from fastapi.concurrency import run_in_threadpool
    from .anti_plagiarism import paraphrase_scholarly_closed_book

    raw_terms = payload.get("protected_terms")
    if isinstance(raw_terms, str):
        terms = [t.strip() for t in raw_terms.split(",") if t.strip()]
    elif isinstance(raw_terms, list):
        terms = [str(t).strip() for t in raw_terms if str(t).strip()]
    else:
        terms = []

    return await run_in_threadpool(
        paraphrase_scholarly_closed_book,
        source_text=source_text,
        matched_source_excerpt=payload.get("matched_source_excerpt"),
        authors=payload.get("authors"),
        year=payload.get("year"),
        page=payload.get("page"),
        source_title=str(payload.get("source_title") or ""),
        source_url=str(payload.get("source_url") or ""),
        citation_style=str(payload.get("citation_style") or "mla"),
        use_citation_sandwich=bool(payload.get("use_citation_sandwich", True)),
        run_google_test=bool(payload.get("run_google_test", False)),
        protected_terms=terms,
        ref_number=int(payload.get("ref_number") or 1),
        force_offline=bool(payload.get("force_offline", False)),
    )


@app.post("/api/anti_plagiarism/synthesize")
async def api_anti_plagiarism_synthesize(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    sources = payload.get("sources") or []
    if not isinstance(sources, list) or not sources:
        raise HTTPException(status_code=400, detail="Provide at least one source object.")
    from fastapi.concurrency import run_in_threadpool
    from .anti_plagiarism import synthesize_multiple_sources

    try:
        return await run_in_threadpool(
            synthesize_multiple_sources,
            sources=sources,
            thesis_claim=str(payload.get("thesis_claim") or ""),
            style=str(payload.get("citation_style") or payload.get("style") or "mla"),
            force_offline=bool(payload.get("force_offline", False)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/anti_plagiarism/build_citation")
async def api_anti_plagiarism_build_citation(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    title = str(payload.get("title") or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="Source title cannot be empty.")
    from .anti_plagiarism import format_all_citations

    style = str(payload.get("citation_style") or payload.get("style") or "mla").strip().lower()
    src_type = str(payload.get("source_type") or "auto").strip().lower()
    cits = format_all_citations(
        title=title,
        authors=payload.get("authors"),
        year=payload.get("year"),
        url=str(payload.get("url") or ""),
        ref_number=int(payload.get("ref_number") or 1),
        page=payload.get("page"),
        organization=payload.get("organization"),
        source_type=src_type,
        container=str(payload.get("container") or ""),
        publisher=str(payload.get("publisher") or ""),
        volume=str(payload.get("volume") or ""),
        issue=str(payload.get("issue") or ""),
        pages=str(payload.get("pages") or ""),
        upload_date=str(payload.get("upload_date") or ""),
        version=str(payload.get("version") or ""),
    )
    st_key = style if f"{style}_inline" in cits else "mla"
    return {
        "source_type": src_type,
        "selected_style": st_key,
        "selected_inline": cits[f"{st_key}_inline"],
        "selected_reference": cits[f"{st_key}_reference"],
        **cits,
    }


# ---------------------------------------------------------------------------
# WQU Academic AI Policy, Fact Grounding & Disclosure Routes
# ---------------------------------------------------------------------------

@app.get("/api/jobs/{job_id}/ai_policy_audit")
async def api_job_ai_policy_audit(
    job_id: str,
    ai_used: bool = True,
    min_words: Optional[int] = None,
    max_words: Optional[int] = None,
    target_pages: Optional[int] = None,
) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")
    from fastapi.concurrency import run_in_threadpool
    from .ai_policy_engine import audit_ai_policy_compliance

    return await run_in_threadpool(
        audit_ai_policy_compliance,
        job=job,
        raw_text=None,
        raw_ai_output=None,
        ai_used=ai_used,
        min_words=min_words,
        max_words=max_words,
        target_pages=target_pages,
    )


@app.post("/api/ai_policy/audit")
async def api_ai_policy_audit(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    from fastapi.concurrency import run_in_threadpool
    from .ai_policy_engine import audit_ai_policy_compliance

    min_w = payload.get("min_words")
    max_w = payload.get("max_words")
    tp = payload.get("target_pages")
    return await run_in_threadpool(
        audit_ai_policy_compliance,
        job=None,
        raw_text=text,
        raw_ai_output=payload.get("raw_ai_output"),
        ai_used=bool(payload.get("ai_used", True)),
        min_words=int(min_w) if min_w is not None and str(min_w).strip() else None,
        max_words=int(max_w) if max_w is not None and str(max_w).strip() else None,
        target_pages=int(tp) if tp is not None and str(tp).strip() else None,
    )


@app.post("/api/ai_policy/ground_claims")
async def api_ai_policy_ground_claims(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    from fastapi.concurrency import run_in_threadpool
    from .ai_policy_engine import ground_and_verify_claims

    return await run_in_threadpool(
        ground_and_verify_claims,
        text=text,
        max_claims=int(payload.get("max_claims") or 5),
        citation_style=str(payload.get("citation_style") or "mla"),
        force_offline=bool(payload.get("force_offline", False)),
    )


@app.post("/api/ai_policy/disclosure")
async def api_ai_policy_disclosure(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    from .ai_policy_engine import generate_ai_disclosure_bundle

    return generate_ai_disclosure_bundle(
        tool_name=str(payload.get("tool_name") or "ChatGPT"),
        model_version=str(payload.get("model_version") or ""),
        prompt_summary=str(payload.get("prompt_summary") or ""),
        access_date=str(payload.get("access_date") or ""),
        url=str(payload.get("url") or ""),
        advantage_category=str(payload.get("advantage_category") or "info_triage_accuracy"),
        advantage_detail=str(payload.get("advantage_detail") or ""),
        citation_style=str(payload.get("citation_style") or "mla"),
        footnote_number=int(payload.get("footnote_number") or 1),
        ref_number=int(payload.get("ref_number") or 1),
    )


# ---------------------------------------------------------------------------
# WQU Academic Writing Style, Organization, Voice & Mechanics Routes
# ---------------------------------------------------------------------------

@app.get("/api/jobs/{job_id}/writing_audit")
async def api_job_writing_audit(job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found")
    from fastapi.concurrency import run_in_threadpool
    from .academic_writing_engine import audit_academic_writing

    return await run_in_threadpool(audit_academic_writing, job, None)


@app.post("/api/writing/audit")
async def api_writing_audit(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    from fastapi.concurrency import run_in_threadpool
    from .academic_writing_engine import audit_academic_writing

    return await run_in_threadpool(audit_academic_writing, None, text)


@app.post("/api/writing/polish")
async def api_writing_polish(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    from fastapi.concurrency import run_in_threadpool
    from .academic_writing_engine import polish_academic_writing

    return await run_in_threadpool(
        polish_academic_writing,
        text=text,
        fix_spelling=bool(payload.get("fix_spelling", True)),
        fix_spacing=bool(payload.get("fix_spacing", True)),
        fix_headings=bool(payload.get("fix_headings", True)),
        fix_punctuation=bool(payload.get("fix_punctuation", True)),
        expand_contractions=bool(payload.get("expand_contractions", True)),
    )
