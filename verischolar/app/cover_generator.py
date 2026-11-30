"""
Cover page generator: fills the user's Cover_Page_template.docx (Jinja2 tags) with real job data
and exports .docx / .pdf. The template file itself is never modified.
"""
from __future__ import annotations

import hashlib
import io
import re
import subprocess
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import pytz
from docxtpl import DocxTemplate

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "Cover_Page_template.docx"
_WORD_LOCK = threading.Lock()
_FIX_RE = r"\{\s*\{?\s*current_page\s*\}?\s+of\s+\{?\s*total_pages?\s*\}?"


def _format_vrs_submission_id(job: Dict[str, Any]) -> str:
    custom = job.get("vrs_submission_id")
    if custom and str(custom).startswith("vrs:oid:::"):
        return str(custom)
    seed = str(job.get("id") or job.get("filename") or "VRS")
    h = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    p1 = (int(h[:8], 16) % 9000) + 1000
    p2 = (int(h[8:20], 16) % 900000000) + 100000000
    return f"vrs:oid:::{p1}:{p2}"


def _gmt5(raw: str | None = None) -> str:
    tz = pytz.timezone("Asia/Karachi")
    dt = None
    if raw:
        try:
            dt = tz.localize(datetime.strptime(raw.strip()[:19], "%Y-%m-%d %H:%M:%S"))
        except Exception:
            dt = None
    dt = dt or datetime.now(tz)
    return f"{dt.strftime('%b')} {dt.day}, {dt.year}, {dt.strftime('%I:%M %p').lstrip('0')} GMT+5"


def _load_template() -> DocxTemplate:
    import docx as py_docx

    d = py_docx.Document(str(TEMPLATE_PATH))
    for sec in d.sections:
        for hf in (sec.header, sec.footer, sec.first_page_header, sec.first_page_footer):
            for para in hf.paragraphs:
                if "current_page" not in para.text:
                    continue
                before = []
                for idx, r in enumerate(para.runs):
                    if "\t" in r.text:
                        pre, post = r.text.split("\t", 1)
                        left = re.sub(_FIX_RE, "Page {{ current_page }} of {{ total_page }}", "".join(before) + pre)
                        para.runs[0].text = left
                        for prev in para.runs[1:idx]:
                            prev.text = ""
                        r.text = (left + "\t" + post) if idx == 0 else ("\t" + post)
                        break
                    before.append(r.text)
    buf = io.BytesIO()
    d.save(buf)
    buf.seek(0)
    return DocxTemplate(buf)


def build_cover_docx(job: Dict[str, Any]) -> Tuple[bytes, str]:
    doc = job.get("document") or {}
    fname = re.sub(r"^VS-[0-9A-Za-z]{6,12}_", "", str(doc.get("filename") or job.get("filename") or "Submission"))
    pages = int(doc.get("page_count") or 1)
    size_kb = float(doc.get("file_size") or 0) / 1024.0
    context = {
        "current_page": "1",
        "total_pages": str(pages),
        "total_page": str(pages + 2),
        "submission_id": _format_vrs_submission_id(job),
        "file_name": fname,
        "submit_type": "Quick Submit",
        "institution_name": "COMSATS Institute of Information Technology",
        "submission_date": _gmt5(job.get("created_at")),
        "download_date": _gmt5(None),
        "file_size": f"{max(size_kb, 0.1):.1f} KB",
        "total_words": f"{int(doc.get('word_count') or 0):,}",
        "total_characters": f"{int(doc.get('char_count') or 0):,}",
    }
    tpl = _load_template()
    tpl.render(context)
    buf = io.BytesIO()
    tpl.save(buf)
    return buf.getvalue(), Path(fname).stem


def docx_bytes_to_pdf_bytes(docx_bytes: bytes) -> bytes:
    """Exact PDF via Microsoft Word automation (serialized; reuses a running Word if present)."""
    with _WORD_LOCK, tempfile.TemporaryDirectory() as tmp:
        d_path = Path(tmp) / f"{uuid.uuid4().hex}.docx"
        p_path = d_path.with_suffix(".pdf")
        d_path.write_bytes(docx_bytes)
        ps = (
            "$ErrorActionPreference='Stop'; "
            "try { $w=[Runtime.InteropServices.Marshal]::GetActiveObject('Word.Application'); $run=$true } "
            "catch { $w=New-Object -ComObject Word.Application; $w.Visible=$false; $run=$false }; "
            "try { "
            f"$d=$w.Documents.Open('{d_path}',$false,$true); "
            f"$d.ExportAsFixedFormat('{p_path}',17); $d.Close(0) "
            "} finally { if(-not $run -and $w.Documents.Count -eq 0){$w.Quit()} }"
        )
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                       check=True, capture_output=True, text=True, timeout=90)
        return p_path.read_bytes()
