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
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import pymupdf
import pytz
from docxtpl import DocxTemplate

from .telemetry_logger import log_diagnostic_event

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "Cover_Page_template.docx"
_SIM_TPL_V2 = Path(__file__).resolve().parent / "templates" / "Similarity_Cover_Page_template_v2.docx"
_SIM_TPL_V1 = Path(__file__).resolve().parent / "templates" / "Similarity_Cover_Page_template.docx"
SIMILARITY_TEMPLATE_PATH = _SIM_TPL_V2 if _SIM_TPL_V2.exists() else _SIM_TPL_V1
_WORD_LOCK = threading.Lock()
_FIX_RE = r"\{\s*\{?\s*current_page\s*\}?\s+of\s+\{?\s*total_pages?\s*\}?"


def _format_vrs_submission_id(job: Dict[str, Any]) -> str:
    custom = job.get("vrs_submission_id")
    if custom and str(custom).startswith("trn:oid:::"):
        return str(custom)
    seed = str(job.get("id") or job.get("filename") or "VRS")
    h = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    p1 = (int(h[:8], 16) % 9000) + 1000
    p2 = (int(h[8:20], 16) % 900000000) + 100000000
    return f"trn:oid:::{p1}:{p2}"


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


_NOTO_SANS_FONT = Path(r"C:\Windows\Fonts\NotoSans-Regular.ttf")
_NOTO_SANS_BOLD_FONT = Path(r"C:\Windows\Fonts\NotoSans-Bold.ttf")

_TURNITIN_SIM_PALETTE_255: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = [
    ((203, 20, 118), (254, 220, 231)),   # 0: Magenta
    ((34, 94, 198), (214, 229, 251)),    # 1: Cobalt
    ((0, 117, 70), (193, 236, 223)),     # 2: Teal
    ((117, 51, 231), (236, 223, 254)),   # 3: Purple
]
_TURNITIN_SIM_PALETTE_FLOAT: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = [
    (
        (round(d[0] / 255.0, 3), round(d[1] / 255.0, 3), round(d[2] / 255.0, 3)),
        (round(l[0] / 255.0, 3), round(l[1] / 255.0, 3), round(l[2] / 255.0, 3)),
    )
    for d, l in _TURNITIN_SIM_PALETTE_255
]

_AI_GEN_FILL = (0.320, 0.777, 0.855)
_AI_PARA_FILL = (0.640, 0.510, 0.945)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _load_template() -> DocxTemplate:
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(str(TEMPLATE_PATH), "r") as zin, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                xml_str = data.decode("utf-8")
                parts = xml_str.split("ai_detection_score")
                if len(parts) >= 3:
                    xml_str = parts[0] + "ai_detection_score" + parts[1] + "ai_detection_score_detail" + "ai_detection_score".join(parts[2:])
                    data = xml_str.encode("utf-8")
            zout.writestr(item, data)
    buf.seek(0)
    return DocxTemplate(buf)


def build_cover_docx(job: Dict[str, Any], total_doc_pages: Optional[int] = None) -> Tuple[bytes, str]:
    doc = job.get("document") or {}
    fname = re.sub(r"^VS-[0-9A-Za-z]{6,12}_", "", str(doc.get("filename") or job.get("filename") or "Submission"))
    pages = int(total_doc_pages if total_doc_pages is not None else (doc.get("page_count") or 1))
    size_kb = float(doc.get("file_size") or 0) / 1024.0
    ai_pct = float((job.get("ai_result") or {}).get("overall_ai_percent") or 0.0)
    if ai_pct == 0:
        ai_score_main = "0"
        ai_score_detail = "0"
    elif 0 < ai_pct < 19.0:
        ai_score_main = "*"
        ai_score_detail = "*"
    else:
        score_str = str(round(ai_pct))
        ai_score_main = score_str
        ai_score_detail = f"{score_str}%"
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
        "ai_detection_score": ai_score_main,
        "ai_detection_score_detail": ai_score_detail,
    }
    tpl = _load_template()
    tpl.render(context)
    buf = io.BytesIO()
    tpl.save(buf)
    return buf.getvalue(), Path(fname).stem


def _make_pill_badge_png(
    text: str,
    bg_rgb: Tuple[int, int, int],
    fg_rgb: Tuple[int, int, int],
    min_width: int = 84,
    height: int = 44,
) -> bytes:
    """Render a crisp high-DPI rounded pill badge PNG for Top Sources rows."""
    import os
    from PIL import Image, ImageDraw, ImageFont

    font_path = None
    for p in (r"C:\Windows\Fonts\NotoSans-Bold.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if os.path.exists(p):
            font_path = p
            break
    font = ImageFont.truetype(font_path, 24) if font_path else ImageFont.load_default()
    tmp_im = Image.new("RGBA", (400, height))
    tmp_d = ImageDraw.Draw(tmp_im)
    bbox = tmp_d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    w = max(min_width, tw + 36)
    im = Image.new("RGBA", (w, height), (255, 255, 255, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, height - 1], radius=height // 2, fill=bg_rgb + (255,))
    tx = (w - tw) // 2 - bbox[0]
    ty = (height - th) // 2 - bbox[1] - 1
    d.text((tx, ty), text, font=font, fill=fg_rgb + (255,))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _add_hyperlink(
    paragraph,
    url: str,
    display_text: str,
    font_name: str = "Noto Sans",
    font_size_pt: float = 8.5,
    bold: bool = True,
    color_hex: str = "1E40AF",
    underline: bool = False,
):
    """Append an external clickable OOXML w:hyperlink run to a python-docx paragraph."""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    hyperlink.set(qn("w:history"), "1")

    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")

    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:cs"), font_name)
    rPr.append(rFonts)

    if bold:
        rPr.append(OxmlElement("w:b"))
    color = OxmlElement("w:color")
    color.set(qn("w:val"), color_hex)
    rPr.append(color)

    sz = OxmlElement("w:sz")
    sz_val = str(int(round(font_size_pt * 2)))
    sz.set(qn("w:val"), sz_val)
    rPr.append(sz)
    szCs = OxmlElement("w:szCs")
    szCs.set(qn("w:val"), sz_val)
    rPr.append(szCs)

    if underline:
        u = OxmlElement("w:u")
        u.set(qn("w:val"), "single")
        rPr.append(u)

    new_run.append(rPr)
    text_el = OxmlElement("w:t")
    text_el.set(qn("xml:space"), "preserve")
    text_el.text = display_text
    new_run.append(text_el)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)
    return hyperlink


def _populate_top_sources_list(docx_bytes: bytes, top_sources: list) -> bytes:
    """Replace [[TOP_SOURCES_LIST]] marker in Similarity cover DOCX with Turnitin-style pill + border rows."""
    import docx
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    from docx.shared import Inches, Pt, RGBColor

    palette = _TURNITIN_SIM_PALETTE_255

    d = docx.Document(io.BytesIO(docx_bytes))
    marker_p = None
    for p in d.paragraphs:
        if "[[TOP_SOURCES_LIST]]" in p.text:
            marker_p = p
            break
    if marker_p is None:
        return docx_bytes

    parent = marker_p._p.getparent()
    insert_idx = list(parent).index(marker_p._p)
    parent.remove(marker_p._p)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        items = top_sources or []
        if not items:
            empty_p = d.add_paragraph()
            r = empty_p.add_run("No overlapping internet, publication, or reference library matches detected.")
            r.font.name = "Noto Sans"
            r.font.size = Pt(9.0)
            r.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)
            parent.remove(empty_p._p)
            parent.insert(insert_idx, empty_p._p)
        else:
            # Build clean 2-col borderless container per source so title & % stay aligned at ~5.0 in width
            for i, src in enumerate(items):
                try:
                    pal_idx = (int(src.get("index") or (i + 1)) - 1) % len(palette)
                except (TypeError, ValueError):
                    pal_idx = i % len(palette)
                dark_rgb, light_rgb = palette[pal_idx]
                num_png = tmp_dir / f"num_{i}.png"
                cat_png = tmp_dir / f"cat_{i}.png"
                num_png.write_bytes(_make_pill_badge_png(str(src["index"]), dark_rgb, (255, 255, 255), min_width=88))
                cat_png.write_bytes(_make_pill_badge_png(str(src["category_label"]), light_rgb, dark_rgb, min_width=155))

                # Badge row paragraph
                p_badge = d.add_paragraph()
                p_badge.paragraph_format.space_before = Pt(6)
                p_badge.paragraph_format.space_after = Pt(2)
                p_badge.paragraph_format.keep_with_next = True
                r1 = p_badge.add_run()
                r1.add_picture(str(num_png), height=Inches(0.18))
                p_badge.add_run("  ")
                r2 = p_badge.add_run()
                r2.add_picture(str(cat_png), height=Inches(0.18))
                parent.remove(p_badge._p)
                parent.insert(insert_idx, p_badge._p)
                insert_idx += 1

                # Source title + right-aligned % using tab stop + bottom hairline border
                src_url = str(src.get("url") or "").strip()
                has_http = src_url.startswith(("http://", "https://"))

                p_title = d.add_paragraph()
                p_title.paragraph_format.space_before = Pt(0)
                p_title.paragraph_format.space_after = Pt(6)
                p_title.paragraph_format.tab_stops.add_tab_stop(Inches(7.48), WD_ALIGN_PARAGRAPH.RIGHT)
                pPr = p_title._p.get_or_add_pPr()
                pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="4" w:color="E5E7EB"/></w:pBdr>'))

                if has_http:
                    _add_hyperlink(
                        p_title,
                        src_url,
                        str(src["title"]),
                        font_name="Noto Sans",
                        font_size_pt=8.0,
                        bold=True,
                        color_hex="191919",
                        underline=False,
                    )
                else:
                    rt = p_title.add_run(str(src["title"]))
                    rt.font.name = "Noto Sans"
                    rt.font.size = Pt(8.0)
                    rt.bold = True
                    rt.font.color.rgb = RGBColor(0x19, 0x19, 0x19)

                p_title.add_run("\t")
                rp = p_title.add_run(str(src["similarity_display"]))
                rp.font.name = "Noto Sans"
                rp.font.size = Pt(8.0)
                rp.bold = True
                rp.font.color.rgb = RGBColor(0x19, 0x19, 0x19)

                parent.remove(p_title._p)
                parent.insert(insert_idx, p_title._p)
                insert_idx += 1

    out_buf = io.BytesIO()
    d.save(out_buf)
    return out_buf.getvalue()


def build_similarity_cover_docx(
    job: Dict[str, Any],
    total_doc_pages: Optional[int] = None,
    total_report_pages: Optional[int] = None,
) -> Tuple[bytes, str]:
    """Render Similarity_Cover_Page_template.docx with real plagiarism/similarity metrics."""
    doc = job.get("document") or {}
    plag = job.get("plagiarism_result") or job.get("plag_result") or {}
    integ = job.get("integrity_result") or {}
    fname = re.sub(r"^VS-[0-9A-Za-z]{6,12}_", "", str(doc.get("filename") or job.get("filename") or "Submission"))
    pages = int(total_doc_pages if total_doc_pages is not None else (doc.get("page_count") or 1))
    size_kb = float(doc.get("file_size") or 0) / 1024.0

    groups = plag.get("match_groups") or {}
    nc = groups.get("not_cited_or_quoted") or {}
    mq = groups.get("missing_quotations") or {}
    mc = groups.get("missing_citation") or {}
    cq = groups.get("cited_and_quoted") or {}

    cat_map = {"internet": "Internet", "publication": "Publication", "local_library": "Submitted works"}
    top_sources = []
    for src in (plag.get("sources") or [])[:100]:
        pct_val = float(src.get("similarity_percent") or 0.0)
        cat_raw = str(src.get("category") or "").strip().lower()
        raw_title = str(src.get("title") or "").strip()
        raw_url = str(src.get("url") or "").strip()
        raw_authors = str(src.get("authors") or "").strip()

        if cat_raw == "internet":
            if raw_url.startswith(("http://", "https://")):
                raw_t = urlparse(raw_url).netloc or re.sub(r"^https?://", "", raw_url).split("/")[0]
            else:
                raw_t = raw_title or raw_url or "Internet Source"
            max_disp = 72
        elif cat_raw == "publication":
            if raw_authors and raw_title:
                raw_t = f'{raw_authors}. "{raw_title}"'
            elif raw_title:
                raw_t = f'"{raw_title}"' if not raw_title.startswith('"') else raw_title
            else:
                raw_t = raw_url or "Academic Publication"
            max_disp = 76
        else:
            raw_t = raw_title or raw_url or "Submitted Work"
            max_disp = 76

        disp_t = (raw_t[: max_disp - 3] + "...") if len(raw_t) > max_disp else raw_t
        top_sources.append({
            "index": src.get("index", len(top_sources) + 1),
            "category_raw": cat_raw,
            "category_label": cat_map.get(cat_raw, "Source"),
            "title": disp_t,
            "url": raw_url,
            "similarity_display": "<1%" if 0 < pct_val < 1.0 else f"{round(pct_val)}%",
        })

    flags_count = int(integ.get("flag_count") or 0)
    settings = plag.get("settings") or {}
    filtered = []
    if settings.get("exclude_references", True):
        filtered.append("Bibliography")
    if settings.get("exclude_quotes", True):
        filtered.append("Quotes")

    est_cover_pages = (2 + max(1, (len(top_sources) + 11) // 12)) if top_sources else 2
    total_page_val = int(total_report_pages if total_report_pages is not None else (pages + est_cover_pages))

    context = {
        "total_pages": str(pages),
        "total_page": str(total_page_val),
        "submission_id": _format_vrs_submission_id(job),
        "file_name": fname,
        "submit_type": "Quick Submit",
        "institution_name": "COMSATS Institute of Information Technology",
        "submission_date": _gmt5(job.get("created_at")),
        "download_date": _gmt5(None),
        "file_size": f"{max(size_kb, 0.1):.1f} KB",
        "total_words": f"{int(doc.get('word_count') or 0):,}",
        "total_characters": f"{int(doc.get('char_count') or 0):,}",
        "similarity_score": str(round(float(plag.get("overall_similarity_percent") or 0.0))),
        "filtered_sections": ", ".join(filtered) if filtered else "None",
        "not_cited_count": str(int(nc.get("count") or 0)),
        "not_cited_pct": str(round(float(nc.get("percent") or 0.0))),
        "missing_quotes_count": str(int(mq.get("count") or 0)),
        "missing_quotes_pct": str(round(float(mq.get("percent") or 0.0))),
        "missing_citation_count": str(int(mc.get("count") or 0)),
        "missing_citation_pct": str(round(float(mc.get("percent") or 0.0))),
        "cited_quoted_count": str(int(cq.get("count") or 0)),
        "cited_quoted_pct": str(round(float(cq.get("percent") or 0.0))),
        "internet_pct": str(round(float(plag.get("internet_percent") or 0.0))),
        "publications_pct": str(round(float(plag.get("publications_percent") or 0.0))),
        "local_library_pct": str(round(float(plag.get("local_library_percent") or 0.0))),
        "integrity_flags_count": str(flags_count),
        "integrity_flags_note": "No suspicious text manipulations found." if flags_count == 0 else f"{flags_count} integrity alert(s) detected for review.",
    }
    tpl = DocxTemplate(str(SIMILARITY_TEMPLATE_PATH))
    tpl.render(context)
    buf = io.BytesIO()
    tpl.save(buf)
    rendered_bytes = _populate_top_sources_list(buf.getvalue(), top_sources)
    return rendered_bytes, Path(fname).stem


def _batch_docx_to_pdf_bytes(docx_list: List[bytes]) -> List[bytes]:
    """Convert one or more DOCX buffers to PDF in a single Word COM session."""
    if not docx_list:
        return []
    with _WORD_LOCK, tempfile.TemporaryDirectory() as tmp:
        pairs = []
        ps_lines = [
            "$ErrorActionPreference='Stop'",
            "try { $w=[Runtime.InteropServices.Marshal]::GetActiveObject('Word.Application'); $run=$true }",
            "catch { $w=New-Object -ComObject Word.Application; $w.Visible=$false; $run=$false }",
            "try {",
        ]
        for idx, b in enumerate(docx_list):
            d_path = Path(tmp) / f"doc_{idx}_{uuid.uuid4().hex}.docx"
            p_path = d_path.with_suffix(".pdf")
            d_path.write_bytes(b)
            pairs.append(p_path)
            ps_lines.append(f"$d=$w.Documents.Open('{d_path}',$false,$true); $d.ExportAsFixedFormat('{p_path}',17); $d.Close(0)")
        ps_lines.append("} finally { if(-not $run -and $w.Documents.Count -eq 0){$w.Quit()} }")
        ps = "\n".join(ps_lines)
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                       check=True, capture_output=True, text=True, timeout=120)
        return [p.read_bytes() for p in pairs]


def docx_bytes_to_pdf_bytes(docx_bytes: bytes) -> bytes:
    """Exact PDF via Microsoft Word automation (serialized; reuses a running Word if present)."""
    return _batch_docx_to_pdf_bytes([docx_bytes])[0]


def _get_cached_uploaded_pdf_path(orig_path: Path) -> Path:
    return orig_path.with_name(f"{orig_path.name}.cached.pdf")


def _open_uploaded_pdf(job: Dict[str, Any], uploads_dir: Optional[Path]) -> Tuple[Optional[pymupdf.Document], Optional[Path]]:
    """Return (opened pymupdf.Document or None, uncached_docx_path or None)."""
    if uploads_dir is None:
        return None, None
    orig_path = uploads_dir / f"{job['id']}_{job.get('filename', '')}"
    if not orig_path.exists():
        return None, None
    ext = orig_path.suffix.lower()
    if ext == ".pdf":
        return pymupdf.open(str(orig_path)), None
    if ext == ".docx":
        cached_pdf = _get_cached_uploaded_pdf_path(orig_path)
        if cached_pdf.exists() and cached_pdf.stat().st_mtime >= orig_path.stat().st_mtime and cached_pdf.stat().st_size > 0:
            return pymupdf.open(str(cached_pdf)), None
        return None, orig_path
    return None, None


def _extract_hf_positions(tpl_page: pymupdf.Page) -> Dict[str, Tuple[float, float]]:
    """Read exact (x, y) baselines for header/footer left & right text from Word-rendered template page."""
    pos: Dict[str, Tuple[float, float]] = {}
    h = tpl_page.rect.height
    for b in tpl_page.get_text("dict").get("blocks", []):
        if b.get("type") != 0:
            continue
        for line in b.get("lines", []):
            spans = line.get("spans", [])
            txt = "".join(s.get("text", "") for s in spans)
            if not spans:
                continue
            ox, oy = spans[0]["origin"]
            if 65.0 <= oy <= (h - 65.0):
                continue
            is_top = oy < 65.0
            if "Page " in txt and ("AI Writing Submission" in txt or "Integrity Overview" in txt or "Cover Page" in txt):
                pos["hdr_left" if is_top else "ftr_left"] = (ox, oy)
            elif "Submission ID" in txt:
                pos["hdr_right" if is_top else "ftr_right"] = (ox, oy)
    return pos


def _stamp_submission_headers_footers(
    pdf_doc: pymupdf.Document,
    start_idx: int,
    submission_id: str,
    tpl_page: Optional[pymupdf.Page] = None,
    submission_label: str = "AI Writing Submission",
) -> None:
    """Overlay Page 3+ header and footer on uploaded report pages without altering page content."""
    total_pages = len(pdf_doc)
    fontfile = str(_NOTO_SANS_FONT) if _NOTO_SANS_FONT.exists() else None
    fontname = "NotoSansCustom" if fontfile else "helv"
    font_obj = pymupdf.Font(fontfile=fontfile) if fontfile else pymupdf.Font("helv")
    color = (0x24 / 255.0, 0x24 / 255.0, 0x24 / 255.0)
    fontsize = 6.0
    right_text = f"Submission ID   {submission_id}"
    right_width = font_obj.text_length(right_text, fontsize=fontsize)

    pos = _extract_hf_positions(tpl_page) if tpl_page is not None else {}

    for idx in range(start_idx, total_pages):
        page = pdf_doc[idx]
        left_text = f"Page {idx + 1} of {total_pages} - {submission_label}"
        hl_x, hl_y = pos.get("hdr_left", (107.01, 33.8))
        hr_x, hr_y = pos.get("hdr_right", (max(hl_x + 120.0, page.rect.width - 36.19 - right_width), hl_y))
        fl_x, fl_y = pos.get("ftr_left", (107.01, page.rect.height - 34.2))
        fr_x, fr_y = pos.get("ftr_right", (max(fl_x + 120.0, page.rect.width - 36.19 - right_width), fl_y))
        if fontfile:
            page.insert_font(fontname=fontname, fontfile=fontfile)
        page.insert_text((hl_x, hl_y), left_text, fontname=fontname, fontsize=fontsize, color=color)
        page.insert_text((hr_x, hr_y), right_text, fontname=fontname, fontsize=fontsize, color=color)
        page.insert_text((fl_x, fl_y), left_text, fontname=fontname, fontsize=fontsize, color=color)
        page.insert_text((fr_x, fr_y), right_text, fontname=fontname, fontsize=fontsize, color=color)


def _build_pdf_word_index(pdf_doc: pymupdf.Document) -> Dict[str, Any]:
    """Build a normalized token stream, 3-gram/2-gram inverted indices, and page bg metadata."""
    words: List[Tuple[str, int, pymupdf.Rect]] = []
    trigrams: Dict[Tuple[str, str, str], List[int]] = {}
    bigrams: Dict[Tuple[str, str], List[int]] = {}
    has_white_bg: List[bool] = []

    for page_idx in range(len(pdf_doc)):
        page = pdf_doc[page_idx]
        p_area = max(1.0, page.rect.get_area())
        white_bg = False
        try:
            for drw in page.get_drawings():
                fill = drw.get("fill")
                rect = drw.get("rect")
                if (
                    fill
                    and len(fill) == 3
                    and min(fill) >= 0.99
                    and rect
                    and rect.get_area() >= 0.60 * p_area
                ):
                    white_bg = True
                    break
        except Exception:
            white_bg = False
        has_white_bg.append(white_bg)

        raw_words = page.get_text("words", sort=True)
        for item in raw_words:
            x0, y0, x1, y1, raw_w = float(item[0]), float(item[1]), float(item[2]), float(item[3]), str(item[4])
            subtoks = _TOKEN_RE.findall(raw_w.lower())
            if not subtoks:
                continue
            wrect = pymupdf.Rect(x0, y0, x1, y1)
            for tok in subtoks:
                words.append((tok, page_idx, wrect))

    n = len(words)
    for idx in range(n - 1):
        bigrams.setdefault((words[idx][0], words[idx + 1][0]), []).append(idx)
        if idx < n - 2:
            trigrams.setdefault((words[idx][0], words[idx + 1][0], words[idx + 2][0]), []).append(idx)

    return {
        "words": words,
        "trigrams": trigrams,
        "bigrams": bigrams,
        "has_white_bg": has_white_bg,
    }


def _locate_token_span(
    index: Dict[str, Any],
    q_tokens: List[str],
    cursor_pos: int = 0,
) -> Optional[Tuple[int, int]]:
    """Locate the best matching token range [start, end) for q_tokens using monotonic proximity scoring."""
    qn = len(q_tokens)
    words = index["words"]
    n_words = len(words)
    if qn < 2 or n_words < 2:
        return None

    trigrams = index["trigrams"]
    bigrams = index["bigrams"]

    candidate_buckets: Dict[int, int] = {}
    if qn >= 3:
        anchors = sorted({0, qn // 4, qn // 2, (3 * qn) // 4, max(0, qn - 3)})
        for off in anchors:
            if off + 2 < qn:
                for pos in trigrams.get((q_tokens[off], q_tokens[off + 1], q_tokens[off + 2]), ()):
                    cand = max(0, pos - off)
                    candidate_buckets.setdefault(cand // 4, cand)

    if not candidate_buckets:
        anchors = sorted({0, qn // 2, max(0, qn - 2)})
        for off in anchors:
            if off + 1 < qn:
                for pos in bigrams.get((q_tokens[off], q_tokens[off + 1]), ()):
                    cand = max(0, pos - off)
                    candidate_buckets.setdefault(cand // 4, cand)

    if not candidate_buckets:
        return None

    cands = sorted(candidate_buckets.values(), key=lambda c: (0 if c >= cursor_pos else 1, abs(c - cursor_pos)))[:40]
    min_ratio = 0.80 if qn < 6 else 0.70
    max_span = max(qn * 2 + 6, 12)

    best_score = -1.0
    best_span: Optional[Tuple[int, int]] = None

    for cand_start in cands:
        win_start = max(0, cand_start - 3)
        win_end = min(n_words, cand_start + qn + max(8, qn // 3))
        dp = win_start
        matched = 0
        first_idx = -1
        last_idx = -1

        for qt in q_tokens:
            limit = min(win_end, dp + 5)
            for k in range(dp, limit):
                if words[k][0] == qt:
                    if first_idx == -1:
                        first_idx = k
                    last_idx = k
                    dp = k + 1
                    matched += 1
                    break

        if matched == 0 or first_idx == -1:
            continue
        if (last_idx - first_idx + 1) > max_span:
            continue
        ratio = matched / qn
        if ratio < min_ratio:
            continue

        if first_idx >= cursor_pos:
            dist_pen = min(0.04, (first_idx - cursor_pos) / 200000.0)
        else:
            dist_pen = 0.05 + min(0.03, (cursor_pos - first_idx) / 200000.0)
        score = ratio - dist_pen
        if score > best_score:
            best_score = score
            best_span = (first_idx, last_idx + 1)

    return best_span


def _find_subspan_in_range(
    words: List[Tuple[str, int, pymupdf.Rect]],
    r_start: int,
    r_end: int,
    ph_tokens: List[str],
) -> Optional[Tuple[int, int]]:
    """Find phrase tokens strictly inside [r_start, r_end), exact contiguous first then gap-tolerant."""
    pn = len(ph_tokens)
    if pn == 0 or (r_end - r_start) < pn:
        return None

    for k in range(r_start, r_end - pn + 1):
        ok = True
        for j in range(pn):
            if words[k + j][0] != ph_tokens[j]:
                ok = False
                break
        if ok:
            return (k, k + pn)

    if pn >= 3:
        min_req = max(2, int(round(pn * 0.80)))
        for k in range(r_start, r_end):
            if words[k][0] != ph_tokens[0]:
                continue
            dp = k + 1
            matched = 1
            last_idx = k
            for pt in ph_tokens[1:]:
                limit = min(r_end, dp + 4)
                for m in range(dp, limit):
                    if words[m][0] == pt:
                        matched += 1
                        last_idx = m
                        dp = m + 1
                        break
            if matched >= min_req and (last_idx - k + 1) <= pn + 6:
                return (k, last_idx + 1)
    return None


def _merge_rects_by_line(rects: List[pymupdf.Rect], page_rect: pymupdf.Rect) -> List[pymupdf.Rect]:
    """Merge adjacent token rects on the same visual line into clean Turnitin highlight bars."""
    if not rects:
        return []
    ordered = sorted(rects, key=lambda r: (round(r.y0 / 4.0), r.x0))
    bars: List[pymupdf.Rect] = []
    cur = pymupdf.Rect(ordered[0])
    for nxt in ordered[1:]:
        if abs(nxt.y0 - cur.y0) <= 4.5 and abs(nxt.y1 - cur.y1) <= 4.5 and (nxt.x0 - cur.x1) <= 14.0:
            cur.x0 = min(cur.x0, nxt.x0)
            cur.y0 = min(cur.y0, nxt.y0)
            cur.x1 = max(cur.x1, nxt.x1)
            cur.y1 = max(cur.y1, nxt.y1)
        else:
            bars.append(cur)
            cur = pymupdf.Rect(nxt)
    bars.append(cur)

    padded: List[pymupdf.Rect] = []
    for b in bars:
        rb = pymupdf.Rect(
            max(page_rect.x0, b.x0 - 1.0),
            max(page_rect.y0, b.y0 - 0.8),
            min(page_rect.x1, b.x1 + 1.0),
            min(page_rect.y1, b.y1 + 0.8),
        )
        if not rb.is_empty:
            padded.append(rb)
    return padded


def _draw_highlight_tokens(
    pdf_doc: pymupdf.Document,
    index: Dict[str, Any],
    token_indices: List[int],
    fill_rgb: Tuple[float, float, float],
    opacity_under: float,
    opacity_over: float,
) -> Dict[int, List[pymupdf.Rect]]:
    """Render vector highlight bars onto pdf_doc pages for the given token indices."""
    words = index["words"]
    has_white_bg = index["has_white_bg"]
    per_page_rects: Dict[int, List[pymupdf.Rect]] = {}
    for k in token_indices:
        _, page_idx, rect = words[k]
        per_page_rects.setdefault(page_idx, []).append(rect)

    drawn_bars: Dict[int, List[pymupdf.Rect]] = {}
    for page_idx, rects in per_page_rects.items():
        page = pdf_doc[page_idx]
        bars = _merge_rects_by_line(rects, page.rect)
        if not bars:
            continue
        use_overlay = has_white_bg[page_idx]
        op = opacity_over if use_overlay else opacity_under
        for bar in bars:
            page.draw_rect(
                bar,
                color=None,
                fill=fill_rgb,
                fill_opacity=op,
                overlay=use_overlay,
                radius=0.08,
            )
        drawn_bars[page_idx] = bars
    return drawn_bars


def _apply_ai_highlights_to_pdf(pdf_doc: pymupdf.Document, job: Dict[str, Any]) -> int:
    """Highlight AI-flagged sentences on uploaded_pdf in Turnitin Cyan / Lavender (skipped when < 19% / * or 0)."""
    ai_pct = float((job.get("ai_result") or {}).get("overall_ai_percent") or 0.0)
    if ai_pct < 19.0:
        return 0
    ai_sents = (job.get("ai_result") or {}).get("sentences") or []
    flagged = sorted(
        (s for s in ai_sents if s.get("label") in ("ai_generated", "ai_paraphrased")),
        key=lambda s: int(s.get("sentence_id", 0)),
    )
    if not flagged:
        return 0

    index = _build_pdf_word_index(pdf_doc)
    cursor = 0
    owned_tokens: set[int] = set()
    highlighted_count = 0

    for s in flagged:
        q_toks = _TOKEN_RE.findall(str(s.get("text") or "").lower())
        span = _locate_token_span(index, q_toks, cursor_pos=cursor)
        if not span:
            continue
        st, en = span
        cursor = max(cursor, st)
        free_tokens = [k for k in range(st, en) if k not in owned_tokens]
        if not free_tokens:
            continue
        owned_tokens.update(free_tokens)
        is_gen = s.get("label") == "ai_generated"
        rgb = _AI_GEN_FILL if is_gen else _AI_PARA_FILL
        op_under, op_over = (0.40, 0.34) if is_gen else (0.35, 0.30)
        _draw_highlight_tokens(pdf_doc, index, free_tokens, rgb, op_under, op_over)
        highlighted_count += 1

    return highlighted_count


def _apply_similarity_highlights_to_pdf(
    pdf_doc: pymupdf.Document,
    job: Dict[str, Any],
) -> Dict[int, List[Tuple[float, int, Tuple[float, float, float]]]]:
    """Highlight plagiarism-matched spans in pastel source colors and collect margin badge coords."""
    plag = job.get("plagiarism_result") or job.get("plag_result") or {}
    matches = plag.get("sentence_matches") or []
    if not matches:
        return {}

    sent_text_map: Dict[int, str] = {}
    for s in (job.get("document") or {}).get("sentences") or []:
        if "id" in s and s.get("text"):
            sent_text_map[int(s["id"])] = str(s["text"])
    for s in (job.get("ai_result") or {}).get("sentences") or []:
        if "sentence_id" in s and s.get("text"):
            sent_text_map.setdefault(int(s["sentence_id"]), str(s["text"]))

    index = _build_pdf_word_index(pdf_doc)
    words = index["words"]
    cursor = 0
    owned_tokens: set[int] = set()
    sent_span_cache: Dict[int, Optional[Tuple[int, int]]] = {}
    page_badges: Dict[int, List[Tuple[float, int, Tuple[float, float, float]]]] = {}

    ordered_matches = sorted(
        matches,
        key=lambda m: (int(m.get("sentence_id", 0)), int(m.get("source_index") or 999)),
    )

    for m in ordered_matches:
        sid = int(m.get("sentence_id", -1))
        src_num = int(m.get("source_index") or 1)
        dark_rgb, light_rgb = _TURNITIN_SIM_PALETTE_FLOAT[(src_num - 1) % len(_TURNITIN_SIM_PALETTE_FLOAT)]

        if sid not in sent_span_cache:
            stext = sent_text_map.get(sid, "")
            q_toks = _TOKEN_RE.findall(stext.lower())
            span = _locate_token_span(index, q_toks, cursor_pos=cursor)
            sent_span_cache[sid] = span
            if span:
                cursor = max(cursor, span[0])
        else:
            span = sent_span_cache[sid]

        if not span:
            continue
        s_st, s_en = span

        sub_spans: List[Tuple[int, int]] = []
        for phrase in m.get("matched_phrases") or []:
            ph_toks = _TOKEN_RE.findall(str(phrase).lower())
            sub = _find_subspan_in_range(words, s_st, s_en, ph_toks)
            if sub:
                sub_spans.append(sub)
        if not sub_spans:
            sub_spans = [(s_st, s_en)]

        for sub_st, sub_en in sub_spans:
            free_tokens = [k for k in range(sub_st, sub_en) if k not in owned_tokens]
            if not free_tokens:
                continue
            owned_tokens.update(free_tokens)
            drawn = _draw_highlight_tokens(pdf_doc, index, free_tokens, light_rgb, 0.82, 0.42)
            for pg_idx, bars in drawn.items():
                if bars:
                    page_badges.setdefault(pg_idx, []).append((min(b.y0 for b in bars), src_num, dark_rgb))

    return page_badges


def _stamp_similarity_margin_badges(
    out_page: pymupdf.Page,
    src_rect: pymupdf.Rect,
    target_rect: pymupdf.Rect,
    badges: List[Tuple[float, int, Tuple[float, float, float]]],
) -> None:
    """Render Turnitin-style rounded left-margin source pill badges with collision avoidance."""
    if not badges:
        return

    scale = min(
        target_rect.width / max(1.0, src_rect.width),
        target_rect.height / max(1.0, src_rect.height),
    )
    dy = target_rect.y0 + (target_rect.height - src_rect.height * scale) / 2.0

    mapped = sorted(
        ((dy + (src_y - src_rect.y0) * scale, src_num, dark_rgb) for src_y, src_num, dark_rgb in badges),
        key=lambda item: (item[0], item[1]),
    )

    deduped: List[Tuple[float, int, Tuple[float, float, float]]] = []
    last_y_by_src: Dict[int, float] = {}
    for y_pos, src_num, dark_rgb in mapped:
        prev_same = last_y_by_src.get(src_num)
        if prev_same is not None and abs(y_pos - prev_same) <= 16.0:
            continue
        last_y_by_src[src_num] = y_pos
        deduped.append((y_pos, src_num, dark_rgb))

    bold_file = str(_NOTO_SANS_BOLD_FONT) if _NOTO_SANS_BOLD_FONT.exists() else None
    fontname = "NotoSansBold" if bold_file else "hebo"
    font_obj = pymupdf.Font(fontfile=bold_file) if bold_file else pymupdf.Font("hebo")
    if bold_file:
        out_page.insert_font(fontname=fontname, fontfile=bold_file)

    pill_h = 13.5
    min_y = 54.0
    max_y = max(min_y, target_rect.height - 56.0 - pill_h)
    prev_placed_y: Optional[float] = None

    for raw_y, src_num, dark_rgb in deduped:
        y = max(min_y, min(max_y, raw_y - 1.5))
        if prev_placed_y is not None and y < prev_placed_y + 15.0:
            y = prev_placed_y + 15.0
        if y > max_y:
            continue
        prev_placed_y = y

        pill_w = 22.0 if src_num >= 100 else 18.5
        pill_rect = pymupdf.Rect(7.5, y, 7.5 + pill_w, y + pill_h)
        out_page.draw_rect(pill_rect, color=None, fill=dark_rgb, fill_opacity=1.0, overlay=True, radius=0.48)

        label = str(src_num)
        fs = 6.0 if src_num >= 100 else 7.0
        tw = font_obj.text_length(label, fontsize=fs)
        tx = pill_rect.x0 + (pill_w - tw) / 2.0
        ty = pill_rect.y0 + (pill_h + fs * 0.72) / 2.0
        out_page.insert_text((tx, ty), label, fontname=fontname, fontsize=fs, color=(1.0, 1.0, 1.0), overlay=True)


def build_full_report_pdf(job: Dict[str, Any], uploads_dir: Optional[Path] = None) -> Tuple[bytes, str]:
    """
    Build the full PDF report:
      Pages 1-2: Cover Page & Overview from Cover_Page_template.docx
      Pages 3+:  Original uploaded research report untouched, with Page 3+ header & footer stamped.
    """
    uploaded_pdf, uncached_docx = _open_uploaded_pdf(job, uploads_dir)
    if uncached_docx is not None:
        uploaded_pdf_bytes = docx_bytes_to_pdf_bytes(uncached_docx.read_bytes())
        try:
            _get_cached_uploaded_pdf_path(uncached_docx).write_bytes(uploaded_pdf_bytes)
        except Exception:
            pass
        uploaded_pdf = pymupdf.open(stream=uploaded_pdf_bytes, filetype="pdf")

    uploaded_pages = len(uploaded_pdf) if uploaded_pdf is not None else None
    docx_bytes, stem = build_cover_docx(job, total_doc_pages=uploaded_pages)
    cover_pdf_bytes = docx_bytes_to_pdf_bytes(docx_bytes)
    out_pdf = pymupdf.open(stream=cover_pdf_bytes, filetype="pdf")

    if uploaded_pdf is not None and len(uploaded_pdf) > 0:
        try:
            _apply_ai_highlights_to_pdf(uploaded_pdf, job)
        except Exception as exc:
            log_diagnostic_event(
                level="WARN_FAILOVER",
                subsystem="cover_generator",
                provider="ai_highlight",
                message=f"AI body highlighting skipped: {type(exc).__name__}: {str(exc)[:180]}",
                job_id=job.get("id"),
            )
        tpl_pdf = pymupdf.open(stream=cover_pdf_bytes, filetype="pdf")
        has_tpl_p3 = len(tpl_pdf) > 2
        if len(out_pdf) > 2:
            out_pdf.delete_pages(from_page=2)
        target_rect = pymupdf.Rect(out_pdf[1].rect) if len(out_pdf) > 1 else pymupdf.Rect(0, 0, 612, 792)
        content_rect = pymupdf.Rect(24.0, 50.0, target_rect.width - 18.0, target_rect.height - 48.0)
        tpl_h = tpl_pdf[2].rect.height if has_tpl_p3 else target_rect.height
        hdr_clip = pymupdf.Rect(0, 0, 105, 48)
        ftr_clip = pymupdf.Rect(0, tpl_h - 48, 105, tpl_h)
        ftr_target = pymupdf.Rect(0, target_rect.height - 48, 105, target_rect.height)
        for src_idx in range(len(uploaded_pdf)):
            p = out_pdf.new_page(width=target_rect.width, height=target_rect.height)
            p.show_pdf_page(content_rect, uploaded_pdf, src_idx, keep_proportion=True)
            if has_tpl_p3:
                p.show_pdf_page(hdr_clip, tpl_pdf, 2, clip=hdr_clip)
                p.show_pdf_page(ftr_target, tpl_pdf, 2, clip=ftr_clip)
        _stamp_submission_headers_footers(
            out_pdf,
            start_idx=2,
            submission_id=_format_vrs_submission_id(job),
            tpl_page=tpl_pdf[2] if has_tpl_p3 else None,
        )
        tpl_pdf.close()
        uploaded_pdf.close()

    result_bytes = out_pdf.tobytes(deflate=True, garbage=3)
    out_pdf.close()
    return result_bytes, stem


def build_similarity_full_report_pdf(job: Dict[str, Any], uploads_dir: Optional[Path] = None) -> Tuple[bytes, str]:
    """
    Build the full Similarity Cover PDF report:
      Pages 1..N: Cover Page, Integrity Overview & Top Sources from Similarity_Cover_Page_template.docx
      Pages N+1+: Original uploaded research report with VeriScholar Integrity Submission header & footer.
    """
    uploaded_pdf, uncached_docx = _open_uploaded_pdf(job, uploads_dir)
    if uncached_docx is not None:
        uploaded_pdf_bytes = docx_bytes_to_pdf_bytes(uncached_docx.read_bytes())
        try:
            _get_cached_uploaded_pdf_path(uncached_docx).write_bytes(uploaded_pdf_bytes)
        except Exception:
            pass
        uploaded_pdf = pymupdf.open(stream=uploaded_pdf_bytes, filetype="pdf")

    uploaded_pages = len(uploaded_pdf) if uploaded_pdf is not None else 0
    docx_bytes, stem = build_similarity_cover_docx(job, total_doc_pages=uploaded_pages or None)
    cover_pdf_bytes = docx_bytes_to_pdf_bytes(docx_bytes)
    out_pdf = pymupdf.open(stream=cover_pdf_bytes, filetype="pdf")
    cover_pages = len(out_pdf)

    if uploaded_pdf is not None and uploaded_pages > 0:
        expected_total = cover_pages + uploaded_pages
        est_pages_in_doc = int((job.get("document") or {}).get("page_count") or uploaded_pages)
        est_sources_count = min(100, len(((job.get("plagiarism_result") or job.get("plag_result") or {}).get("sources") or [])))
        est_cover_pages = (2 + max(1, (est_sources_count + 11) // 12)) if est_sources_count else 2
        if expected_total != (uploaded_pages + est_cover_pages) or est_pages_in_doc != uploaded_pages:
            # Re-render cover only when cover page count differed from estimate so "Page X of Y" is exact
            docx_bytes, stem = build_similarity_cover_docx(
                job, total_doc_pages=uploaded_pages, total_report_pages=expected_total
            )
            cover_pdf_bytes = docx_bytes_to_pdf_bytes(docx_bytes)
            out_pdf.close()
            out_pdf = pymupdf.open(stream=cover_pdf_bytes, filetype="pdf")
            cover_pages = len(out_pdf)

        tpl_pdf = pymupdf.open(stream=cover_pdf_bytes, filetype="pdf")
        sim_badges: Dict[int, List[Tuple[float, int, Tuple[float, float, float]]]] = {}
        try:
            sim_badges = _apply_similarity_highlights_to_pdf(uploaded_pdf, job)
        except Exception as exc:
            log_diagnostic_event(
                level="WARN_FAILOVER",
                subsystem="cover_generator",
                provider="sim_highlight",
                message=f"Similarity body highlighting skipped: {type(exc).__name__}: {str(exc)[:180]}",
                job_id=job.get("id"),
            )
        ref_idx = 0
        target_rect = pymupdf.Rect(out_pdf[ref_idx].rect)
        content_rect = pymupdf.Rect(24.0, 50.0, target_rect.width - 18.0, target_rect.height - 48.0)
        tpl_h = tpl_pdf[ref_idx].rect.height
        hdr_clip = pymupdf.Rect(0, 0, 105, 48)
        ftr_clip = pymupdf.Rect(0, tpl_h - 48, 105, tpl_h)
        ftr_target = pymupdf.Rect(0, target_rect.height - 48, 105, target_rect.height)
        for src_idx in range(uploaded_pages):
            src_rect = uploaded_pdf[src_idx].rect
            p = out_pdf.new_page(width=target_rect.width, height=target_rect.height)
            p.show_pdf_page(content_rect, uploaded_pdf, src_idx, keep_proportion=True)
            _stamp_similarity_margin_badges(p, src_rect, content_rect, sim_badges.get(src_idx, []))
            p.show_pdf_page(hdr_clip, tpl_pdf, ref_idx, clip=hdr_clip)
            p.show_pdf_page(ftr_target, tpl_pdf, ref_idx, clip=ftr_clip)
        _stamp_submission_headers_footers(
            out_pdf,
            start_idx=cover_pages,
            submission_id=_format_vrs_submission_id(job),
            tpl_page=tpl_pdf[ref_idx],
            submission_label="Integrity Submission",
        )
        tpl_pdf.close()
        uploaded_pdf.close()

    result_bytes = out_pdf.tobytes(deflate=True, garbage=3)
    out_pdf.close()
    return result_bytes, stem
