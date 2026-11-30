"""Exact Visual-Fidelity DOCX, Markdown, and TXT exporters for LocalPDF OCR Studio.

Reproduces the original PDF's exact page size, margins, structure, alignment,
font family, font size, bold/italic/underline, colors, indentation, spacing,
borderless layout grids, tables, and native Word RTL (<w:bidi/>) direction —
producing 100% editable Microsoft Word (.docx) files with zero uneditable images.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Optional

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


_BULLET_PREFIX = re.compile(r"^[\u2022\u2023\u25E6\u2043\u2219\-\*\u2013\u2014]\s+")
_NUMBER_PREFIX = re.compile(r"^\(?\d{1,3}[\.\)]\s+")
_RTL_CHARS = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_HEX_COLOR = re.compile(r"^#?([0-9a-fA-F]{6})$")

_ALIGN_MAP = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
}


def _is_rtl_text(text: str) -> bool:
    """Detect if text is predominantly right-to-left (Urdu, Arabic, Persian)."""
    if not text:
        return False
    rtl_count = len(_RTL_CHARS.findall(text))
    return rtl_count >= 2 and (rtl_count / max(1, len(text.strip()))) >= 0.15


def _parse_rgb(hex_str: Optional[str]) -> RGBColor:
    if hex_str:
        m = _HEX_COLOR.match(hex_str.strip())
        if m:
            h = m.group(1)
            return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return RGBColor(0x00, 0x00, 0x00)


def _set_run_font(
    run,
    font_name: str,
    font_size: Optional[float],
    bold: bool = False,
    italic: bool = False,
    underline: bool = False,
    color: Optional[str] = "#000000",
    rtl: bool = False,
) -> None:
    run.bold = bool(bold)
    run.italic = bool(italic)
    run.underline = bool(underline)
    run.font.color.rgb = _parse_rgb(color)

    if font_size and font_size > 0:
        run.font.size = Pt(float(font_size))

    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)

    if rtl:
        cs_font = font_name or "Jameel Noori Nastaleeq"
        rFonts.set(qn("w:cs"), cs_font)
        rFonts.set(qn("w:ascii"), "Calibri")
        rFonts.set(qn("w:hAnsi"), "Calibri")
        if rPr.find(qn("w:rtl")) is None:
            rPr.append(OxmlElement("w:rtl"))
        if font_size and font_size > 0:
            szCs = rPr.find(qn("w:szCs"))
            if szCs is None:
                szCs = OxmlElement("w:szCs")
                rPr.append(szCs)
            szCs.set(qn("w:val"), str(int(round(float(font_size) * 2))))
    else:
        lat_font = font_name or "Calibri"
        run.font.name = lat_font
        rFonts.set(qn("w:ascii"), lat_font)
        rFonts.set(qn("w:hAnsi"), lat_font)


def _set_paragraph_bidi(paragraph) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    if pPr.find(qn("w:bidi")) is None:
        pPr.append(OxmlElement("w:bidi"))


def _set_table_borders(table, bordered: bool) -> None:
    tblPr = table._tbl.tblPr
    existing = tblPr.find(qn("w:tblBorders"))
    if existing is not None:
        tblPr.remove(existing)
    borders = OxmlElement("w:tblBorders")
    val = "single" if bordered else "none"
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), val)
        if bordered:
            el.set(qn("w:sz"), "4")
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "888888")
        borders.append(el)
    tblPr.append(borders)


def _set_table_bidi(table) -> None:
    tblPr = table._tbl.tblPr
    if tblPr.find(qn("w:bidiVisual")) is None:
        tblPr.append(OxmlElement("w:bidiVisual"))


def _set_table_cell_margins(table, top_dxa: int = 25, bottom_dxa: int = 25, left_dxa: int = 60, right_dxa: int = 60) -> None:
    tblPr = table._tbl.tblPr
    existing = tblPr.find(qn("w:tblCellMar"))
    if existing is not None:
        tblPr.remove(existing)
    cellMar = OxmlElement("w:tblCellMar")
    for side, val in (("top", top_dxa), ("bottom", bottom_dxa), ("left", left_dxa), ("right", right_dxa)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        cellMar.append(el)
    tblPr.append(cellMar)


def _set_cell_width_in(cell, width_in: float) -> None:
    cell.width = Inches(width_in)
    tcPr = cell._tc.get_or_add_tcPr()
    existing = tcPr.find(qn("w:tcW"))
    if existing is not None:
        tcPr.remove(existing)
    tcW = OxmlElement("w:tcW")
    tcW.set(qn("w:w"), str(int(round(width_in * 1440))))
    tcW.set(qn("w:type"), "dxa")
    tcPr.append(tcW)


def _apply_paragraph_layout(
    paragraph,
    blk: dict[str, Any],
    is_rtl: bool,
) -> None:
    if is_rtl:
        _set_paragraph_bidi(paragraph)

    align_str = str(blk.get("align") or "").lower()
    if align_str in _ALIGN_MAP:
        paragraph.alignment = _ALIGN_MAP[align_str]
    elif is_rtl:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    pf = paragraph.paragraph_format
    pf.space_before = Pt(max(0.0, float(blk.get("space_before") or 0.0)))
    pf.space_after = Pt(max(0.0, float(blk.get("space_after") if blk.get("space_after") is not None else 4.0)))
    ls = float(blk.get("line_spacing") or 1.15)
    if 0.8 <= ls <= 3.0:
        pf.line_spacing = ls

    left_in = float(blk.get("left_indent_in") or 0.0)
    right_in = float(blk.get("right_indent_in") or 0.0)
    first_in = float(blk.get("first_line_indent_in") or 0.0)
    if left_in > 0:
        pf.left_indent = Inches(min(4.0, left_in))
    if right_in > 0:
        pf.right_indent = Inches(min(4.0, right_in))
    if first_in != 0:
        pf.first_line_indent = Inches(max(-1.0, min(2.0, first_in)))


def _add_styled_runs(
    paragraph,
    blk: dict[str, Any],
    default_font: str,
    is_rtl: bool,
) -> None:
    runs_data = blk.get("runs") or []
    base_font = str(blk.get("font_name") or default_font or ("Jameel Noori Nastaleeq" if is_rtl else "Calibri"))
    base_size = float(blk.get("font_size") or (14.0 if is_rtl else 11.0))
    base_color = str(blk.get("color") or "#000000")
    base_bold = bool(blk.get("bold", False))
    base_italic = bool(blk.get("italic", False))
    base_underline = bool(blk.get("underline", False))

    if runs_data:
        for r_item in runs_data:
            r_text = str(r_item.get("text", ""))
            if not r_text:
                continue
            r_rtl = is_rtl or _is_rtl_text(r_text)
            run = paragraph.add_run(r_text)
            _set_run_font(
                run,
                font_name=str(r_item.get("font_name") or base_font),
                font_size=float(r_item.get("font_size") or base_size),
                bold=bool(r_item.get("bold", base_bold)),
                italic=bool(r_item.get("italic", base_italic)),
                underline=bool(r_item.get("underline", base_underline)),
                color=str(r_item.get("color") or base_color),
                rtl=r_rtl,
            )
    else:
        text = str(blk.get("text", ""))
        run = paragraph.add_run(text)
        _set_run_font(
            run,
            font_name=base_font,
            font_size=base_size,
            bold=base_bold,
            italic=base_italic,
            underline=base_underline,
            color=base_color,
            rtl=is_rtl,
        )


def build_docx_bytes(
    pages: list[dict[str, Any]],
    title: str = "Converted Document",
    include_page_breaks: bool = True,
) -> bytes:
    """Build a 100% editable, visually faithful Microsoft Word (.docx) document."""
    doc = Document()

    first_page = pages[0] if pages else {}
    first_layout = first_page.get("page_layout") or {}
    margins = first_layout.get("margins_in") or {}
    top_m = float(margins.get("top", 0.65))
    bot_m = float(margins.get("bottom", 0.65))
    left_m = float(margins.get("left", 0.7))
    right_m = float(margins.get("right", 0.7))

    # Match exact PDF page size (e.g. A4 = 595 x 842 pt)
    pdf_w = float(first_page.get("width") or 595.0)
    pdf_h = float(first_page.get("height") or 842.0)
    if pdf_w < 200 or pdf_h < 200:
        pdf_w, pdf_h = 595.0, 842.0

    for section in doc.sections:
        section.page_width = Pt(pdf_w)
        section.page_height = Pt(pdf_h)
        section.top_margin = Inches(max(0.25, min(2.0, top_m)))
        section.bottom_margin = Inches(max(0.25, min(2.0, bot_m)))
        section.left_margin = Inches(max(0.25, min(2.0, left_m)))
        section.right_margin = Inches(max(0.25, min(2.0, right_m)))

    usable_width_in = max(3.0, (pdf_w / 72.0) - left_m - right_m)

    # Neutral black default Normal style (never blue!)
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    normal_style.paragraph_format.space_before = Pt(0)
    normal_style.paragraph_format.space_after = Pt(4)
    normal_style.paragraph_format.line_spacing = 1.15

    doc.core_properties.title = title
    doc.core_properties.comments = "Generated by LocalPDF OCR Studio (Exact Visual Replica — 100% Editable)"

    for idx, page in enumerate(pages):
        if idx > 0 and include_page_breaks:
            doc.add_page_break()

        page_layout = page.get("page_layout") or {}
        page_dir = str(page_layout.get("page_direction") or "").lower()
        default_font = str(page_layout.get("default_font") or "")
        exact_replica = bool(page_layout.get("exact_replica", False))

        blocks = page.get("blocks", [])
        if not blocks:
            raw = (page.get("raw_text") or "").strip()
            if raw:
                for para in raw.split("\n\n"):
                    if para.strip():
                        p = doc.add_paragraph()
                        rtl = page_dir == "rtl" or _is_rtl_text(para)
                        if rtl:
                            _set_paragraph_bidi(p)
                            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                        run = p.add_run(para.strip())
                        _set_run_font(run, default_font, 14.0 if rtl else 11.0, rtl=rtl)
            continue

        for blk in blocks:
            kind = str(blk.get("kind", "paragraph"))

            # Vertical blank spacer (e.g. signature area)
            if kind == "spacer":
                p = doc.add_paragraph()
                h_pt = max(4.0, min(140.0, float(blk.get("height_pt") or 16.0)))
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(h_pt)
                p.paragraph_format.line_spacing = 1.0
                continue

            # Bordered Table OR Borderless Layout Grid (side-by-side header / columns)
            if kind in ("table", "layout_grid"):
                rows = blk.get("rows") or []
                if not rows:
                    continue
                col_count = max(len(r) for r in rows)
                if col_count == 0:
                    continue

                bordered = bool(blk.get("bordered", kind == "table"))
                blk_dir = str(blk.get("direction") or page_dir or "").lower()
                # Infer RTL from cell contents if not explicitly specified
                if blk_dir not in ("rtl", "ltr"):
                    sample_text = " ".join(
                        (c.get("text", "") if isinstance(c, dict) else str(c or ""))
                        for r in rows for c in r
                    )
                    blk_dir = "rtl" if _is_rtl_text(sample_text) else "ltr"
                is_rtl_tbl = blk_dir == "rtl"

                table = doc.add_table(rows=len(rows), cols=col_count)
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                table.autofit = False
                _set_table_borders(table, bordered=bordered)
                _set_table_cell_margins(
                    table,
                    top_dxa=20 if not bordered else 50,
                    bottom_dxa=20 if not bordered else 50,
                    left_dxa=40 if not bordered else 80,
                    right_dxa=40 if not bordered else 80,
                )
                if is_rtl_tbl:
                    _set_table_bidi(table)

                # Compute exact column widths in inches
                pcts = [float(x) for x in (blk.get("col_widths_pct") or []) if float(x) > 0]
                if len(pcts) == col_count and sum(pcts) > 0:
                    total_pct = sum(pcts)
                    col_widths = [usable_width_in * (p / total_pct) for p in pcts]
                else:
                    col_widths = [usable_width_in / col_count] * col_count

                for r_idx, row_vals in enumerate(rows):
                    for c_idx in range(col_count):
                        raw_cell = row_vals[c_idx] if c_idx < len(row_vals) else ""
                        cell = table.cell(r_idx, c_idx)
                        _set_cell_width_in(cell, col_widths[c_idx])
                        p = cell.paragraphs[0]
                        p.paragraph_format.space_before = Pt(0)
                        p.paragraph_format.space_after = Pt(2)
                        p.paragraph_format.line_spacing = 1.15

                        if isinstance(raw_cell, dict):
                            c_text = str(raw_cell.get("text", "") or "").strip()
                            c_rtl = is_rtl_tbl or _is_rtl_text(c_text)
                            if c_rtl:
                                _set_paragraph_bidi(p)
                            c_align = str(raw_cell.get("align") or "").lower()
                            if c_align in _ALIGN_MAP:
                                p.alignment = _ALIGN_MAP[c_align]
                            elif c_rtl:
                                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                            _add_styled_runs(
                                p,
                                {
                                    "text": c_text,
                                    "runs": raw_cell.get("runs") or [],
                                    "font_name": raw_cell.get("font_name") or blk.get("font_name") or default_font,
                                    "font_size": raw_cell.get("font_size") or blk.get("font_size") or (14.0 if c_rtl else 10.5),
                                    "bold": raw_cell.get("bold", (bordered and r_idx == 0)),
                                    "italic": raw_cell.get("italic", False),
                                    "underline": raw_cell.get("underline", False),
                                    "color": raw_cell.get("color") or blk.get("color") or "#000000",
                                },
                                default_font=default_font,
                                is_rtl=c_rtl,
                            )
                        else:
                            c_text = str(raw_cell or "").strip()
                            c_rtl = is_rtl_tbl or _is_rtl_text(c_text)
                            if c_rtl:
                                _set_paragraph_bidi(p)
                                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                            run = p.add_run(c_text)
                            _set_run_font(
                                run,
                                font_name=str(blk.get("font_name") or default_font),
                                font_size=float(blk.get("font_size") or (14.0 if c_rtl else 10.5)),
                                bold=(bordered and r_idx == 0),
                                color=str(blk.get("color") or "#000000"),
                                rtl=c_rtl,
                            )

                # Small spacer after table/grid if requested
                sa = float(blk.get("space_after") if blk.get("space_after") is not None else 4.0)
                if sa > 0:
                    sp = doc.add_paragraph()
                    sp.paragraph_format.space_before = Pt(0)
                    sp.paragraph_format.space_after = Pt(sa)
                    sp.paragraph_format.line_spacing = 1.0
                continue

            # Regular text block (paragraph, heading1, heading2, list_item)
            text = str(blk.get("text", "") or "").strip()
            runs_data = blk.get("runs") or []
            if not text and not runs_data:
                continue

            blk_dir = str(blk.get("direction") or page_dir or "").lower()
            is_rtl = (blk_dir == "rtl") or _is_rtl_text(text)

            if kind == "list_item" and not exact_replica:
                if _BULLET_PREFIX.match(text):
                    clean = _BULLET_PREFIX.sub("", text).strip()
                    p = doc.add_paragraph(style="List Bullet")
                elif _NUMBER_PREFIX.match(text):
                    clean = _NUMBER_PREFIX.sub("", text).strip()
                    p = doc.add_paragraph(style="List Number")
                else:
                    clean = text
                    p = doc.add_paragraph(style="List Bullet")
                _apply_paragraph_layout(p, blk, is_rtl)
                _add_styled_runs(p, {**blk, "text": clean, "runs": []}, default_font, is_rtl)
            elif kind in ("heading1", "heading2") and not exact_replica:
                # Preserve black color and clean typography instead of changing colors
                p = doc.add_paragraph()
                _apply_paragraph_layout(p, blk, is_rtl)
                h_size = float(blk.get("font_size") or (16.0 if kind == "heading1" else 13.5))
                _add_styled_runs(
                    p,
                    {**blk, "bold": True, "font_size": h_size, "color": blk.get("color") or "#000000"},
                    default_font,
                    is_rtl,
                )
            else:
                # Exact visual replica paragraph
                p = doc.add_paragraph()
                _apply_paragraph_layout(p, blk, is_rtl)
                _add_styled_runs(p, blk, default_font, is_rtl)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _cell_text(c: Any) -> str:
    if isinstance(c, dict):
        return str(c.get("text", "") or "").strip()
    return str(c or "").strip()


def build_txt(pages: list[dict[str, Any]], include_page_headers: bool = False) -> str:
    """Export all pages to clean plain text."""
    out: list[str] = []
    for page in pages:
        page_num = page.get("page_number", 1)
        lines: list[str] = []
        if include_page_headers:
            lines.append(f"=== Page {page_num} ===")
        for blk in page.get("blocks", []):
            kind = blk.get("kind", "paragraph")
            if kind == "spacer":
                continue
            if kind in ("table", "layout_grid") and blk.get("rows"):
                lines.append("\n".join(" | ".join(_cell_text(c) for c in r) for r in blk["rows"]))
            else:
                t = str(blk.get("text", "") or "").strip()
                if t:
                    lines.append(t)
        if lines:
            out.append("\n\n".join(lines))
    return "\n\n".join(out)


def build_markdown(pages: list[dict[str, Any]]) -> str:
    """Export all pages to clean Markdown."""
    sections: list[str] = []
    for idx, page in enumerate(pages):
        parts: list[str] = []
        if len(pages) > 1:
            parts.append(f"<!-- Page {page.get('page_number', idx + 1)} -->")
        for blk in page.get("blocks", []):
            kind = blk.get("kind", "paragraph")
            text = str(blk.get("text", "") or "").strip()
            if kind == "spacer":
                continue
            if kind in ("table", "layout_grid") and blk.get("rows"):
                rows = [[_cell_text(c) for c in r] for r in blk["rows"]]
                col_n = max(len(r) for r in rows)
                norm = [r + [""] * (col_n - len(r)) for r in rows]
                md_tbl = [
                    "| " + " | ".join(norm[0]) + " |",
                    "| " + " | ".join(["---"] * col_n) + " |",
                ]
                for r in norm[1:]:
                    md_tbl.append("| " + " | ".join(r) + " |")
                parts.append("\n".join(md_tbl))
            elif not text:
                continue
            elif kind == "heading1":
                parts.append(f"# {text}")
            elif kind == "heading2":
                parts.append(f"## {text}")
            elif kind == "list_item":
                if _BULLET_PREFIX.match(text):
                    parts.append("- " + _BULLET_PREFIX.sub("", text).strip())
                else:
                    parts.append(text)
            else:
                parts.append(text)
        if parts:
            sections.append("\n\n".join(parts))
    return "\n\n---\n\n".join(sections)


def save_docx(pages: list[dict[str, Any]], dest: Path, title: str = "Converted Document") -> Path:
    dest.write_bytes(build_docx_bytes(pages, title=title))
    return dest
