"""
Document Parser & Academic Section Extractor.
Supports PDF (PyMuPDF), DOCX (python-docx), and plain text.
Classifies blocks into: cover, heading, prose, list_item, table, reference.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class SentenceUnit:
    id: int
    text: str
    page: int
    section: str  # cover, heading, prose, list_item, table, reference
    paragraph_id: int
    word_count: int
    char_start: int
    char_end: int
    is_quote: bool = False
    qualifies_for_ai: bool = True
    qualifies_for_plagiarism: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedDocument:
    filename: str
    file_size: int
    page_count: int
    full_text: str
    word_count: int
    char_count: int
    qualifying_ai_words: int
    qualifying_plagiarism_words: int
    sentences: List[SentenceUnit] = field(default_factory=list)
    paragraphs: List[Dict[str, Any]] = field(default_factory=list)
    references_start_index: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "file_size": self.file_size,
            "page_count": self.page_count,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "qualifying_ai_words": self.qualifying_ai_words,
            "qualifying_plagiarism_words": self.qualifying_plagiarism_words,
            "references_start_index": self.references_start_index,
            "metadata": self.metadata,
            "paragraphs": self.paragraphs,
            "sentences": [s.to_dict() for s in self.sentences],
        }


# Regex patterns for academic structure detection
_REF_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.?\s*)?(?:references|bibliography|works\s+cited|literature\s+cited)\s*:?\s*$",
    re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?|[A-Z]\.)\s+[A-Z][A-Za-z0-9\s,&/\-()]{2,90}$"
)
_ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z0-9\s.,:;?&/\-()]{4,220}$")
_BULLET_RE = re.compile(r"^\s*(?:[\u2022\u25cf\u25cb\u25aa\uf0b7•\-–—*]|\d+[\.\)]|[a-zA-Z][\.\)])\s+")
_COVER_KEYWORDS_RE = re.compile(
    r"\b(?:synopsis|dissertation|thesis|submitted\s+to|name\s+of\s+candidate|"
    r"name\s+of\s+supervisor|rtmc\s+no|roll\s+no|registration\s+no|specialty\s*/\s*faculty|"
    r"duration\s+of\s+study|study\s+setting|college\s+of\s+physicians|university\s+of)\b",
    re.IGNORECASE,
)
_FORMULA_RE = re.compile(r"[=×÷±≤≥∑√]|Z[₁1]|P[₁1]\s*\(")
_CITATION_REF_LINE_RE = re.compile(
    r"^\s*(?:\[\d+\]|\d+\.)\s+[A-Z][a-zA-Z\-]+[\s,]+[A-Z]{1,3}\b"
)


def _clean_text(text: str) -> str:
    """Clean PDF extraction artifacts, soft hyphens, replacement chars, and broken line wraps."""
    if not text:
        return ""
    # Replace PDF soft hyphen / replacement char between letters (e.g., gonadotropin\ufffdreleasing)
    text = re.sub(r"([a-zA-Z])\ufffd([a-zA-Z])", r"\1-\2", text)
    text = text.replace("\ufffd", "-")
    text = text.replace("\u00ad", "")  # soft hyphen
    text = text.replace("\uf0b7", "•")  # Wingdings bullet
    text = text.replace("\xa0", " ")
    # Fix hyphenated line breaks: "word-\nnext" -> "word-next" or "wordnext"
    text = re.sub(r"([a-zA-Z])-\s*\n\s*([a-z])", r"\1-\2", text)
    # Collapse multiple spaces
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _split_sentences(text: str) -> List[str]:
    """
    Academic-aware sentence splitter that preserves abbreviations
    (Dr., Prof., et al., vs., e.g., i.e., Fig., Eq., No., Jan., mg/dL., etc.)
    and decimal numbers (10.7%, 23.0 kg/m²).
    """
    if not text or not text.strip():
        return []

    # Protect common academic abbreviations from triggering sentence splits
    abbrevs = [
        "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "St.", "vs.", "etc.", "e.g.", "i.e.",
        "al.", "Fig.", "Figs.", "Eq.", "Eqs.", "No.", "Vol.", "pp.", "Ref.", "Refs.",
        "approx.", "min.", "max.", "Jan.", "Feb.", "Mar.", "Apr.", "Aug.", "Sept.",
        "Oct.", "Nov.", "Dec.", "Inc.", "Ltd.", "Dept.", "Univ.", "Hosp.", "Assoc.",
        "Clin.", "Med.", "Surg.", "Endocrinol.", "Gynaecol.", "Obstet.", "Reprod.",
    ]
    protected = text
    placeholders: List[Tuple[str, str]] = []
    for idx, abbr in enumerate(abbrevs):
        token = f"__ABBR{idx}__"
        if abbr in protected:
            protected = protected.replace(abbr, token)
            placeholders.append((token, abbr))

    # Protect numbered list prefixes at start like "1. " or "14. "
    protected = re.sub(r"^(\s*\d+)\.\s+", r"\1__DOT__ ", protected)

    # Split on sentence-ending punctuation followed by whitespace and uppercase/quote/bracket
    raw_parts = re.split(
        r"(?<=[.!?])(?:\s*\[\d+(?:[,\-–]\d+)*\])?\s+(?=[A-Z\"'\(\[\d])",
        protected,
    )

    sentences: List[str] = []
    for part in raw_parts:
        s = part.replace("__DOT__", ".")
        for token, abbr in placeholders:
            s = s.replace(token, abbr)
        s = s.strip()
        if s:
            sentences.append(s)

    return sentences


def _count_words(text: str) -> int:
    """Standard MS Word / WordCounter whitespace word count (exact match: 2,555 on CPSP synopsis)."""
    if not text:
        return 0
    return len([tok for tok in text.split() if tok != "|"])


def _is_quoted_sentence(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) >= 10:
        if (stripped.startswith('"') and stripped.endswith('"')) or (
            stripped.startswith("“") and stripped.endswith("”")
        ):
            return True
    # More than 70% of characters inside quotation marks
    quoted_chars = sum(len(m.group(0)) for m in re.finditer(r'["“][^"”]{10,}["”]', stripped))
    return len(stripped) > 0 and (quoted_chars / len(stripped)) > 0.70


def _normalize_hf_text(text: str) -> str:
    """Normalize potential running header/footer text across pages."""
    norm = re.sub(r"\d+", "#", (text or "").lower())
    return re.sub(r"\s+", " ", norm).strip()


def _merge_pdf_block_lines(text: str) -> List[str]:
    """Merge wrapped lines within a paragraph block unless they start distinct headings/bullets."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    merged: List[str] = []
    current_buf: List[str] = []
    for ln in lines:
        if _BULLET_RE.match(ln) or _REF_HEADING_RE.match(ln) or _NUMBERED_HEADING_RE.match(ln):
            if current_buf:
                t = _clean_text(" ".join(current_buf))
                if t:
                    merged.append(t)
                current_buf = []
            current_buf.append(ln)
        else:
            current_buf.append(ln)
    if current_buf:
        t = _clean_text(" ".join(current_buf))
        if t:
            merged.append(t)
    return merged


def _sort_page_items_reading_order(
    items: List[Tuple[float, float, float, float, Any, bool]],
    page_width: float,
) -> List[Tuple[float, float, float, float, Any, bool]]:
    """Sort page items in column-aware reading order (handles 2-column academic layouts)."""
    if not items or page_width <= 0:
        return sorted(items, key=lambda it: (round(it[1], 1), round(it[0], 1)))

    mid_x = page_width * 0.5
    tol = page_width * 0.04
    max_col_width = page_width * 0.58

    left: List[Tuple[float, float, float, float, Any, bool]] = []
    right: List[Tuple[float, float, float, float, Any, bool]] = []
    full: List[Tuple[float, float, float, float, Any, bool]] = []

    for it in items:
        x0, _y0, x1, _y1, _payload, _is_table = it
        width = x1 - x0
        if x1 <= mid_x + tol and width < max_col_width:
            left.append(it)
        elif x0 >= mid_x - tol and width < max_col_width:
            right.append(it)
        else:
            full.append(it)

    if len(left) >= 2 and len(right) >= 2:
        full.sort(key=lambda it: (round(it[1], 1), round(it[0], 1)))
        left.sort(key=lambda it: (round(it[1], 1), round(it[0], 1)))
        right.sort(key=lambda it: (round(it[1], 1), round(it[0], 1)))

        ordered: List[Tuple[float, float, float, float, Any, bool]] = []
        y_lo = float("-inf")
        for f_it in full:
            y_hi = f_it[1]
            band_left = [it for it in left if y_lo <= it[1] < y_hi]
            band_right = [it for it in right if y_lo <= it[1] < y_hi]
            ordered.extend(band_left)
            ordered.extend(band_right)
            ordered.append(f_it)
            y_lo = y_hi

        ordered.extend(it for it in left if it[1] >= y_lo)
        ordered.extend(it for it in right if it[1] >= y_lo)
        return ordered

    return sorted(items, key=lambda it: (round(it[1], 1), round(it[0], 1)))


def _extract_pdf_blocks(file_path: Path) -> Tuple[int, List[Tuple[int, str, bool]]]:
    """
    Extract structured text blocks from PDF using layout-aware PyMuPDF:
    - Pass 1: Detect repeating running headers/footers across pages.
    - Pass 2: Extract structured tables via find_tables() without duplicating raw text.
    - Pass 3: Sort items in 2-column-aware reading order.
    Returns (page_count, list of (page_num, paragraph_text, is_table_hint)).
    """
    import pymupdf
    try:
        pymupdf.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass

    doc = pymupdf.open(str(file_path))
    page_count = len(doc)

    # Pass 1: Collect candidate running header/footer frequencies across pages
    hf_pages: Dict[str, set] = {}
    cached_page_blocks: List[Tuple[int, float, float, List[Any]]] = []
    for page_idx, page in enumerate(doc, start=1):
        p_rect = page.rect
        raw_blocks = page.get_text("blocks")
        cached_page_blocks.append((page_idx, float(p_rect.width), float(p_rect.height), raw_blocks))
        if page_count >= 3 and p_rect.height > 0:
            top_cut = p_rect.height * 0.09
            bot_cut = p_rect.height * 0.91
            for b in raw_blocks:
                if b[6] != 0:
                    continue
                if b[1] < top_cut or b[3] > bot_cut:
                    text = _clean_text(b[4])
                    if text and _count_words(text) <= 20:
                        norm = _normalize_hf_text(text)
                        if norm:
                            hf_pages.setdefault(norm, set()).add(page_idx)

    repeating_hf = set()
    if page_count >= 3:
        min_pages = max(3, int(page_count * 0.35))
        repeating_hf = {norm for norm, pgs in hf_pages.items() if len(pgs) >= min_pages}

    blocks_out: List[Tuple[int, str, bool]] = []

    # Pass 2 & 3: Tables, block deduplication, and column-aware reading order
    for page_idx, page_width, page_height, raw_blocks in cached_page_blocks:
        page = doc[page_idx - 1]
        page_items: List[Tuple[float, float, float, float, Any, bool]] = []
        extracted_table_rects: List[Any] = []

        try:
            tabs = page.find_tables()
            if tabs and tabs.tables:
                for t in tabs.tables:
                    rows = t.extract() or []
                    table_rows: List[str] = []
                    for row in rows:
                        clean_cells: List[str] = []
                        prev_cell: Optional[str] = None
                        for cell in (row or []):
                            if cell is None:
                                prev_cell = None
                                continue
                            ct = _clean_text(str(cell).replace("\n", " "))
                            if ct and ct != prev_cell:
                                clean_cells.append(ct)
                            prev_cell = ct
                        if clean_cells:
                            table_rows.append(" | ".join(clean_cells))
                    if table_rows:
                        tr = pymupdf.Rect(t.bbox)
                        extracted_table_rects.append(tr)
                        page_items.append((float(tr.x0), float(tr.y0), float(tr.x1), float(tr.y1), table_rows, True))
        except Exception:
            extracted_table_rects = []

        top_cut = page_height * 0.09 if page_height > 0 else 0.0
        bot_cut = page_height * 0.91 if page_height > 0 else float("inf")

        for b in raw_blocks:
            if b[6] != 0:  # skip image blocks
                continue
            text = _clean_text(b[4])
            if not text:
                continue
            # Skip standalone page numbers (e.g., "1", "2", "Page 1 of 9")
            if re.match(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\d{1,3})$", text, re.IGNORECASE):
                continue
            if repeating_hf and (b[1] < top_cut or b[3] > bot_cut) and _count_words(text) <= 20:
                if _normalize_hf_text(text) in repeating_hf:
                    continue

            rect = pymupdf.Rect(b[0], b[1], b[2], b[3])
            rect_area = rect.get_area()
            if rect_area > 0 and any(((rect & tr).get_area() / rect_area) >= 0.50 for tr in extracted_table_rects):
                continue

            page_items.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), text, False))

        ordered_items = _sort_page_items_reading_order(page_items, page_width)
        for _x0, _y0, _x1, _y1, payload, is_table in ordered_items:
            if is_table:
                for row_text in payload:
                    blocks_out.append((page_idx, row_text, True))
            else:
                for merged_text in _merge_pdf_block_lines(payload):
                    blocks_out.append((page_idx, merged_text, False))

    doc.close()
    return page_count, blocks_out


_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"


def _extract_textbox_paragraphs(element) -> List[str]:
    """Extract paragraphs inside Word textboxes (w:txbxContent), skipping VML mc:Fallback duplicates."""
    texts: List[str] = []

    def _walk(node) -> None:
        if node.tag == _MC_FALLBACK or node.tag.endswith("}Fallback"):
            return
        if node.tag == f"{_W_NS}txbxContent" or node.tag.endswith("}txbxContent"):
            for p in node.iter():
                if p.tag == f"{_W_NS}p" or p.tag.endswith("}p"):
                    t = _clean_text("".join(p.itertext()))
                    if t:
                        texts.append(t)
            return
        for child in node:
            _walk(child)

    _walk(element)
    return texts


def _extract_docx_notes(doc) -> List[str]:
    """Extract substantive footnotes and endnotes from a DOCX package."""
    from docx.oxml import parse_xml

    notes: List[str] = []
    skip_types = {"separator", "continuationSeparator", "continuationNotice"}
    skip_ids = {"-1", "0"}

    try:
        parts = list(doc.part.package.parts)
    except Exception:
        return notes

    for part in parts:
        partname = str(getattr(part, "partname", "")).lower()
        if not (partname.endswith("/footnotes.xml") or partname.endswith("/endnotes.xml")):
            continue
        try:
            root = parse_xml(part.blob)
        except Exception:
            continue
        for child in root:
            if not (child.tag.endswith("}footnote") or child.tag.endswith("}endnote")):
                continue
            note_type = child.get(f"{_W_NS}type") or child.get("type")
            note_id = child.get(f"{_W_NS}id") or child.get("id")
            if note_type in skip_types or note_id in skip_ids:
                continue
            para_parts: List[str] = []
            for p in child:
                if p.tag == f"{_W_NS}p" or p.tag.endswith("}p"):
                    pt = _clean_text("".join(p.itertext()))
                    if pt:
                        para_parts.append(pt)
            joined = _clean_text(" ".join(para_parts))
            if joined:
                notes.append(joined)

    return notes


def _extract_docx_blocks(file_path: Path) -> Tuple[int, List[Tuple[int, str, bool]]]:
    """Extract paragraphs, textboxes, tables, and footnotes/endnotes from DOCX in body order."""
    import docx
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = docx.Document(str(file_path))
    blocks_out: List[Tuple[int, str, bool]] = []
    words_so_far = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = _clean_text(para.text)
            if text:
                page_est = max(1, (words_so_far // 300) + 1)
                blocks_out.append((page_est, text, False))
                words_so_far += _count_words(text)

            seen_tb: set = set()
            for tb_text in _extract_textbox_paragraphs(child):
                if tb_text == text or tb_text in seen_tb:
                    continue
                seen_tb.add(tb_text)
                page_est = max(1, (words_so_far // 300) + 1)
                blocks_out.append((page_est, tb_text, False))
                words_so_far += _count_words(tb_text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            for row in table.rows:
                seen_tcs = set()
                cell_texts = []
                for cell in row.cells:
                    if cell._tc in seen_tcs:
                        continue
                    seen_tcs.add(cell._tc)
                    ct = _clean_text(cell.text)
                    if ct:
                        cell_texts.append(ct)
                row_text = " | ".join(cell_texts)
                if row_text:
                    page_est = max(1, (words_so_far // 300) + 1)
                    blocks_out.append((page_est, row_text, True))
                    words_so_far += _count_words(row_text)

    notes = _extract_docx_notes(doc)
    if notes:
        ref_idx: Optional[int] = None
        for idx, (_p, blk_text, _is_tbl) in enumerate(blocks_out):
            if _REF_HEADING_RE.match(blk_text):
                ref_idx = idx
                break

        if ref_idx is not None:
            note_page = blocks_out[ref_idx][0]
            note_blocks = [(note_page, n, False) for n in notes]
            blocks_out = blocks_out[:ref_idx] + note_blocks + blocks_out[ref_idx:]
            words_so_far += sum(_count_words(n) for n in notes)
        else:
            for n in notes:
                page_est = max(1, (words_so_far // 300) + 1)
                blocks_out.append((page_est, n, False))
                words_so_far += _count_words(n)

    page_count = max(1, (words_so_far // 300) + 1)
    return page_count, blocks_out


def _extract_txt_blocks(text: str) -> Tuple[int, List[Tuple[int, str, bool]]]:
    """Split raw text into paragraphs."""
    raw_paras = re.split(r"\n\s*\n+", text.replace("\r\n", "\n"))
    blocks_out: List[Tuple[int, str, bool]] = []
    words_so_far = 0
    for rp in raw_paras:
        cleaned = _clean_text(" ".join(ln.strip() for ln in rp.splitlines() if ln.strip()))
        if not cleaned:
            continue
        page_est = max(1, (words_so_far // 300) + 1)
        blocks_out.append((page_est, cleaned, False))
        words_so_far += _count_words(cleaned)
    page_count = max(1, (words_so_far // 300) + 1)
    return page_count, blocks_out


_DOCLING_CONVERTER = None


def _get_docling_converter():
    """Lazy-load singleton IBM Docling DocumentConverter with table & OCR support."""
    global _DOCLING_CONVERTER
    if _DOCLING_CONVERTER is not None:
        return _DOCLING_CONVERTER

    from docling.document_converter import DocumentConverter

    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import PdfFormatOption

        pipeline_options = PdfPipelineOptions()
        if hasattr(pipeline_options, "do_table_structure"):
            pipeline_options.do_table_structure = True
        if hasattr(pipeline_options, "do_ocr"):
            pipeline_options.do_ocr = True

        _DOCLING_CONVERTER = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            }
        )
    except Exception:
        _DOCLING_CONVERTER = DocumentConverter()

    return _DOCLING_CONVERTER


def _extract_pdf_blocks_docling(file_path: Path) -> Tuple[int, List[Tuple[int, str, bool]]]:
    """Extract PDF blocks in semantic reading order using IBM Docling (Tier-2 fallback)."""
    converter = _get_docling_converter()
    result = converter.convert(str(file_path))
    dl_doc = result.document
    page_count = max(1, len(getattr(dl_doc, "pages", {}) or {}))
    blocks_out: List[Tuple[int, str, bool]] = []

    for item, _level in dl_doc.iterate_items():
        prov = getattr(item, "prov", None)
        page_no = int(prov[0].page_no) if prov and getattr(prov[0], "page_no", None) else 1
        label = str(getattr(item, "label", "")).lower()
        if any(skip_lbl in label for skip_lbl in ("page_header", "page_footer", "picture")):
            continue

        is_table_item = ("table" in label) or hasattr(item, "export_to_dataframe")
        if is_table_item:
            extracted_rows: List[str] = []
            data_obj = getattr(item, "data", None)
            grid = getattr(data_obj, "grid", None) if data_obj is not None else None
            if grid:
                for row in grid:
                    clean_cells: List[str] = []
                    prev_cell: Optional[str] = None
                    for cell in (row or []):
                        ct = _clean_text(str(getattr(cell, "text", "") or "").replace("\n", " "))
                        if ct and ct != prev_cell:
                            clean_cells.append(ct)
                        prev_cell = ct if ct else None
                    if clean_cells:
                        extracted_rows.append(" | ".join(clean_cells))
            elif hasattr(item, "export_to_dataframe"):
                try:
                    df = item.export_to_dataframe(doc=dl_doc)
                except TypeError:
                    df = item.export_to_dataframe()
                cols = [_clean_text(str(c)) for c in getattr(df, "columns", [])]
                if any(cols):
                    extracted_rows.append(" | ".join(c for c in cols if c))
                for row_vals in getattr(df, "values", []):
                    clean_cells = []
                    prev_cell = None
                    for val in row_vals:
                        ct = _clean_text(str(val or "").replace("\n", " "))
                        if ct and ct != prev_cell:
                            clean_cells.append(ct)
                        prev_cell = ct if ct else None
                    if clean_cells:
                        extracted_rows.append(" | ".join(clean_cells))

            for row_text in extracted_rows:
                blocks_out.append((page_no, row_text, True))
        else:
            raw_item_text = getattr(item, "text", None)
            if not raw_item_text:
                continue
            text = _clean_text(str(raw_item_text))
            if not text:
                continue
            if re.match(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\d{1,3})$", text, re.IGNORECASE):
                continue
            for merged_text in _merge_pdf_block_lines(text):
                blocks_out.append((page_no, merged_text, False))

    return page_count, blocks_out


def parse_document(
    file_path: Optional[Path] = None,
    raw_text: Optional[str] = None,
    filename: str = "document.txt",
    pdf_engine: str = "auto",
) -> ParsedDocument:
    """Parse a PDF, DOCX, or raw text into structured academic sections and sentences."""
    file_size = 0
    engine_used = "plain_text"
    if file_path is not None:
        file_path = Path(file_path)
        filename = file_path.name
        file_size = file_path.stat().st_size if file_path.exists() else 0
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            mode = (pdf_engine or "auto").strip().lower()
            if mode == "pymupdf":
                page_count, raw_blocks = _extract_pdf_blocks(file_path)
                engine_used = "pymupdf_layout"
            elif mode == "docling":
                try:
                    page_count, raw_blocks = _extract_pdf_blocks_docling(file_path)
                    engine_used = "docling"
                except Exception as exc:
                    logger.warning("Docling PDF parsing failed (%s); falling back to PyMuPDF.", exc)
                    page_count, raw_blocks = _extract_pdf_blocks(file_path)
                    engine_used = "pymupdf_layout_fallback"
            else:
                page_count, raw_blocks = _extract_pdf_blocks(file_path)
                engine_used = "pymupdf_layout"
                total_pdf_words = sum(_count_words(t) for _, t, _ in raw_blocks)
                avg_wpp = total_pdf_words / max(1, page_count)
                if len(raw_blocks) == 0 or avg_wpp < 25:
                    try:
                        dl_pages, dl_blocks = _extract_pdf_blocks_docling(file_path)
                        dl_words = sum(_count_words(t) for _, t, _ in dl_blocks)
                        if dl_words > total_pdf_words:
                            page_count, raw_blocks = dl_pages, dl_blocks
                            engine_used = "docling_auto_fallback"
                    except Exception as exc:
                        logger.warning("Docling auto fallback failed (%s); keeping PyMuPDF output.", exc)
        elif ext == ".docx":
            page_count, raw_blocks = _extract_docx_blocks(file_path)
            engine_used = "docx_ooxml"
        else:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            page_count, raw_blocks = _extract_txt_blocks(content)
            engine_used = "plain_text"
    else:
        content = raw_text or ""
        file_size = len(content.encode("utf-8"))
        page_count, raw_blocks = _extract_txt_blocks(content)
        engine_used = "plain_text"

    # Detect if page 1 is a Cover / Title Page
    page1_texts = [t for p, t, _ in raw_blocks if p == 1]
    page1_joined = " ".join(page1_texts)
    page1_is_cover = (
        page_count >= 2
        and len(page1_joined.split()) < 180
        and bool(_COVER_KEYWORDS_RE.search(page1_joined))
    )

    in_references = False
    references_start_idx: Optional[int] = None
    sentences: List[SentenceUnit] = []
    paragraphs: List[Dict[str, Any]] = []
    full_text_parts: List[str] = []
    cursor = 0
    sent_id = 0

    for para_idx, (page_num, block_text, is_table) in enumerate(raw_blocks):
        wc = _count_words(block_text)

        # Classify section
        if _REF_HEADING_RE.match(block_text):
            in_references = True
            section = "heading"
        elif in_references:
            section = "reference"
        elif page1_is_cover and page_num == 1:
            section = "cover"
        elif is_table:
            section = "table"
        elif wc <= 28 and (_NUMBERED_HEADING_RE.match(block_text) or _ALL_CAPS_HEADING_RE.match(block_text)):
            section = "heading"
        elif _BULLET_RE.match(block_text) and wc < 32:
            section = "list_item"
        elif _CITATION_REF_LINE_RE.match(block_text) and page_num >= max(2, page_count - 2):
            in_references = True
            section = "reference"
        else:
            section = "prose"

        para_start = cursor
        if full_text_parts:
            full_text_parts.append("\n\n")
            cursor += 2

        para_sent_ids: List[int] = []

        if section in ("heading", "cover", "reference"):
            unit_texts = [block_text]
        else:
            unit_texts = _split_sentences(block_text) or [block_text]

        for u_idx, u_text in enumerate(unit_texts):
            if u_idx > 0:
                full_text_parts.append(" ")
                cursor += 1
            s_start = cursor
            full_text_parts.append(u_text)
            cursor += len(u_text)
            s_end = cursor

            u_wc = _count_words(u_text)
            is_q = _is_quoted_sentence(u_text)
            is_formula = bool(_FORMULA_RE.search(u_text)) and u_wc < 25

            # Turnitin-like qualification rules:
            # AI detection applies to qualifying prose (including prose inside Word table templates >= 18 words)
            qualifies_ai = (
                (section == "prose" and u_wc >= 8 and not is_formula)
                or (section == "table" and u_wc >= 12 and not is_formula and len(re.findall(r"[A-Za-z]{3,}", u_text)) >= 8)
            )
            # Plagiarism applies to prose, list items, substantial table text, and multi-word headings
            qualifies_plag = (
                (section in ("prose", "list_item", "table") and u_wc >= 6 and not is_formula)
                or (section == "heading" and u_wc >= 5 and not is_formula)
            )

            if section == "reference" and references_start_idx is None:
                references_start_idx = sent_id

            sentences.append(
                SentenceUnit(
                    id=sent_id,
                    text=u_text,
                    page=page_num,
                    section=section,
                    paragraph_id=para_idx,
                    word_count=u_wc,
                    char_start=s_start,
                    char_end=s_end,
                    is_quote=is_q,
                    qualifies_for_ai=qualifies_ai,
                    qualifies_for_plagiarism=qualifies_plag,
                )
            )
            para_sent_ids.append(sent_id)
            sent_id += 1

        paragraphs.append(
            {
                "id": para_idx,
                "page": page_num,
                "section": section,
                "text": block_text,
                "word_count": wc,
                "sentence_ids": para_sent_ids,
                "char_start": para_start,
                "char_end": cursor,
            }
        )

    full_text = "".join(full_text_parts)
    total_words = sum(s.word_count for s in sentences)
    char_count_nospace = len(re.sub(r"[\s|]+", "", full_text))
    qual_ai_words = sum(s.word_count for s in sentences if s.qualifies_for_ai)
    qual_plag_words = sum(s.word_count for s in sentences if s.qualifies_for_plagiarism)

    return ParsedDocument(
        filename=filename,
        file_size=file_size,
        page_count=page_count,
        full_text=full_text,
        word_count=total_words,
        char_count=char_count_nospace,
        qualifying_ai_words=qual_ai_words,
        qualifying_plagiarism_words=qual_plag_words,
        sentences=sentences,
        paragraphs=paragraphs,
        references_start_index=references_start_idx,
        metadata={
            "page1_is_cover": page1_is_cover,
            "has_references": references_start_idx is not None,
            "total_sentences": len(sentences),
            "qualifying_ai_sentences": sum(1 for s in sentences if s.qualifies_for_ai),
            "pdf_engine_used": engine_used,
        },
    )
