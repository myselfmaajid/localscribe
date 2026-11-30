"""Command-line interface for LocalPDF OCR Studio.

Usage:
    python convert_cli.py path/to/scanned.pdf
    python convert_cli.py path/to/scanned.pdf -o output.docx --mode force_ocr --dpi 300
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from app.docx_builder import build_markdown, build_txt, save_docx
from app.ocr_engine import check_capabilities, process_document


def main() -> None:
    caps = check_capabilities()
    default_engine = caps.get("recommended_engine", "windows_ocr")
    parser = argparse.ArgumentParser(
        description="Convert scanned or digital PDFs into exact-layout editable Word (.docx) files."
    )
    parser.add_argument("input_file", type=Path, help="Input PDF or image file")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output .docx path")
    parser.add_argument(
        "--mode",
        choices=["auto", "force_ocr", "digital_only"],
        default="auto",
        help="auto = OCR only scanned pages; force_ocr = OCR every page; digital_only = no OCR",
    )
    parser.add_argument(
        "--engine",
        choices=["windows_ocr", "rapidocr", "gemini"],
        default=default_engine,
        help=f"OCR engine to use (default: {default_engine})",
    )
    parser.add_argument("--lang", default="en-US", help="OCR language tag (default: en-US)")
    parser.add_argument("--dpi", type=int, default=250, help="Render DPI for OCR (default: 250)")
    parser.add_argument("--txt", action="store_true", help="Also write a .txt file")
    parser.add_argument("--md", action="store_true", help="Also write a .md file")
    args = parser.parse_args()

    inp = args.input_file.resolve()
    if not inp.exists():
        raise SystemExit(f"Error: file not found: {inp}")

    out_docx = args.output or inp.with_name(inp.stem + "_editable.docx")

    with tempfile.TemporaryDirectory(prefix="localpdf_cli_") as tmp:
        pages = process_document(
            input_path=inp,
            work_dir=Path(tmp),
            mode=args.mode,
            ocr_engine=args.engine,
            language=args.lang,
            dpi=args.dpi,
            progress_cb=lambda pct, msg: print(f"[{pct:3d}%] {msg}"),
        )

    page_dicts = [p.to_dict() for p in pages]
    save_docx(page_dicts, out_docx, title=inp.stem)
    print(f"\nSaved editable Word document: {out_docx}")

    if args.txt:
        out_txt = out_docx.with_suffix(".txt")
        out_txt.write_text(build_txt(page_dicts, include_page_headers=len(pages) > 1), encoding="utf-8")
        print(f"Saved plain text:             {out_txt}")

    if args.md:
        out_md = out_docx.with_suffix(".md")
        out_md.write_text(build_markdown(page_dicts), encoding="utf-8")
        print(f"Saved Markdown:               {out_md}")


if __name__ == "__main__":
    main()
