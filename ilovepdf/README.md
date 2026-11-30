# LocalPDF OCR Studio — Free, Unlimited PDF to Editable Word (.docx)

A 100% free, offline, self-hosted alternative to iLovePDF's paid **PDF to Word OCR** feature.

Unlike basic converters that paste scanned PDF pages into Word as uneditable images, **LocalPDF OCR Studio** automatically detects scanned pages, enhances & deskews them, runs local OCR, reconstructs headings/paragraphs/lists/tables, and produces a **100% editable Microsoft Word (`.docx`)** file — with a built-in side-by-side editor.

## Quick Start

### Option 1: Web App (One-Click)
Double-click **`start_localpdf.bat`** — it launches the local server and opens **http://127.0.0.1:8001** in your browser.

Or run from a terminal:
```bash
python -m uvicorn app.server:app --host 127.0.0.1 --port 8001
```

### Option 2: Command Line
```bash
python convert_cli.py "path/to/your_scanned.pdf"
```
This creates `your_scanned_editable.docx` right next to your PDF.

## Key Features
- **$0 Forever, 100% Local & Private:** Uses Windows 10/11's built-in **Windows Native OCR (`Windows.Media.Ocr`)** out of the box with zero extra downloads or API keys.
- **Smart Per-Page Hybrid Detection:** Automatically extracts native digital text & tables on digital pages while running OCR only on scanned/image pages (or choose **Force OCR** for all pages).
- **Scan Preprocessing:** OpenCV contrast enhancement (CLAHE + sharpening) and automatic deskewing for crooked scans.
- **Layout Reconstruction:** Detects headings (`Heading 1` / `Heading 2`), merges wrapped lines & de-hyphenates split words, detects bullet/numbered lists, handles 2-column pages, and preserves tables on digital pages.
- **Side-by-Side Inline Editor:** Compare each original PDF page against the extracted text, fix any OCR typos directly in the browser, save, and download `.docx`, `.txt`, or `.md`.
- **Optional Engines:** Auto-detects `rapidocr-onnxruntime` if installed (`pip install rapidocr-onnxruntime`) and supports optional Google Gemini Vision if you supply an API key.
