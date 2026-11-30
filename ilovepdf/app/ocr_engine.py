"""Multi-engine local OCR and smart PDF page analyzer.

Supports:
1. Windows Native OCR (Windows.Media.Ocr) — built into Windows 10/11, zero extra installs,
   100% free & offline, returns word/line bounding boxes.
2. RapidOCR (ONNX PaddleOCR) — optional local engine if `rapidocr_onnxruntime` is installed.
3. Google Gemini Vision — optional cloud engine if user provides a GEMINI_API_KEY.
4. PyMuPDF + pdfplumber — direct digital text, formatting, and table extraction for non-scanned pages.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pymupdf
from dotenv import load_dotenv
from PIL import Image


# ---------------------------------------------------------------------------
# Auto-load .env from current workspace and parent turboscribe folder
# ---------------------------------------------------------------------------

def load_project_env() -> None:
    """Load .env files from this project folder and parent folder if present."""
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / ".env",
        here.parent.parent / ".env",
    ]
    for env_path in candidates:
        try:
            if env_path.is_file():
                load_dotenv(dotenv_path=env_path, override=False)
            elif env_path.is_dir():
                for child in env_path.iterdir():
                    if child.is_file():
                        load_dotenv(dotenv_path=child, override=False)
        except Exception:
            pass


def get_gemini_api_key(explicit_key: Optional[str] = None) -> str:
    """Resolve Gemini API key from explicit parameter or loaded .env / environment."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    load_project_env()
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GEMINI_API_KEY"):
        val = (os.environ.get(var) or "").strip()
        if val:
            return val
    return ""


load_project_env()


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class TextBlock:
    """A single structured visual block preserving exact PDF layout & styling."""
    kind: str  # "heading1", "heading2", "paragraph", "list_item", "table", "layout_grid", "spacer"
    text: str = ""
    bold: bool = False
    italic: bool = False
    underline: bool = False
    font_name: str = ""
    font_size: float = 11.0
    color: str = "#000000"
    align: str = ""  # "left", "right", "center", "justify", or "" (auto)
    direction: str = ""  # "rtl", "ltr", or "" (auto)
    space_before: float = 0.0
    space_after: float = 4.0
    line_spacing: float = 1.15
    left_indent_in: float = 0.0
    right_indent_in: float = 0.0
    first_line_indent_in: float = 0.0
    height_pt: float = 0.0  # for kind == "spacer"
    bbox: list[float] = field(default_factory=list)  # [x0, y0, x1, y1] normalized 0..1
    runs: list[dict[str, Any]] = field(default_factory=list)  # rich inline styled runs
    rows: list[list[Any]] = field(default_factory=list)  # for "table" or "layout_grid"
    col_widths_pct: list[float] = field(default_factory=list)  # for "table" or "layout_grid"
    bordered: bool = True  # True for "table", False for "layout_grid"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageResult:
    page_number: int  # 1-based
    source_type: str  # "digital", "scanned", "hybrid", "image"
    method_used: str  # "digital", "windows_ocr", "rapidocr", "gemini"
    width: float
    height: float
    blocks: list[TextBlock] = field(default_factory=list)
    raw_text: str = ""
    char_count: int = 0
    preview_image: str = ""  # relative filename in job directory
    page_layout: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "source_type": self.source_type,
            "method_used": self.method_used,
            "width": self.width,
            "height": self.height,
            "blocks": [b.to_dict() for b in self.blocks],
            "raw_text": self.raw_text,
            "char_count": self.char_count,
            "preview_image": self.preview_image,
            "page_layout": self.page_layout,
        }


# ---------------------------------------------------------------------------
# Capability detection
# ---------------------------------------------------------------------------

_WINDOWS_OCR_LANGUAGES_CACHE: Optional[list[dict[str, str]]] = None


def get_windows_ocr_languages() -> list[dict[str, str]]:
    """Query installed Windows.Media.Ocr languages (cached)."""
    global _WINDOWS_OCR_LANGUAGES_CACHE
    if _WINDOWS_OCR_LANGUAGES_CACHE is not None:
        return _WINDOWS_OCR_LANGUAGES_CACHE

    if os.name != "nt":
        _WINDOWS_OCR_LANGUAGES_CACHE = []
        return []

    ps = (
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
        "[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null; "
        "$langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | "
        "ForEach-Object { @{ tag = $_.LanguageTag; name = $_.DisplayName } }; "
        "$langs | ConvertTo-Json -Compress"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode == 0 and res.stdout.strip():
            parsed = json.loads(res.stdout.strip())
            if isinstance(parsed, dict):
                parsed = [parsed]
            _WINDOWS_OCR_LANGUAGES_CACHE = parsed
            return parsed
    except Exception:
        pass
    _WINDOWS_OCR_LANGUAGES_CACHE = []
    return []


def check_capabilities() -> dict[str, Any]:
    """Return available OCR engines and libraries."""
    win_langs = get_windows_ocr_languages()
    has_rapidocr = importlib.util.find_spec("rapidocr_onnxruntime") is not None
    has_gemini = importlib.util.find_spec("google.genai") is not None
    has_gemini_key = bool(get_gemini_api_key())
    has_pdfplumber = importlib.util.find_spec("pdfplumber") is not None
    return {
        "windows_ocr": {
            "available": len(win_langs) > 0,
            "languages": win_langs,
            "label": "Windows Native OCR (Free, Offline, Built-in)",
        },
        "rapidocr": {
            "available": has_rapidocr,
            "label": "RapidOCR / PaddleOCR ONNX (Free, Offline)",
        },
        "gemini": {
            "available": has_gemini,
            "has_env_key": has_gemini_key,
            "label": "Google Gemini Vision (Exact Layout Replica — All Languages & Urdu)",
        },
        "pdfplumber": has_pdfplumber,
        "recommended_engine": (
            "gemini"
            if (has_gemini and has_gemini_key)
            else ("rapidocr" if has_rapidocr else ("windows_ocr" if win_langs else "gemini"))
        ),
    }


# ---------------------------------------------------------------------------
# Image preprocessing for scanned pages
# ---------------------------------------------------------------------------

def preprocess_scan_image(img_path: Path, enhance: bool = True, deskew: bool = True) -> Path:
    """Enhance a scanned page image for higher OCR accuracy (contrast + optional deskew)."""
    if not enhance and not deskew:
        return img_path

    img = cv2.imread(str(img_path))
    if img is None:
        return img_path

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Deskew small rotations (-8 to +8 degrees)
    if deskew:
        try:
            inv = cv2.bitwise_not(gray)
            thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
            coords = np.column_stack(np.where(thresh > 0))
            if len(coords) > 200:
                rect = cv2.minAreaRect(coords)
                angle = rect[-1]
                if angle < -45:
                    angle = -(90 + angle)
                else:
                    angle = -angle
                # Only deskew plausible scan tilt
                if 0.4 < abs(angle) < 8.0:
                    (h, w) = img.shape[:2]
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    img = cv2.warpAffine(
                        img, M, (w, h),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        except Exception:
            pass

    if enhance:
        # Mild CLAHE contrast boost + light unsharp mask keeps text crisp without binarization artifacts
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
        sharpened = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)
        bgr = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
        out_path = img_path.with_name(img_path.stem + "_proc.png")
        cv2.imwrite(str(out_path), bgr)
        return out_path

    out_path = img_path.with_name(img_path.stem + "_proc.png")
    cv2.imwrite(str(out_path), img)
    return out_path


# ---------------------------------------------------------------------------
# Windows Native OCR (batch PowerShell runner — starts PowerShell ONCE per job!)
# ---------------------------------------------------------------------------

_WINDOWS_OCR_PS_SCRIPT = r"""
param(
    [Parameter(Mandatory=$true)][string]$InputJsonPath,
    [Parameter(Mandatory=$true)][string]$OutputJsonPath,
    [string]$LanguageTag = "en-US"
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRT($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

[Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapPixelFormat, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null

$engine = $null
if ($LanguageTag -and $LanguageTag -ne "auto") {
    try {
        $lang = [Windows.Globalization.Language]::new($LanguageTag)
        if ([Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($lang)) {
            $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
        }
    } catch {}
}
if ($null -eq $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) {
    $langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    if ($langs.Count -gt 0) {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langs[0])
    }
}
if ($null -eq $engine) {
    throw "No Windows OCR recognizer language is installed."
}

$inputPaths = Get-Content -Raw -Encoding UTF8 $InputJsonPath | ConvertFrom-Json
if ($inputPaths -is [string]) { $inputPaths = @($inputPaths) }

$results = @()
foreach ($imgPath in $inputPaths) {
    $entry = @{
        path = $imgPath
        width = 0
        height = 0
        lines = @()
        text = ""
        error = $null
    }
    try {
        $fs = [System.IO.File]::OpenRead($imgPath)
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        if ($bitmap.BitmapPixelFormat -ne [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8) {
            $converted = [Windows.Graphics.Imaging.SoftwareBitmap]::Convert($bitmap, [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8)
            $bitmap.Dispose()
            $bitmap = $converted
        }
        $entry.width = [int]$bitmap.PixelWidth
        $entry.height = [int]$bitmap.PixelHeight

        $ocrResult = Await-WinRT ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $entry.text = $ocrResult.Text

        $linesOut = @()
        foreach ($line in $ocrResult.Lines) {
            $minX = [double]::MaxValue
            $minY = [double]::MaxValue
            $maxX = 0.0
            $maxY = 0.0
            $wordsOut = @()
            foreach ($word in $line.Words) {
                $r = $word.BoundingRect
                if ($r.X -lt $minX) { $minX = $r.X }
                if ($r.Y -lt $minY) { $minY = $r.Y }
                if (($r.X + $r.Width) -gt $maxX) { $maxX = $r.X + $r.Width }
                if (($r.Y + $r.Height) -gt $maxY) { $maxY = $r.Y + $r.Height }
                $wordsOut += @{
                    text = $word.Text
                    x = [math]::Round($r.X, 1)
                    y = [math]::Round($r.Y, 1)
                    w = [math]::Round($r.Width, 1)
                    h = [math]::Round($r.Height, 1)
                }
            }
            if ($minX -eq [double]::MaxValue) { $minX = 0; $minY = 0 }
            $linesOut += @{
                text = $line.Text
                x0 = [math]::Round($minX, 1)
                y0 = [math]::Round($minY, 1)
                x1 = [math]::Round($maxX, 1)
                y1 = [math]::Round($maxY, 1)
                words = $wordsOut
            }
        }
        $entry.lines = $linesOut
        $bitmap.Dispose()
        $stream.Dispose()
        $fs.Dispose()
    } catch {
        $msg = $_.Exception.Message
        if ($_.Exception.InnerException) {
            $msg = $msg + " -> " + $_.Exception.InnerException.Message
        }
        $entry.error = $msg
    }
    $results += $entry
}

$jsonOut = $results | ConvertTo-Json -Depth 6 -Compress
[System.IO.File]::WriteAllText($OutputJsonPath, $jsonOut, [System.Text.UTF8Encoding]::new($false))
"""


def run_windows_ocr_batch(
    image_paths: list[Path],
    language: str = "en-US",
) -> list[dict[str, Any]]:
    """Run Windows Native OCR on a batch of images in a single PowerShell invocation."""
    if not image_paths:
        return []

    with tempfile.TemporaryDirectory(prefix="localpdf_winocr_") as tmp:
        tmp_dir = Path(tmp)
        ps_file = tmp_dir / "ocr_batch.ps1"
        in_json = tmp_dir / "inputs.json"
        out_json = tmp_dir / "outputs.json"

        ps_file.write_text(_WINDOWS_OCR_PS_SCRIPT, encoding="utf-8")
        in_json.write_text(
            json.dumps([str(p.resolve()) for p in image_paths]),
            encoding="utf-8",
        )

        res = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(ps_file),
                "-InputJsonPath",
                str(in_json),
                "-OutputJsonPath",
                str(out_json),
                "-LanguageTag",
                language or "en-US",
            ],
            capture_output=True,
            text=True,
            timeout=max(60, len(image_paths) * 20),
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Windows OCR failed (exit {res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )
        data = json.loads(out_json.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = [data]
        return data


# ---------------------------------------------------------------------------
# RapidOCR engine (optional, local ONNX)
# ---------------------------------------------------------------------------

_RAPIDOCR_INSTANCE = None


def run_rapidocr_single(image_path: Path) -> dict[str, Any]:
    """Run RapidOCR on a single image and return normalized line boxes."""
    global _RAPIDOCR_INSTANCE
    from rapidocr_onnxruntime import RapidOCR

    if _RAPIDOCR_INSTANCE is None:
        _RAPIDOCR_INSTANCE = RapidOCR()

    with Image.open(image_path) as im:
        width, height = im.size

    result, _ = _RAPIDOCR_INSTANCE(str(image_path))
    lines = []
    if result:
        for item in result:
            box, text, _score = item
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            lines.append(
                {
                    "text": text.strip(),
                    "x0": float(min(xs)),
                    "y0": float(min(ys)),
                    "x1": float(max(xs)),
                    "y1": float(max(ys)),
                }
            )
    return {
        "path": str(image_path),
        "width": width,
        "height": height,
        "lines": lines,
        "text": "\n".join(l["text"] for l in lines),
        "error": None,
    }


# ---------------------------------------------------------------------------
# Google Gemini Vision Exact-Layout OCR (All Languages, Urdu Nastaliq, Exact Styling)
# ---------------------------------------------------------------------------

def run_gemini_ocr_single(
    image_path: Path,
    api_key: Optional[str] = None,
) -> tuple[list[TextBlock], dict[str, Any]]:
    """Use Gemini 2.5 Flash Vision to reconstruct an exact visual replica layout of a page."""
    from google import genai
    from google.genai import types

    key = get_gemini_api_key(api_key)
    if not key:
        raise ValueError(
            "Gemini API key not found. Add GEMINI_API_KEY to .env or paste it in the UI."
        )

    client = genai.Client(api_key=key)
    img_bytes = image_path.read_bytes()

    prompt = (
        "You are a precision document-to-Word (.docx) visual replica engine. "
        "Your goal is to reproduce this scanned/PDF page in Microsoft Word so it looks "
        "IDENTICAL to the original image — same structure, alignment, font style, font size, "
        "bold, italic, underline, colors, indentation, spacing, columns, and exact text "
        "(supporting English, Urdu Nastaliq, Arabic, Persian, Hindi, and handwritten text).\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "page_direction": "rtl" or "ltr",\n'
        '  "default_font": "Jameel Noori Nastaleeq" (for Urdu) or "Arial"/"Calibri"/"Times New Roman",\n'
        '  "margins_in": {"top": 0.55, "bottom": 0.55, "left": 0.65, "right": 0.65},\n'
        '  "blocks": [\n'
        "    {\n"
        '      "kind": "paragraph" | "layout_grid" | "table" | "spacer",\n'
        '      "text": "full text of paragraph (when kind=paragraph)",\n'
        '      "align": "right" | "left" | "center" | "justify",\n'
        '      "direction": "rtl" | "ltr",\n'
        '      "font_name": "",\n'
        '      "font_size": 14.0,\n'
        '      "color": "#000000",\n'
        '      "bold": false,\n'
        '      "italic": false,\n'
        '      "underline": false,\n'
        '      "space_before": 0.0,\n'
        '      "space_after": 4.0,\n'
        '      "line_spacing": 1.25,\n'
        '      "left_indent_in": 0.0,\n'
        '      "right_indent_in": 0.0,\n'
        '      "first_line_indent_in": 0.0,\n'
        '      "height_pt": 18.0,\n'
        '      "runs": [{"text": "...", "bold": false, "italic": false, "underline": false, "color": "#000000", "font_size": 14.0}],\n'
        '      "col_widths_pct": [20, 60, 20],\n'
        '      "bordered": false,\n'
        '      "rows": [\n'
        '        [{"text": "cell text", "align": "right", "bold": false, "underline": false, "color": "#000000", "font_size": 14.0}]\n'
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}\n\n"
        "CRITICAL FIDELITY RULES:\n"
        "1. NEVER alter, translate, summarize, or drop any text. Preserve exact spelling, Urdu/Arabic Unicode, handwritten numbers/dates, and punctuation.\n"
        "2. Use kind='layout_grid' (bordered=false) whenever text is arranged side-by-side horizontally on the page: "
        "e.g. official letter headers ('از دفتر :' | value | 'مورخہ'), two-column sections, or a left-side signature next to right-side text. "
        "For RTL documents, column 0 in rows[] is the RIGHTMOST column and the last column is the LEFTMOST column.\n"
        "3. Use kind='table' (bordered=true) ONLY when the original page visibly has drawn table borders.\n"
        "4. Use kind='spacer' with height_pt to preserve large blank vertical gaps (such as signature areas).\n"
        "5. Match exact visual styling: if a subject line is bold and underlined, set bold=true and underline=true; "
        "if text is black, set color='#000000' (never invent blue headings); match exact font_size (for Urdu Nastaliq body text, typically 14–16pt; titles 16–18pt; English body 11–12pt).\n"
        "6. Match exact horizontal positioning using align ('right'/'left'/'center'/'justify') and indents (left_indent_in, right_indent_in, first_line_indent_in).\n"
        "7. Keep the entire page fitting cleanly on 1 Word page if the original is 1 page (don't use excessive spacing that overflows to page 2).\n"
        "8. Output ONLY raw JSON with no markdown fences or commentary."
    )

    import time

    model_candidates = [
        os.environ.get("GEMINI_MODEL", "").strip(),
        "gemini-3.8-flash",
        "gemini-2.5-pro",
        "gemini-3.8-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
    ]
    # Deduplicate while preserving order
    seen = set()
    model_candidates = [m for m in model_candidates if m and not (m in seen or seen.add(m))]

    response = None
    last_err: Optional[Exception] = None
    for model_name in model_candidates:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                break
            except Exception as exc:
                last_err = exc
                err_s = str(exc)
                if "404" in err_s or "NOT_FOUND" in err_s:
                    break  # try next model immediately
                if any(tok in err_s for tok in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "overloaded")):
                    if attempt == 0:
                        time.sleep(2.5)
                        continue
                    break  # try next model
                raise
        if response is not None:
            break

    if response is None:
        raise RuntimeError(f"All Gemini models failed: {last_err}")
    raw_resp = (response.text or "").strip()
    if raw_resp.startswith("```"):
        raw_resp = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_resp, flags=re.DOTALL).strip()

    payload = json.loads(raw_resp)
    page_layout = {
        "page_direction": payload.get("page_direction", "ltr"),
        "default_font": payload.get("default_font", ""),
        "margins_in": payload.get("margins_in") or {"top": 0.6, "bottom": 0.6, "left": 0.7, "right": 0.7},
        "exact_replica": True,
    }

    valid_kinds = {"heading1", "heading2", "paragraph", "list_item", "table", "layout_grid", "spacer"}
    blocks: list[TextBlock] = []
    for item in payload.get("blocks", []):
        kind = str(item.get("kind", "paragraph"))
        if kind not in valid_kinds:
            kind = "paragraph"

        text_val = str(item.get("text", "") or "")
        runs_val = item.get("runs") or []
        if not text_val and runs_val:
            text_val = "".join(str(r.get("text", "")) for r in runs_val)

        blocks.append(
            TextBlock(
                kind=kind,
                text=text_val.strip(),
                bold=bool(item.get("bold", False)),
                italic=bool(item.get("italic", False)),
                underline=bool(item.get("underline", False)),
                font_name=str(item.get("font_name") or page_layout["default_font"] or ""),
                font_size=float(item.get("font_size") or 12.0),
                color=str(item.get("color") or "#000000"),
                align=str(item.get("align") or ""),
                direction=str(item.get("direction") or page_layout["page_direction"] or ""),
                space_before=float(item.get("space_before") or 0.0),
                space_after=float(item.get("space_after") if item.get("space_after") is not None else 4.0),
                line_spacing=float(item.get("line_spacing") or 1.2),
                left_indent_in=float(item.get("left_indent_in") or 0.0),
                right_indent_in=float(item.get("right_indent_in") or 0.0),
                first_line_indent_in=float(item.get("first_line_indent_in") or 0.0),
                height_pt=float(item.get("height_pt") or 14.0),
                runs=runs_val,
                rows=item.get("rows") or [],
                col_widths_pct=[float(x) for x in (item.get("col_widths_pct") or [])],
                bordered=bool(item.get("bordered", kind == "table")),
            )
        )
    return blocks, page_layout


# ---------------------------------------------------------------------------
# Layout reconstruction: OCR line boxes -> structured paragraphs / headings / lists
# ---------------------------------------------------------------------------

_LIST_PATTERN = re.compile(
    r"^(?:[\u2022\u2023\u25E6\u2043\u2219\-\*\u2013\u2014]|\(?\d{1,3}[\.\)]|\(?[a-zA-Z][\.\)])\s+"
)


def _merge_line_text(prev: str, nxt: str) -> str:
    """Merge wrapped OCR lines cleanly, de-hyphenating split words."""
    prev = prev.rstrip()
    nxt = nxt.lstrip()
    if prev.endswith("-") and len(prev) >= 2 and prev[-2].isalpha() and nxt and nxt[0].islower():
        return prev[:-1] + nxt
    return f"{prev} {nxt}"


def _sort_lines_reading_order(lines: list[dict[str, Any]], page_w: float) -> list[dict[str, Any]]:
    """Sort OCR lines in natural reading order, handling simple 2-column layouts."""
    if len(lines) < 6 or page_w <= 0:
        return sorted(lines, key=lambda l: (l["y0"], l["x0"]))

    # Detect if page is predominantly 2-column: check how many lines cross the middle band
    mid_lo = page_w * 0.45
    mid_hi = page_w * 0.55
    left_only = [l for l in lines if l["x1"] <= mid_hi]
    right_only = [l for l in lines if l["x0"] >= mid_lo]
    spanning = [l for l in lines if l["x0"] < mid_lo and l["x1"] > mid_hi]

    if len(left_only) >= 4 and len(right_only) >= 4 and len(spanning) <= max(2, len(lines) * 0.15):
        # Keep top spanning headers first, then left column, then right column, then bottom footers
        col_top = min(min(l["y0"] for l in left_only), min(l["y0"] for l in right_only))
        top_span = sorted([l for l in spanning if l["y1"] <= col_top + 10], key=lambda l: (l["y0"], l["x0"]))
        bot_span = sorted([l for l in spanning if l["y1"] > col_top + 10], key=lambda l: (l["y0"], l["x0"]))
        left_sorted = sorted(left_only, key=lambda l: (l["y0"], l["x0"]))
        right_sorted = sorted(right_only, key=lambda l: (l["y0"], l["x0"]))
        return top_span + left_sorted + right_sorted + bot_span

    return sorted(lines, key=lambda l: (l["y0"], l["x0"]))


def reconstruct_blocks_from_ocr_lines(
    lines: list[dict[str, Any]],
    page_w: float,
    page_h: float,
) -> list[TextBlock]:
    """Group raw OCR lines with bounding boxes into headings, paragraphs, and list items."""
    clean_lines = [l for l in lines if str(l.get("text", "")).strip()]
    if not clean_lines:
        return []

    ordered = _sort_lines_reading_order(clean_lines, page_w)
    heights = [max(1.0, float(l["y1"]) - float(l["y0"])) for l in ordered]
    median_h = float(np.median(heights)) if heights else 20.0

    # Group lines sitting on nearly the same baseline (e.g., separate columns or split boxes)
    merged_rows: list[dict[str, Any]] = []
    for ln in ordered:
        txt = ln["text"].strip()
        x0, y0, x1, y1 = float(ln["x0"]), float(ln["y0"]), float(ln["x1"]), float(ln["y1"])
        h = max(1.0, y1 - y0)
        if merged_rows:
            prev = merged_rows[-1]
            same_y = abs(y0 - prev["y0"]) < median_h * 0.45
            to_right = x0 >= prev["x1"] - median_h * 0.3
            if same_y and to_right:
                gap = x0 - prev["x1"]
                sep = "    " if gap > median_h * 2.5 else " "
                prev["text"] = prev["text"] + sep + txt
                prev["x1"] = max(prev["x1"], x1)
                prev["y0"] = min(prev["y0"], y0)
                prev["y1"] = max(prev["y1"], y1)
                prev["h"] = max(prev["h"], h)
                continue
        merged_rows.append({"text": txt, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "h": h})

    # Convert rows into structured TextBlocks
    blocks: list[TextBlock] = []
    current_para: Optional[dict[str, Any]] = None

    def flush_para():
        nonlocal current_para
        if current_para is None:
            return
        blocks.append(
            TextBlock(
                kind=current_para["kind"],
                text=current_para["text"].strip(),
                bold=current_para["bold"],
                font_size=current_para["font_size"],
                bbox=[
                    round(current_para["x0"] / max(1.0, page_w), 4),
                    round(current_para["y0"] / max(1.0, page_h), 4),
                    round(current_para["x1"] / max(1.0, page_w), 4),
                    round(current_para["y1"] / max(1.0, page_h), 4),
                ],
            )
        )
        current_para = None

    for row in merged_rows:
        txt = row["text"]
        h = row["h"]
        is_list = bool(_LIST_PATTERN.match(txt))
        is_big_h1 = h >= median_h * 1.45 and len(txt) <= 120
        is_big_h2 = (
            (h >= median_h * 1.22 and len(txt) <= 140)
            or (txt.isupper() and 3 <= len(txt) <= 80 and not txt.endswith("."))
        )

        if is_big_h1:
            flush_para()
            blocks.append(
                TextBlock(
                    kind="heading1",
                    text=txt,
                    bold=True,
                    font_size=16.0,
                    bbox=[
                        round(row["x0"] / max(1.0, page_w), 4),
                        round(row["y0"] / max(1.0, page_h), 4),
                        round(row["x1"] / max(1.0, page_w), 4),
                        round(row["y1"] / max(1.0, page_h), 4),
                    ],
                )
            )
            continue

        if is_big_h2 and not is_list:
            flush_para()
            blocks.append(
                TextBlock(
                    kind="heading2",
                    text=txt,
                    bold=True,
                    font_size=13.0,
                    bbox=[
                        round(row["x0"] / max(1.0, page_w), 4),
                        round(row["y0"] / max(1.0, page_h), 4),
                        round(row["x1"] / max(1.0, page_w), 4),
                        round(row["y1"] / max(1.0, page_h), 4),
                    ],
                )
            )
            continue

        if is_list:
            flush_para()
            current_para = {
                "kind": "list_item",
                "text": txt,
                "bold": False,
                "font_size": 11.0,
                "x0": row["x0"],
                "y0": row["y0"],
                "x1": row["x1"],
                "y1": row["y1"],
                "last_y1": row["y1"],
                "last_x0": row["x0"],
            }
            continue

        if current_para is not None:
            v_gap = row["y0"] - current_para["last_y1"]
            # New paragraph if large vertical gap, column jump, or significant indent change
            new_col = row["y0"] < current_para["y0"] - median_h
            large_gap = v_gap > median_h * 0.85
            indented_new = (row["x0"] - current_para["last_x0"]) > median_h * 1.5 and current_para["text"].endswith((".", "!", "?", ":"))
            if new_col or large_gap or indented_new:
                flush_para()
            else:
                current_para["text"] = _merge_line_text(current_para["text"], txt)
                current_para["x0"] = min(current_para["x0"], row["x0"])
                current_para["x1"] = max(current_para["x1"], row["x1"])
                current_para["y1"] = max(current_para["y1"], row["y1"])
                current_para["last_y1"] = row["y1"]
                continue

        current_para = {
            "kind": "paragraph",
            "text": txt,
            "bold": False,
            "font_size": 11.0,
            "x0": row["x0"],
            "y0": row["y0"],
            "x1": row["x1"],
            "y1": row["y1"],
            "last_y1": row["y1"],
            "last_x0": row["x0"],
        }

    flush_para()
    return blocks


# ---------------------------------------------------------------------------
# Digital PDF extraction (PyMuPDF + optional pdfplumber tables)
# ---------------------------------------------------------------------------

def extract_digital_blocks(page: pymupdf.Page) -> list[TextBlock]:
    """Extract structured headings, paragraphs, lists, and tables from a digital PDF page."""
    page_w = max(1.0, float(page.rect.width))
    page_h = max(1.0, float(page.rect.height))

    # Detect tables using PyMuPDF's built-in table finder
    table_rects: list[pymupdf.Rect] = []
    table_blocks: list[tuple[float, TextBlock]] = []
    try:
        tables = page.find_tables()
        for tbl in tables.tables:
            raw_rows = tbl.extract()
            if not raw_rows or len(raw_rows) < 1:
                continue
            clean_rows = [
                [str(cell or "").replace("\n", " ").strip() for cell in r]
                for r in raw_rows
            ]
            # Skip trivial 1x1 tables
            if len(clean_rows) == 1 and len(clean_rows[0]) <= 1:
                continue
            rect = pymupdf.Rect(tbl.bbox)
            table_rects.append(rect)
            table_blocks.append(
                (
                    rect.y0,
                    TextBlock(
                        kind="table",
                        text="",
                        rows=clean_rows,
                        bbox=[
                            round(rect.x0 / page_w, 4),
                            round(rect.y0 / page_h, 4),
                            round(rect.x1 / page_w, 4),
                            round(rect.y1 / page_h, 4),
                        ],
                    ),
                )
            )
    except Exception:
        pass

    text_dict = page.get_text("dict")
    all_sizes: list[float] = []
    for blk in text_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                if sp.get("text", "").strip():
                    all_sizes.append(float(sp.get("size", 11.0)))
    median_size = float(np.median(all_sizes)) if all_sizes else 11.0

    positioned: list[tuple[float, TextBlock]] = list(table_blocks)

    for blk in text_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        brect = pymupdf.Rect(blk["bbox"])
        # Skip text inside an already-extracted table
        if any(brect.intersects(tr) and (brect & tr).get_area() > brect.get_area() * 0.5 for tr in table_rects):
            continue

        line_texts: list[str] = []
        sizes: list[float] = []
        bold_chars = 0
        italic_chars = 0
        total_chars = 0

        for ln in blk.get("lines", []):
            parts = []
            for sp in ln.get("spans", []):
                t = sp.get("text", "")
                if not t:
                    continue
                parts.append(t)
                stripped = t.strip()
                if stripped:
                    sizes.append(float(sp.get("size", median_size)))
                    flags = int(sp.get("flags", 0))
                    font_name = str(sp.get("font", "")).lower()
                    n = len(stripped)
                    total_chars += n
                    if (flags & 16) or "bold" in font_name:
                        bold_chars += n
                    if (flags & 2) or "italic" in font_name or "oblique" in font_name:
                        italic_chars += n
            line_str = "".join(parts).strip()
            if line_str:
                line_texts.append(line_str)

        if not line_texts:
            continue

        merged = line_texts[0]
        for nxt in line_texts[1:]:
            merged = _merge_line_text(merged, nxt)
        merged = merged.strip()
        if not merged:
            continue

        avg_size = float(np.median(sizes)) if sizes else median_size
        is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.6
        is_italic = total_chars > 0 and (italic_chars / total_chars) >= 0.6

        if _LIST_PATTERN.match(merged):
            kind = "list_item"
        elif avg_size >= median_size * 1.38 and len(merged) <= 140:
            kind = "heading1"
        elif (avg_size >= median_size * 1.15 and len(merged) <= 160) or (is_bold and len(merged) <= 90 and not merged.endswith(".")):
            kind = "heading2"
        else:
            kind = "paragraph"

        positioned.append(
            (
                brect.y0,
                TextBlock(
                    kind=kind,
                    text=merged,
                    bold=is_bold,
                    italic=is_italic,
                    font_size=round(avg_size, 1),
                    bbox=[
                        round(brect.x0 / page_w, 4),
                        round(brect.y0 / page_h, 4),
                        round(brect.x1 / page_w, 4),
                        round(brect.y1 / page_h, 4),
                    ],
                ),
            )
        )

    positioned.sort(key=lambda item: item[0])
    return [b for _, b in positioned]


# ---------------------------------------------------------------------------
# Main document processing pipeline
# ---------------------------------------------------------------------------

def classify_pdf_page(page: pymupdf.Page) -> tuple[str, int]:
    """Classify a PDF page as 'digital', 'scanned', or 'hybrid'."""
    text = page.get_text("text").strip()
    char_count = len(re.sub(r"\s+", "", text))
    images = page.get_images(full=True)

    if char_count >= 40:
        # Check if there is also a large image covering most of the page
        page_area = max(1.0, page.rect.width * page.rect.height)
        large_img = False
        for img_info in images:
            try:
                rects = page.get_image_rects(img_info[0])
                for r in rects:
                    if (r.width * r.height) / page_area > 0.35:
                        large_img = True
                        break
            except Exception:
                pass
        return ("hybrid" if large_img else "digital"), char_count

    return "scanned", char_count


def process_document(
    input_path: Path,
    work_dir: Path,
    mode: str = "auto",  # "auto" | "force_ocr" | "digital_only"
    ocr_engine: str = "windows_ocr",  # "windows_ocr" | "rapidocr" | "gemini"
    language: str = "en-US",
    dpi: int = 250,
    enhance_scan: bool = True,
    deskew: bool = True,
    gemini_api_key: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> list[PageResult]:
    """Convert a PDF or image file into structured, editable PageResult objects."""
    work_dir.mkdir(parents=True, exist_ok=True)
    suffix = input_path.suffix.lower()

    def report(pct: int, msg: str):
        if progress_cb:
            progress_cb(pct, msg)

    # Single image upload support (PNG, JPG, WEBP, TIFF, BMP)
    if suffix in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"):
        report(10, "Preparing image for OCR...")
        preview_name = "page_001.png"
        preview_path = work_dir / preview_name
        with Image.open(input_path) as im:
            im = im.convert("RGB")
            w, h = im.size
            im.save(preview_path, "PNG")

        proc_path = preprocess_scan_image(preview_path, enhance=enhance_scan, deskew=deskew)
        # For Gemini Vision, send the clean original RGB image so colors and fine strokes stay 100% intact
        ocr_input_path = preview_path if ocr_engine == "gemini" else proc_path
        report(40, f"Running {ocr_engine} on image...")
        blocks, method_used, page_layout = _run_ocr_on_single_image(
            ocr_input_path, ocr_engine, language, gemini_api_key
        )
        raw_text = _blocks_to_plain_text(blocks)
        report(95, "Finalizing editable document...")
        return [
            PageResult(
                page_number=1,
                source_type="image",
                method_used=method_used,
                width=float(w),
                height=float(h),
                blocks=blocks,
                raw_text=raw_text,
                char_count=len(raw_text),
                preview_image=preview_name,
                page_layout=page_layout,
            )
        ]

    # PDF document
    doc = pymupdf.open(str(input_path))
    total_pages = len(doc)
    if total_pages == 0:
        doc.close()
        raise ValueError("The uploaded PDF has 0 pages.")

    report(5, f"Analyzing {total_pages} page(s)...")

    page_infos: list[dict[str, Any]] = []
    ocr_queue: list[tuple[int, Path]] = []  # (page_index, processed_img_path)

    for idx in range(total_pages):
        page = doc[idx]
        source_type, digital_chars = classify_pdf_page(page)
        needs_ocr = (
            mode == "force_ocr"
            or (mode == "auto" and source_type == "scanned")
        )

        # Render preview image (for UI side-by-side viewer)
        preview_name = f"page_{idx + 1:03d}.png"
        preview_path = work_dir / preview_name
        render_dpi = dpi if needs_ocr else 140
        mat = pymupdf.Matrix(render_dpi / 72.0, render_dpi / 72.0)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        pix.save(str(preview_path))

        info = {
            "idx": idx,
            "page_number": idx + 1,
            "source_type": source_type,
            "digital_chars": digital_chars,
            "needs_ocr": needs_ocr,
            "width": float(page.rect.width),
            "height": float(page.rect.height),
            "preview_name": preview_name,
            "preview_path": preview_path,
            "blocks": [],
            "method_used": "digital",
        }

        if needs_ocr:
            if ocr_engine == "gemini":
                # Keep full original RGB colors & strokes for Gemini Vision exact-layout extraction
                ocr_queue.append((idx, preview_path))
            else:
                proc_path = preprocess_scan_image(preview_path, enhance=enhance_scan, deskew=deskew)
                ocr_queue.append((idx, proc_path))
        else:
            info["blocks"] = extract_digital_blocks(page)
            info["method_used"] = "digital"

        info["page_layout"] = {}
        page_infos.append(info)
        pct = 5 + int(((idx + 1) / total_pages) * 35)
        report(pct, f"Analyzed & rendered page {idx + 1} / {total_pages}")

    doc.close()

    # Run OCR on all pages that need it
    if ocr_queue:
        n_ocr = len(ocr_queue)
        if ocr_engine == "windows_ocr":
            report(45, f"Running Windows Native OCR on {n_ocr} scanned page(s)...")
            # Process in chunks of 10 pages so progress updates smoothly
            chunk_size = 10
            for start in range(0, n_ocr, chunk_size):
                chunk = ocr_queue[start : start + chunk_size]
                batch_paths = [p for _, p in chunk]
                batch_results = run_windows_ocr_batch(batch_paths, language=language)
                for (page_idx, _), ocr_res in zip(chunk, batch_results):
                    if ocr_res.get("error"):
                        raise RuntimeError(
                            f"OCR error on page {page_idx + 1}: {ocr_res['error']}"
                        )
                    blocks = reconstruct_blocks_from_ocr_lines(
                        ocr_res.get("lines", []),
                        float(ocr_res.get("width", 1000)),
                        float(ocr_res.get("height", 1400)),
                    )
                    page_infos[page_idx]["blocks"] = blocks
                    page_infos[page_idx]["method_used"] = "windows_ocr"
                done = min(n_ocr, start + chunk_size)
                pct = 45 + int((done / n_ocr) * 45)
                report(pct, f"OCR completed on {done} / {n_ocr} scanned page(s)")
        else:
            for i, (page_idx, proc_path) in enumerate(ocr_queue):
                pct = 45 + int((i / n_ocr) * 45)
                report(pct, f"Running {ocr_engine} on page {page_idx + 1} ({i + 1}/{n_ocr})...")
                blocks, method_used, page_layout = _run_ocr_on_single_image(
                    proc_path, ocr_engine, language, gemini_api_key
                )
                page_infos[page_idx]["blocks"] = blocks
                page_infos[page_idx]["method_used"] = method_used
                page_infos[page_idx]["page_layout"] = page_layout

    report(93, "Assembling editable document...")

    results: list[PageResult] = []
    for info in page_infos:
        blocks = info["blocks"]
        raw_text = _blocks_to_plain_text(blocks)
        results.append(
            PageResult(
                page_number=info["page_number"],
                source_type=info["source_type"],
                method_used=info["method_used"],
                width=info["width"],
                height=info["height"],
                blocks=blocks,
                raw_text=raw_text,
                char_count=len(raw_text),
                preview_image=info["preview_name"],
                page_layout=info.get("page_layout") or {},
            )
        )

    return results


def _run_ocr_on_single_image(
    proc_path: Path,
    ocr_engine: str,
    language: str,
    gemini_api_key: Optional[str],
) -> tuple[list[TextBlock], str, dict[str, Any]]:
    if ocr_engine == "rapidocr":
        res = run_rapidocr_single(proc_path)
        blocks = reconstruct_blocks_from_ocr_lines(
            res.get("lines", []),
            float(res.get("width", 1000)),
            float(res.get("height", 1400)),
        )
        return blocks, "rapidocr", {}
    if ocr_engine == "gemini":
        blocks, page_layout = run_gemini_ocr_single(proc_path, api_key=gemini_api_key)
        return blocks, "gemini", page_layout
    # Default: Windows Native OCR
    res_list = run_windows_ocr_batch([proc_path], language=language)
    res = res_list[0]
    if res.get("error"):
        raise RuntimeError(f"Windows OCR error: {res['error']}")
    blocks = reconstruct_blocks_from_ocr_lines(
        res.get("lines", []),
        float(res.get("width", 1000)),
        float(res.get("height", 1400)),
    )
    return blocks, "windows_ocr", {}


def _cell_to_str(cell: Any) -> str:
    if isinstance(cell, dict):
        return str(cell.get("text", "")).strip()
    return str(cell or "").strip()


def _blocks_to_plain_text(blocks: list[TextBlock]) -> str:
    parts: list[str] = []
    for b in blocks:
        if b.kind in ("table", "layout_grid") and b.rows:
            table_lines = [" | ".join(_cell_to_str(c) for c in r) for r in b.rows]
            parts.append("\n".join(table_lines))
        elif b.kind == "spacer":
            continue
        elif b.text:
            parts.append(b.text)
    return "\n\n".join(parts)
