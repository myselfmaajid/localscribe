# SaaS Studio — Web Applications Hub

Organized multi-project SaaS & web application monorepo:

| Project | Folder | Description | Start Script |
| :--- | :--- | :--- | :--- |
| **LocalScribe** | [`localscribe/`](localscribe/) | Unlimited local audio/video transcription & subtitle studio (TurboScribe alternative) | `localscribe/start_localscribe.bat` (port `8000`) |
| **VeriScholar** | [`verischolar/`](verischolar/) | Academic originality, AI detection, multi-provider humanizer & cover-page report studio | `verischolar/start_verischolar.bat` (port `8010`) |
| **LocalPDF (iLovePDF)** | [`ilovepdf/`](ilovepdf/) | Scanned/digital PDF OCR & editable `.docx` converter | `ilovepdf/start_localpdf.bat` |
| **REA** | [`rea-main/`](rea-main/) | Reverse Engineering Assistant reference repository | — |

> Shared environment keys live in the root `.env` file (git-ignored), and each project's `samples/` and `app/data/` directories are excluded from Git.
