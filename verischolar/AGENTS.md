# VeriScholar — `AGENTS.md`

Academic Plagiarism & AI Detection Studio (FastAPI + PyTorch/Transformers + scikit-learn + PyMuPDF/python-docx).
Active entrypoint: `python -m uvicorn app.server:app --host 127.0.0.1 --port 8010` (launched via `start_verischolar.bat`).

## Ownership & Lanes
| Lane | Path | Purpose |
| :--- | :--- | :--- |
| Parsing | `app/document_parser.py` | PDF/DOCX/TXT extraction in true body order + section classification |
| AI Detection | `app/ai_detector.py` | Multi-engine AI detection (Neural + DistilGPT-2 PPL/GLTR/Fast-DetectGPT + Stylometry) |
| Plagiarism | `app/plagiarism_engine.py` | Web & Academic discovery + 4-gram shingle & excerpt-level paraphrase matching |
| Reports & UI | `app/report_generator.py`, `app/cover_generator.py`, `templates/`, `static/` | Turnitin-style cover & full reports, FastAPI UI |
| Benchmarks | `samples/official_turnitin_reports/` | Read-only ground truth (Turnitin vs Textul vs VeriScholar) |

## Done Means
- `python -m py_compile app/document_parser.py app/ai_detector.py app/plagiarism_engine.py` passes.
- Benchmark on `D2 Project Plan Report PhishGuard (1).docx` and `Thesis-2 (1).docx` runs without errors and beats Textul on both AI and Similarity while moving closer to Official Turnitin.

## NEVER
- NEVER edit or delete files inside `samples/`.
- NEVER log or commit `.env` API keys.
- NEVER hardcode document-specific rules or scores; all improvements must generalize to unseen academic theses.
