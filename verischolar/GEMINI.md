# GEMINI.md — VeriScholar Project Instructions

Follow `AGENTS.md` and the global `gemini-agent-playbook` skill for all changes in `C:\Users\Majid Naveed\Desktop\turboscribe\verischolar`.

## Rules
1. Always edit active modules under `app/` (`app/document_parser.py`, `app/ai_detector.py`, `app/plagiarism_engine.py`, `app/server.py`), not legacy root copies.
2. Keep `samples/` strictly read-only.
3. Every calibration change must generalize across unseen research papers and theses (no overfitting to sample filenames or specific strings).
4. Verify every change by running the Python syntax check and benchmark evaluation after the final edit.
