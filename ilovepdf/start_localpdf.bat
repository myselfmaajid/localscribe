@echo off
title LocalPDF OCR Studio
cd /d "%~dp0"
echo ===================================================
echo   LocalPDF OCR Studio - Free PDF to Editable Word
echo   Running at http://127.0.0.1:8001
echo ===================================================
echo.
start "" "http://127.0.0.1:8001"
python -m uvicorn app.server:app --host 127.0.0.1 --port 8001
pause
