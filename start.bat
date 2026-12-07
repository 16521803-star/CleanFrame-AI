@echo off
title RemoveTagAI - Meta AI Watermark Remover
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Dang tao moi truong Python va cai dat thu vien...
    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt
)

echo [OK] Dang khoi dong RemoveTagAI tai http://127.0.0.1:8000 (ho tro mang LAN cho dien thoai)...
start "" http://127.0.0.1:8000
.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000
pause
