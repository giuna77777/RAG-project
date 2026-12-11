@echo off
cd /d "C:\Users\Giorgi\Desktop\made_by_claude\samushaos_dawyebistvis\rag-project - Copy"
start cmd /k python -m uvicorn app.main:app --reload
timeout /t 3 /nobreak >nul
start chrome http://127.0.0.1:8000/docs