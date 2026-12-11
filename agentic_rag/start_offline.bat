@echo off
cd /d "%~dp0"
echo Starting AI-Pedia in Offline Local Mode...
echo Open in browser: http://127.0.0.1:8000
".venv\Scripts\python.exe" main.py
pause
