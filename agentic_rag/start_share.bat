@echo off
cd /d "%~dp0"
echo Starting AI-Pedia + Cloudflare Public Link...
".venv\Scripts\python.exe" main.py --tunnel
pause
