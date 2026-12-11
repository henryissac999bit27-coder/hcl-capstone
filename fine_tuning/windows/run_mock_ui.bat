@echo off
REM UI development WITHOUT the model: no GPU, starts in seconds. Replies are "[mock reply ...]";
REM small talk (hi, thanks, who are you ...) still works for real.
cd /d "%~dp0.."
if exist "..\venv\Scripts\activate.bat" call "..\venv\Scripts\activate.bat"
set SERVE=mock
echo UI on http://127.0.0.1:8000   (mock mode, no model)
python -m uvicorn api_server.api:app --host 127.0.0.1 --port 8000 --reload
pause
