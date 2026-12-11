@echo off
REM Shows whether the two services run and whether the chatbot answers.
cd /d "%~dp0.."
echo --- DocAssistant (the chatbot)
sc query DocAssistant | findstr /i "STATE"
echo --- DocAssistantTunnel (public address)
sc query DocAssistantTunnel | findstr /i "STATE"
echo --- Does the chatbot answer?
curl.exe -s -m 5 http://127.0.0.1:8000/health || echo not answering yet (the model loads for 1-2 minutes after a start). See logs\service.log
echo.
echo --- last lines of logs\service.log
powershell -NoProfile -Command "if (Test-Path 'logs\service.log') { Get-Content 'logs\service.log' -Tail 8 }"
pause
