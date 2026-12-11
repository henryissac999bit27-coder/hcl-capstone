@echo off
REM Prints the current public tunnel address (the newest one in logs\tunnel.log).
cd /d "%~dp0.."
powershell -NoProfile -Command "$m = Select-String -Path 'logs\tunnel.log' -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -ErrorAction SilentlyContinue | Select-Object -Last 1; if ($m) { 'Public address: ' + $m.Matches[0].Value } else { 'No address yet. Is the DocAssistantTunnel service running? (windows\service_status.bat)' }"
pause
