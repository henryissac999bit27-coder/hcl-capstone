@echo off
REM Installs the Cloudflare quick tunnel as a Windows service "DocAssistantTunnel" (starts with Windows, after DocAssistant).
REM Run as administrator. Needs nssm.exe and cloudflared.exe in this folder (or on PATH).
REM NOTE: a quick tunnel gets a NEW address every time it starts. Run windows\show_url.bat to see the current one.
setlocal
cd /d "%~dp0.."
set SVC=DocAssistantTunnel

net session >nul 2>&1
if errorlevel 1 goto :notadmin
set NSSM=%~dp0nssm.exe
if not exist "%NSSM%" for /f "delims=" %%i in ('where nssm 2^>nul') do set NSSM=%%i
if not exist "%NSSM%" goto :nonssm
set CF=%~dp0cloudflared.exe
if not exist "%CF%" for /f "delims=" %%i in ('where cloudflared 2^>nul') do set CF=%%i
if not exist "%CF%" goto :nocf
if not exist "%CD%\logs" mkdir "%CD%\logs"

"%NSSM%" stop %SVC% >nul 2>&1
"%NSSM%" remove %SVC% confirm >nul 2>&1

"%NSSM%" install %SVC% "%CF%" tunnel --no-autoupdate --url http://127.0.0.1:8000
"%NSSM%" set %SVC% AppDirectory "%CD%"
"%NSSM%" set %SVC% DisplayName "Document assistant tunnel (Cloudflare)"
"%NSSM%" set %SVC% Start SERVICE_DELAYED_AUTO_START
"%NSSM%" set %SVC% DependOnService DocAssistant
"%NSSM%" set %SVC% AppStdout "%CD%\logs\tunnel.log"
"%NSSM%" set %SVC% AppStderr "%CD%\logs\tunnel.log"
"%NSSM%" set %SVC% AppRotateFiles 1
"%NSSM%" set %SVC% AppRotateOnline 1
"%NSSM%" set %SVC% AppRotateBytes 2000000
"%NSSM%" set %SVC% AppExit Default Restart
"%NSSM%" set %SVC% AppRestartDelay 15000

"%NSSM%" start %SVC%
echo.
echo Tunnel service installed. Wait 20 seconds, then run windows\show_url.bat to get the public address.
pause
exit /b 0

:notadmin
echo Please run this file as administrator (right-click -> Run as administrator).
pause
exit /b 1

:nonssm
echo nssm.exe not found. Download https://nssm.cc/release/nssm-2.24.zip , copy win64\nssm.exe into %~dp0 and run this again.
pause
exit /b 1

:nocf
echo cloudflared.exe not found. Copy the file you used for the tunnel into %~dp0 (or put it on PATH) and run this again.
pause
exit /b 1
