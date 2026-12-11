@echo off
REM Installs the chatbot as a Windows service "DocAssistant" with NSSM: starts by itself when Windows starts, restarts if it crashes.
REM Run as administrator (right-click -> Run as administrator). Needs nssm.exe in this folder (or on PATH).
setlocal
cd /d "%~dp0.."
set SVC=DocAssistant

net session >nul 2>&1
if errorlevel 1 goto :notadmin
set NSSM=%~dp0nssm.exe
if not exist "%NSSM%" for /f "delims=" %%i in ('where nssm 2^>nul') do set NSSM=%%i
if not exist "%NSSM%" goto :nonssm
if not exist "%CD%\logs" mkdir "%CD%\logs"

"%NSSM%" stop %SVC% >nul 2>&1
"%NSSM%" remove %SVC% confirm >nul 2>&1

"%NSSM%" install %SVC% "%CD%\windows\run_service.bat"
"%NSSM%" set %SVC% AppDirectory "%CD%"
"%NSSM%" set %SVC% DisplayName "Document assistant (fine-tuned Phi-4-mini)"
"%NSSM%" set %SVC% Description "Chatbot UI + API on http://127.0.0.1:8000"
"%NSSM%" set %SVC% Start SERVICE_DELAYED_AUTO_START
"%NSSM%" set %SVC% AppStdout "%CD%\logs\service.log"
"%NSSM%" set %SVC% AppStderr "%CD%\logs\service.log"
"%NSSM%" set %SVC% AppRotateFiles 1
"%NSSM%" set %SVC% AppRotateOnline 1
"%NSSM%" set %SVC% AppRotateBytes 5000000
"%NSSM%" set %SVC% AppExit Default Restart
"%NSSM%" set %SVC% AppRestartDelay 15000
REM the service must find the model files you downloaded (Hugging Face cache of THIS user)
if defined HF_HOME (set HFH=%HF_HOME%) else (set HFH=%USERPROFILE%\.cache\huggingface)
"%NSSM%" set %SVC% AppEnvironmentExtra "HF_HOME=%HFH%"

"%NSSM%" start %SVC%
echo.
echo Service %SVC% installed and started. The model needs 1-2 minutes to load; then open http://127.0.0.1:8000
echo Log: %CD%\logs\service.log      Check: windows\service_status.bat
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
