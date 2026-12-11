@echo off
REM Removes both services (run as administrator).
setlocal
cd /d "%~dp0.."
net session >nul 2>&1
if errorlevel 1 (echo Please run as administrator. & pause & exit /b 1)
set NSSM=%~dp0nssm.exe
if not exist "%NSSM%" for /f "delims=" %%i in ('where nssm 2^>nul') do set NSSM=%%i
"%NSSM%" stop DocAssistantTunnel >nul 2>&1
"%NSSM%" remove DocAssistantTunnel confirm
"%NSSM%" stop DocAssistant >nul 2>&1
"%NSSM%" remove DocAssistant confirm
pause
