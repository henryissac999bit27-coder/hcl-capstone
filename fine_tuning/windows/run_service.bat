@echo off
REM Start script used by the Windows service (install_service.bat). It is run_local.bat without the pause and without activate.
REM KEEP THESE SETTINGS THE SAME AS YOUR windows\run_local.bat (adapter, port, token ...).
set ADAPTER=adapters\ft_r16_e6_final_v2
set HOST=127.0.0.1
set PORT=8000
set VENV=..\venv

cd /d "%~dp0.."
set SERVE=finetuned
set SLM_FORCE_GPU0=1
set USE_HUB_KERNELS=0
set FEEDBACK_ADMIN_TOKEN=henry123
set ADAPTER_PATH=%CD%\%ADAPTER%
set HF_HUB_OFFLINE=1
set TOKENIZERS_PARALLELISM=false

echo [%date% %time%] starting on http://%HOST%:%PORT%  adapter=%ADAPTER_PATH%
"%VENV%\Scripts\python.exe" -m uvicorn api_server.api:app --host %HOST% --port %PORT%
echo [%date% %time%] server stopped with code %ERRORLEVEL%
exit /b %ERRORLEVEL%
