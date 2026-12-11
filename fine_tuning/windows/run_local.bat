@echo off
REM Start the chatbot (UI + API) on this laptop. Edit the 4 settings below, then double-click.
REM It serves ONE model (fine-tuned = Phi-4-mini + adapter): a 4 GB GPU cannot hold two.

set ADAPTER=adapters\ft_r16_e6_final_v2
set HOST=127.0.0.1
set PORT=8000
set VENV=..\venv

REM HOST=127.0.0.1 : only this laptop.   HOST=0.0.0.0 : other PCs on the network too (then also run open_firewall.bat as admin).

cd /d "%~dp0.."
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"

set SERVE=finetuned
set SLM_FORCE_GPU0=1
set USE_HUB_KERNELS=0
set ADAPTER_PATH=%CD%\%ADAPTER%
set HF_HUB_OFFLINE=1
set TOKENIZERS_PARALLELISM=false
set FEEDBACK_ADMIN_TOKEN=CHANGE_ME_ADMIN_TOKEN
echo Starting on http://%HOST%:%PORT%   (the first start loads the model: about 1-2 minutes)
echo Adapter: %ADAPTER_PATH%
python -m uvicorn api_server.api:app --host %HOST% --port %PORT%
pause
