@echo off
REM Run AS ADMINISTRATOR (right-click -> Run as administrator). Lets other PCs on the same network reach port 8000.
REM Use only on a trusted network: the chatbot has no login.
netsh advfirewall firewall add rule name="Document assistant 8000" dir=in action=allow protocol=TCP localport=8000 profile=private
echo Done. Start the server with HOST=0.0.0.0 in run_local.bat, then open http://THIS-PC-IP:8000 from another PC.
echo This PC's IP addresses:
ipconfig | findstr /i "IPv4"
pause
