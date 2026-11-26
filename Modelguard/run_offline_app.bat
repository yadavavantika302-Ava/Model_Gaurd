@echo off
cd /d "%~dp0"
echo Starting ModelGuard offline app...
echo On this computer, open http://127.0.0.1:5000
echo On another device on the same network, open http://<this-computers-ip>:5000
echo Find this computer's IPv4 address with ipconfig.
set "PYTHON_RUNNER=python"
py -3.13 -c "import flask, PIL" >nul 2>&1
if not errorlevel 1 set "PYTHON_RUNNER=py -3.13"
%PYTHON_RUNNER% -m flask --app src.app run --host 0.0.0.0 --port 5000
pause
