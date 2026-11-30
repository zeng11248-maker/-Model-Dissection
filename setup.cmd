@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
py -3.13 -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Setup complete. Run start.cmd.
pause
exit /b 0
:failed
echo Setup failed. Check Python 3.13 x64 and the package download connection.
pause
exit /b 1
