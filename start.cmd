@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
if exist "runtime\python.exe" (
  "runtime\python.exe" -B -s "launcher.py"
) else if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B -s "launcher.py"
) else (
  py -3 "launcher.py"
)
if errorlevel 1 pause
