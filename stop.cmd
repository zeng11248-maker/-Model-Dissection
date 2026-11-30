@echo off
cd /d "%~dp0"
if exist "runtime\python.exe" (
  "runtime\python.exe" -B -s "launcher.py" --stop
) else if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B -s "launcher.py" --stop
) else (
  py -3 "launcher.py" --stop
)
