@echo off
cd /d "%~dp0"
if exist "runtime\python.exe" (
 "runtime\python.exe" -B -s "doctor.py"
) else if exist ".venv\Scripts\python.exe" (
 ".venv\Scripts\python.exe" -B -s "doctor.py"
) else (
 py -3 "doctor.py"
)
pause
