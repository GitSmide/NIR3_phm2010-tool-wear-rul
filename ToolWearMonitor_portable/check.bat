@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "%~dp0check_portable.py"
if errorlevel 1 (
  echo CHECK FAILED
) else (
  echo CHECK OK
)
pause
