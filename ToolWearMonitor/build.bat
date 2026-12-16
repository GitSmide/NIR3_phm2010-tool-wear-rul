@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo NIR3 virtual environment not found. Extract to the NIR3 project root.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import streamlit" >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install streamlit
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" ".\ToolWearMonitor\build_release.py" --project .
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Build failed. See the error above.
pause
exit /b 1
