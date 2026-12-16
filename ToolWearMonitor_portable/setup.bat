@echo off
setlocal
cd /d "%~dp0"
py -3.14 -c "import sys; assert sys.version_info[:2]==(3,14)" >nul 2>&1
if not errorlevel 1 (
  py -3.14 "%~dp0setup_env.py"
  goto finished
)
python -c "import sys; assert sys.version_info[:2]==(3,14)" >nul 2>&1
if errorlevel 1 goto missing
python "%~dp0setup_env.py"
:finished
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" pause
exit /b %RESULT%
:missing
echo Python 3.14 is required. Install it from https://www.python.org/downloads/
pause
exit /b 1
