@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto setup
if not exist "ENVIRONMENT_OK" goto setup
goto launch
:setup
call "%~dp0setup.bat"
if errorlevel 1 exit /b 1
:launch
if not exist "ENVIRONMENT_OK" exit /b 1
".venv\Scripts\python.exe" "%~dp0launch.py"
if errorlevel 1 pause
