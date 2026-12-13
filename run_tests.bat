@echo off
rem Runs the automated tests (no camera needed). Extra arguments go to pytest, e.g. run_tests.bat -k grid
setlocal
set "PY=%LOCALAPPDATA%\OpticalCompassDev\venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Development environment not found - creating it...
    powershell -ExecutionPolicy Bypass -File "%~dp0setup_dev.ps1"
    if errorlevel 1 ( pause & exit /b 1 )
)
"%PY%" -c "import pytest" 2>nul || "%PY%" -m pip install -r "%~dp0requirements-dev.txt"
rem keep __pycache__ and the pytest cache out of the synced folder
set PYTHONDONTWRITEBYTECODE=1
"%PY%" -m pytest "%~dp0tests" -p no:cacheprovider %*
