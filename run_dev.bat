@echo off
rem Runs Optical Compass straight from the source code (no build / install needed).
rem The console window shows errors; if the program crashes it stays open.
setlocal
set "PY=%LOCALAPPDATA%\OpticalCompassDev\venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Development environment not found - creating it...
    powershell -ExecutionPolicy Bypass -File "%~dp0setup_dev.ps1"
    if errorlevel 1 ( pause & exit /b 1 )
)
rem keep __pycache__ out of the synced Yandex.Disk folder
set PYTHONDONTWRITEBYTECODE=1
"%PY%" "%~dp0app\main.py"
if errorlevel 1 (
    echo.
    echo Program exited with an error - see the messages above.
    pause
)
