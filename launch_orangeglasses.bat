
@echo off
setlocal
set "APP_DIR=%~dp0"
set "PYTHON=%APP_DIR%runtime\Scripts\python.exe"
set "CLIENT=%APP_DIR%client.py"

if not exist "%PYTHON%" (
    echo OrangeGlasses runtime not found.
    echo Run setup_runtime.bat first.
    pause
    exit /b 1
)

if not exist "%CLIENT%" (
    echo client.py not found.
    echo Place your Tkinter client beside this launcher.
    pause
    exit /b 1
)

"%PYTHON%" "%CLIENT%"
if errorlevel 1 (
    echo OrangeGlasses exited with an error.
    pause
)
endlocal
