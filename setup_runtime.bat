```bat
@echo off
setlocal EnableExtensions
title OrangeGlasses Runtime Setup

echo.
echo ============================================
echo       OrangeGlasses Runtime Setup
echo ============================================
echo.

set "APP_DIR=%~dp0"
set "VENV_DIR=%APP_DIR%runtime"
set "PYTHON_CMD="

echo [1/5] Searching for installed Python...

where py >nul 2>&1
if not errorlevel 1 (
    for %%V in (3.14 3.13 3.12 3.11 3.10) do (
        if not defined PYTHON_CMD (
            py -%%V -c "import sys; print(sys.version)" >nul 2>&1
            if not errorlevel 1 set "PYTHON_CMD=py -%%V"
        )
    )
)

if not defined PYTHON_CMD (
    for %%P in (python.exe python3.exe) do (
        if not defined PYTHON_CMD (
            where %%P >nul 2>&1
            if not errorlevel 1 (
                %%P -c "import sys; print(sys.version)" >nul 2>&1
                if not errorlevel 1 set "PYTHON_CMD=%%P"
            )
        )
    )
)

if not defined PYTHON_CMD (
    echo ERROR: No usable Python installation was found.
    echo Install 64-bit Python 3.12 or 3.13, then retry.
    echo https://www.python.org/downloads/
    goto :error
)

echo Detected interpreter:
%PYTHON_CMD% --version
if errorlevel 1 goto :error

echo.
echo [2/5] Creating or checking the dedicated environment...

if exist "%VENV_DIR%\Scripts\python.exe" (
    echo Existing environment found.
    "%VENV_DIR%\Scripts\python.exe" -c "import sys; print(sys.version)"
    if errorlevel 1 (
        echo Existing environment appears broken.
        echo Delete the runtime folder and retry.
        goto :error
    )
) else (
    %PYTHON_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 goto :error
)

set "VPY=%VENV_DIR%\Scripts\python.exe"

echo.
echo [3/5] Updating pip...
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 goto :error

echo.
echo Select PyTorch runtime:
echo   1. NVIDIA CUDA 12.6
echo   2. CPU only
choice /C 12 /N /M "Choose 1 or 2: "

if errorlevel 2 goto :cpu
if errorlevel 1 goto :cuda

:cuda
echo.
echo [4/5] Installing CUDA-enabled PyTorch...
"%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto :error
goto :verify

:cpu
echo.
echo [4/5] Installing CPU-only PyTorch...
"%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :error

:verify
echo.
echo [5/5] Verifying installation...
"%VPY%" -c "import torch; print('PyTorch:',torch.__version__); print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if errorlevel 1 goto :error

echo.
echo Runtime setup completed.
echo Runtime: "%VPY%"
echo.
pause
exit /b 0

:error
echo.
echo Runtime setup failed. Review the error above.
echo.
pause
exit /b 1
```