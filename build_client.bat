@echo off
setlocal
cd /d "%~dp0"

python -m pip install --upgrade pyinstaller

python -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --windowed ^
    --onefile ^
    --name OrangeGlassesClient ^
    orangeglasses_client.py

echo.
echo Build finished.
echo Executable: dist\OrangeGlassesClient.exe
