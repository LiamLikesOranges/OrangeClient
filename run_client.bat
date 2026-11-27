@echo off
cd /d "%~dp0"
python orangeglasses_client.py
if errorlevel 1 pause