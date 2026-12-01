@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Virtual environment not found. Run install_windows.bat first.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
if "%~1"=="" (
    python main.py
) else (
    python main.py run %*
)
