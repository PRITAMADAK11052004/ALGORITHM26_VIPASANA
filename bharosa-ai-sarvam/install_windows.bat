@echo off
setlocal
cd /d "%~dp0"

echo ====================================================
echo       BHAROSA AI - SARVAM EDITION INSTALLER
echo ====================================================

if not exist .venv (
    echo [setup] Creating Python virtual environment...
    py -3 -m venv .venv
    if errorlevel 1 (
        echo [error] Could not create .venv using the Python Launcher.
        echo If Python 3.11 is installed at the usual path, run:
        echo "%%LOCALAPPDATA%%\Programs\Python\Python311\python.exe" -m venv .venv
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto :failed
python -m pip install -r requirements.txt
if errorlevel 1 goto :failed

if not exist .env copy .env.example .env

echo.
echo Installation complete.
echo 1. Open .env and paste your Sarvam API key after SARVAM_API_KEY=.
echo 2. Run python test_sarvam_connection.py to test the API.
echo 3. Run python main.py and choose your PDF/TXT/MD documents.
echo.
pause
exit /b 0

:failed
echo.
echo [error] Dependency installation failed. Read the error above.
pause
exit /b 1
