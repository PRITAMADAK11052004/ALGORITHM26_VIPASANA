@echo off
setlocal
cd /d "%~dp0"
echo This utility copies the Sarvam source into an existing Bharosa AI folder.
echo It does not copy or delete .env, .venv, or data.
echo.
set /p TARGET=Enter the full path of your existing bharosa-ai-gemini folder: 
if not exist "%TARGET%\main.py" (
  echo [error] The target does not contain main.py. Check the folder path.
  pause
  exit /b 1
)
if /I "%CD%"=="%TARGET%" (
  echo [error] Source and target folders are the same.
  pause
  exit /b 1
)
robocopy "%CD%" "%TARGET%" /E /XF .env /XD .venv data __pycache__ .git
set RC=%ERRORLEVEL%
if %RC% GEQ 8 (
  echo [error] File copy failed. Robocopy exit code: %RC%
  pause
  exit /b %RC%
)
if exist "%TARGET%\bharosa\gemini_client.py" del /q "%TARGET%\bharosa\gemini_client.py"
echo.
echo Source files copied. Existing .env, .venv, and data were left untouched.
echo Now edit the TARGET .env file and configure SARVAM_API_KEY.
pause
