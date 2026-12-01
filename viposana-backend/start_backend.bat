@echo off
REM API on http://localhost:8000  (interactive docs: http://localhost:8000/docs)
REM Ollama must be running: ollama serve
cd /d %~dp0
if not exist .venv ( python -m venv .venv )
call .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --port 8000
