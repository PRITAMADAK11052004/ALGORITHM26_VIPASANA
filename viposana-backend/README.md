# Viposana backend – offline AI question generator (FastAPI + Ollama + RAG)

## Run (Windows)
Ollama running with `qwen3:4b` pulled, then:
```
start_backend.bat
```
or manually:
```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --port 8000
```
Open http://localhost:8000/docs to try every endpoint in the browser.

Quick test without the API: `python cli.py samples\operating_systems_notes.txt --mcq 4 --short 2 --descriptive 1`

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Ollama online? model installed? |
| POST | `/api/documents` | multipart: `file` (pdf/docx/txt) or `text`, optional `title` → `{doc_id, pages, chunks, ...}` |
| POST | `/api/documents/{doc_id}/topics` | → `{topics: [{name, subtopics[]}]}` |
| POST | `/api/generate` | stream of NDJSON events (see below) |

`POST /api/generate` body:
```json
{"doc_id": "abc123", "units": [{"topic": "Memory Management", "subtopic": "Paging"}],
 "counts": {"mcq": 5, "short": 3, "descriptive": 2}, "difficulty": "mixed"}
```
`difficulty`: easy | medium | hard | mixed. Response lines: `start`, `questions` (items: type, difficulty,
topic, subtopic, marks, question, options, correct_index, answer, explanation, pages), `progress`,
`warning`, `error`, `done`.

## Pipeline
extract text → sentence-aware chunks → MiniLM embeddings → NumPy vector store →
topic detection (Qwen3, JSON schema) → hybrid retrieval (vectors + BM25) per topic →
Qwen3 structured generation → validation/dedupe/MCQ shuffle → streamed to client.

## Settings (env vars)
`LLM_MODEL` (qwen3:4b), `NUM_CTX` (6144), `EMBED_BACKEND` (auto | minilm | ollama | hash), `OLLAMA_URL`.
MiniLM downloads ~80 MB once, then works offline; if unavailable the app falls back to a keyword embedder.

## Files
main.py (API) · extractor.py · chunker.py · embedder.py · vector_store.py · topics.py ·
questions.py (prompts, RAG, validation) · ollama_client.py · config.py · cli.py · tests/fake_ollama.py
