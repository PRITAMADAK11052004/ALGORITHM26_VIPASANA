# Bharosa AI — Sarvam RAG Terminal Edition

A terminal-based Retrieval-Augmented Generation (RAG) assistant. Select PDF, TXT, or Markdown documents, let Bharosa AI index them locally, and ask questions from the terminal. Sarvam AI generates the final answers.

## What it does

- Extracts text from PDF files (page-aware), TXT, and Markdown files.
- Splits documents into overlapping text chunks.
- Creates local embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Stores document chunks and vectors persistently in LanceDB.
- Retrieves the most relevant document chunks for each question.
- Sends the question and retrieved context to Sarvam AI Chat Completion (`sarvam-105b`) for answer generation.
- Cites retrieved document chunks with labels such as `[D1]` and `[D2]`.
- Keeps a short conversation history in the current terminal session.

The document extraction, chunking, embeddings, and vector storage run locally. The retrieved text, recent conversation context, and question are sent to Sarvam AI to generate the answer.

**External web search is not included in this edition.** The documented Sarvam Chat Completion endpoint used here is a text-generation endpoint; the app will not claim that it has searched the web. When information is missing from the uploaded documents, Bharosa AI will say so or clearly label any general background explanation.

## Sarvam API configuration

This project uses Sarvam's documented V1 endpoint:

- Endpoint: `https://api.sarvam.ai/v1/chat/completions`
- Authentication header: `api-subscription-key`
- Default model: `sarvam-105b`

Create an API subscription key in the Sarvam dashboard and store it only in `.env`. See the official Sarvam documentation:

- Authentication: https://docs.sarvam.ai/api-reference/authentication
- Chat Completion: https://docs.sarvam.ai/api/token-factory/chat-completions

## Requirements

- Windows 10/11, macOS, or Linux
- Python 3.10 or later (Python 3.11 is recommended for the current project environment)
- A Sarvam AI API subscription key
- Internet access for Sarvam API calls and for the first MiniLM model download

## Windows setup

1. Extract the ZIP.
2. Open the extracted project folder in VS Code.
3. Open the integrated terminal (**Terminal → New Terminal**).
4. Create and activate a virtual environment, if you do not already have one:

   ```cmd
   py -3 -m venv .venv
   .venv\Scripts\activate.bat
   ```

   If your Python Launcher does not find Python 3.11, use the full Python 3.11 executable path, for example:

   ```cmd
   "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" -m venv .venv
   .venv\Scripts\activate.bat
   ```

5. Install packages:

   ```cmd
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

6. Create `.env` and open it:

   ```cmd
   if not exist .env copy .env.example .env
   code .env
   ```

7. Set `SARVAM_API_KEY` to your actual Sarvam API subscription key. Do not add quotation marks.
8. Save `.env` with `Ctrl+S`.

## Replacing the Gemini code while preserving your current database

If you are migrating the existing `bharosa-ai-gemini` folder, do **not** delete the existing folder. Extract this Sarvam ZIP, then copy the Sarvam project files into your existing `bharosa-ai-gemini` directory and allow source files to be replaced.

Keep these existing items:

- `.venv/` — your Python virtual environment
- `.env` — edit it to contain `SARVAM_API_KEY` and the Sarvam settings below
- `data/lancedb/` — your previously indexed document vectors and chunks

The Sarvam edition uses the same local LanceDB path and schema as the Gemini edition. If you copy the updated source files into the same project folder and leave `BHAROSA_DB_DIR=data/lancedb`, the existing local index should be reusable without re-ingesting the PDFs.

## `.env` settings

Use these values in `.env`:

```env
SARVAM_API_KEY=PASTE_YOUR_SARVAM_API_KEY_HERE
SARVAM_MODEL=sarvam-105b
SARVAM_MAX_TOKENS=2048
SARVAM_REASONING_EFFORT=none

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
BHAROSA_DB_DIR=data/lancedb
CHUNK_SIZE=1100
CHUNK_OVERLAP=180
TOP_K=5
MAX_CONTEXT_CHARS=18000
```

`SARVAM_REASONING_EFFORT` can be `none`, `low`, `medium`, `high`, or `max`. `none` disables reasoning tokens for the supported `sarvam-105b` model and leaves more of the configured output-token budget for the final answer. For longer or more complex reasoning, try `low` or `medium` and monitor your account's credit usage.

The default `SARVAM_MAX_TOKENS=2048` is a conservative output budget. Sarvam's documented limits can depend on account tier. Increase it only if your account allows it and you need longer answers.

## Verify the Sarvam API key

After activating `.venv` and saving `.env`, run:

```cmd
python test_sarvam_connection.py
```

A successful test prints:

```text
[ok] Sarvam API connection successful.
```

The test sends a small live request and may consume a small amount of API usage/credits.

## Run Bharosa AI and manually select documents

To start the file picker, index selected PDF/TXT/MD documents, and enter the terminal chat:

```cmd
python main.py
```

To chat with documents already indexed:

```cmd
python main.py chat
```

A Windows file-selection window opens when starting with `python main.py`. Select one or more PDF, TXT, or Markdown (`.md`) files and press **Open**. You do not need to type document paths.

To add more documents while chatting, enter:

```text
:upload
```

The local database persists in `data/lancedb`; previously indexed documents remain available across launches.

## Terminal commands

- `:help` — show commands
- `:upload` — open a file picker and add PDF/TXT/MD files
- `:sources` — list indexed files
- `:ingest "path to file.pdf"` — add another PDF/TXT/MD file or directory
- `:clear` — clear conversation history only; indexed documents remain
- `:exit` — exit Bharosa AI

Other commands:

```cmd
python main.py sources
python main.py ingest "C:\docs\paper.pdf"
python main.py clear
```

`python main.py clear` removes all indexed chunks. It does not delete the original PDF or text files.

## Troubleshooting

**`SARVAM_API_KEY is not configured`** — ensure `.env` is in the same folder as `main.py` and the key is assigned to `SARVAM_API_KEY`.

**HTTP 403 / `invalid_api_key_error`** — Sarvam documents HTTP 403 for authentication failures. Generate or copy the API subscription key from the Sarvam dashboard and check for missing spaces or line breaks.

**HTTP 403 with a different error code** — the key may be valid but the requested model/API may not be enabled for the account. Check the Sarvam dashboard and account access.

**HTTP 404 / model not found** — check that `SARVAM_MODEL` is exactly `sarvam-105b`. Model IDs are case-sensitive.

**HTTP 429** — check remaining credits, rate limits, and account usage in the Sarvam dashboard.

**Output stops early** — lower `SARVAM_REASONING_EFFORT` or raise `SARVAM_MAX_TOKENS` within your account's allowed limit.

**First run takes longer** — MiniLM is downloaded and cached on first use. Later runs reuse the local model cache.

**No selectable text in PDF** — the PDF is likely scanned. OCR it before ingestion; OCR is not included in this terminal edition.

## Tests

```cmd
python -m unittest discover -s tests -v
```

These tests mock the Sarvam HTTP response; they do not require an API key. `python test_sarvam_connection.py` separately performs a live API check.

## Project layout

```text
bharosa-ai-sarvam/
├── main.py
├── test_sarvam_connection.py
├── bharosa/
│   ├── config.py
│   ├── documents.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── sarvam_client.py
│   └── rag.py
├── tests/
├── requirements.txt
├── .env.example
├── install_windows.bat
└── run_windows.bat
```
