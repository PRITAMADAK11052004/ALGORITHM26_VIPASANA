"""Central settings. Override any of these with environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("QGEN_DATA_DIR", BASE_DIR / "storage"))

# ── Local LLM (Ollama) ──────────────────────────────────────
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:4b")
NUM_CTX = int(os.getenv("NUM_CTX", "6144"))          # context window sent to Ollama
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "900"))  # seconds; CPU inference can be slow

# ── Embeddings for RAG ──────────────────────────────────────
# auto   = MiniLM if available, otherwise built-in keyword ("hash") embedder
# minilm = sentence-transformers all-MiniLM-L6-v2
# ollama = Ollama embedding model (run: ollama pull nomic-embed-text)
# hash   = built-in, no downloads, weaker but fully offline
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "auto")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

# ── Chunking / retrieval ────────────────────────────────────
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
CONTEXT_CHARS = 3600        # max study-material characters sent with each question prompt
SHORT_DOC_CHARS = 3600      # documents this short are sent whole (no retrieval needed)
TOP_K = 10

# ── Generation ──────────────────────────────────────────────
BATCH_SIZE = 3              # questions per LLM call (small batches suit a 4B model)
MAX_PER_TYPE = 30
MAX_UPLOAD_MB = 25
