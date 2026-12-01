from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _as_int(name: str, default: int, minimum: int | None = None) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


@dataclass(frozen=True)
class Settings:
    sarvam_api_key: str | None
    sarvam_model: str
    sarvam_max_tokens: int
    sarvam_reasoning_effort: str
    embedding_model: str
    database_dir: Path
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_context_chars: int


def get_settings() -> Settings:
    database_dir = Path(os.getenv("BHAROSA_DB_DIR", "data/lancedb"))
    if not database_dir.is_absolute():
        database_dir = PROJECT_ROOT / database_dir

    chunk_size = _as_int("CHUNK_SIZE", 1100, minimum=200)
    chunk_overlap = _as_int("CHUNK_OVERLAP", 180, minimum=0)
    if chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    reasoning_effort = os.getenv("SARVAM_REASONING_EFFORT", "none").strip().lower()
    allowed_efforts = {"none", "low", "medium", "high", "max"}
    if reasoning_effort not in allowed_efforts:
        raise ValueError(
            "SARVAM_REASONING_EFFORT must be one of: "
            + ", ".join(sorted(allowed_efforts))
        )

    return Settings(
        sarvam_api_key=os.getenv("SARVAM_API_KEY") or None,
        sarvam_model=os.getenv("SARVAM_MODEL", "sarvam-105b").strip(),
        sarvam_max_tokens=_as_int("SARVAM_MAX_TOKENS", 2048, minimum=1),
        sarvam_reasoning_effort=reasoning_effort,
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip(),
        database_dir=database_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=_as_int("TOP_K", 5, minimum=1),
        max_context_chars=_as_int("MAX_CONTEXT_CHARS", 18000, minimum=2000),
    )
