from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source_id: str
    source_path: str
    source_name: str
    page: int
    chunk_index: int
    text: str


def split_into_chunks(text: str, chunk_size: int = 1100, overlap: int = 180) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph/sentence boundaries."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    normalized = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n").replace("\r", "\n"))
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(normalized)

    while start < text_len:
        hard_end = min(start + chunk_size, text_len)
        end = hard_end

        if hard_end < text_len:
            min_boundary = start + int(chunk_size * 0.60)
            candidates = [
                normalized.rfind("\n\n", min_boundary, hard_end),
                normalized.rfind("\n", min_boundary, hard_end),
                normalized.rfind(". ", min_boundary, hard_end),
                normalized.rfind("? ", min_boundary, hard_end),
                normalized.rfind("! ", min_boundary, hard_end),
                normalized.rfind(" ", min_boundary, hard_end),
            ]
            boundary = max(candidates)
            if boundary >= min_boundary:
                end = boundary + (2 if normalized[boundary : boundary + 2] in {"\n\n", ". ", "? ", "! "} else 1)

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks


def _read_text_file(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeError(f"Could not decode text file: {path}")


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs. Text/Markdown files use page 0."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # pragma: no cover - depends on encrypted PDF
                raise ValueError(f"PDF is encrypted and cannot be opened: {path.name}") from exc
        pages: list[tuple[int, str]] = []
        for index, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append((index, page_text))
        if not pages:
            raise ValueError(
                f"No selectable text was found in {path.name}. It may be a scanned PDF; "
                "run OCR first or provide a text-based PDF."
            )
        return pages

    if suffix in {".txt", ".md"}:
        text = _read_text_file(path).strip()
        if not text:
            raise ValueError(f"The file is empty: {path.name}")
        return [(0, text)]

    raise ValueError(
        f"Unsupported file type '{suffix}'. Supported formats: PDF, TXT and MD."
    )


def expand_input_paths(inputs: Iterable[str | Path]) -> list[Path]:
    """Expand file and directory arguments into unique supported files."""
    found: dict[str, Path] = {}
    for raw in inputs:
        path = Path(raw).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")
        candidates = path.rglob("*") if path.is_dir() else [path]
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                resolved = candidate.resolve()
                found[str(resolved).lower()] = resolved
    return sorted(found.values(), key=lambda item: str(item).lower())


def build_chunks(
    path: Path, pages: list[tuple[int, str]], chunk_size: int, overlap: int
) -> list[DocumentChunk]:
    resolved_path = str(path.resolve())
    source_id = hashlib.sha256(resolved_path.encode("utf-8")).hexdigest()
    result: list[DocumentChunk] = []

    for page_number, page_text in pages:
        page_chunks = split_into_chunks(page_text, chunk_size, overlap)
        for index, chunk_text in enumerate(page_chunks):
            identity = f"{source_id}|{page_number}|{index}|{chunk_text}"
            chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            result.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    source_id=source_id,
                    source_path=resolved_path,
                    source_name=path.name,
                    page=page_number,
                    chunk_index=index,
                    text=chunk_text,
                )
            )
    return result
