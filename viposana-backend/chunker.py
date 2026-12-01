"""Sentence-aware chunking with overlap. Keeps the page number for citations."""
import re

from config import CHUNK_CHARS, CHUNK_OVERLAP

_SPLIT = re.compile(r"(?<=[.!?])\s+|\n\s*\n|\n(?=\s*(?:[-•*]|\d+[.)])\s)")


def _units(text: str) -> list[str]:
    out: list[str] = []
    for part in _SPLIT.split(text):
        part = re.sub(r"\s*\n\s*", " ", part or "").strip()
        if not part:
            continue
        while len(part) > CHUNK_CHARS:                      # hard-split run-on text at a space
            cut = part.rfind(" ", 0, CHUNK_CHARS)
            cut = cut if cut > CHUNK_CHARS // 2 else CHUNK_CHARS
            out.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            out.append(part)
    return out


def chunk_pages(pages: list[str]) -> list[dict]:
    chunks: list[dict] = []
    for page_no, text in enumerate(pages, start=1):
        buf: list[str] = []
        size = 0
        for unit in _units(text):
            if size + len(unit) > CHUNK_CHARS and buf:
                chunks.append({"text": " ".join(buf), "page": page_no})
                # carry trailing sentences forward as overlap
                keep: list[str] = []
                kept = 0
                for u in reversed(buf):
                    if kept + len(u) > CHUNK_OVERLAP:
                        break
                    keep.insert(0, u)
                    kept += len(u)
                buf, size = keep, kept
            buf.append(unit)
            size += len(unit) + 1
        if buf:
            tail = " ".join(buf)
            if not chunks or chunks[-1]["page"] != page_no or tail != chunks[-1]["text"]:
                chunks.append({"text": tail, "page": page_no})
    for i, c in enumerate(chunks):
        c["id"] = i
    return chunks
