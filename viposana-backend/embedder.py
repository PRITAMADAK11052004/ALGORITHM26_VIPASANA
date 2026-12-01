"""Embeddings for retrieval. All backends run locally."""
import re
import zlib

import numpy as np

import ollama_client
from config import EMBED_BACKEND, OLLAMA_EMBED_MODEL

_minilm = None
_STOP = set("a an the of and or to in on for with by is are was were be as at from that this it its into "
            "which what how why when where who whom can may will shall should would could also than then "
            "these those their there such not no do does did done has have had".split())


def _load_minilm():
    global _minilm
    if _minilm is None:
        from sentence_transformers import SentenceTransformer
        try:   # prefer the local cache so nothing touches the network
            _minilm = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            _minilm = SentenceTransformer("all-MiniLM-L6-v2")
    return _minilm


def _hash_embed(texts: list[str], dim: int = 768) -> np.ndarray:
    """Dependency-free bag-of-words embedding via the hashing trick (unigrams + bigrams)."""
    out = np.zeros((len(texts), dim), dtype="float32")
    for i, t in enumerate(texts):
        words = [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in _STOP]
        grams = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for g in grams:
            h = zlib.crc32(g.encode())
            out[i, h % dim] += 1.0
    out = np.log1p(out)
    return out


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return (m / n).astype("float32")


def embed_texts(texts: list[str], backend: str | None = None) -> tuple[np.ndarray, str]:
    """Embed texts. Returns (L2-normalised matrix, backend actually used)."""
    want = (backend or EMBED_BACKEND).lower()
    order = {"auto": ["minilm", "hash"], "minilm": ["minilm"], "ollama": ["ollama"], "hash": ["hash"]}.get(want, ["hash"])
    last_err = None
    for name in order:
        try:
            if name == "minilm":
                vecs = _load_minilm().encode(texts, batch_size=32, convert_to_numpy=True,
                                             show_progress_bar=False)
            elif name == "ollama":
                vecs = np.array(ollama_client.embed(texts, OLLAMA_EMBED_MODEL), dtype="float32")
            else:
                vecs = _hash_embed(texts)
            return _normalize(np.asarray(vecs, dtype="float32")), name
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"[Embedder] '{name}' unavailable ({e}); trying next option")
    raise RuntimeError(f"No embedding backend worked: {last_err}")
