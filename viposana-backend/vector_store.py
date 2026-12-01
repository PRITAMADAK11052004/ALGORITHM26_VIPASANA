"""Tiny on-disk vector store (one folder per document). Cosine search with NumPy.

Study material is a few thousand chunks at most, so exact brute-force search is
instant and avoids needing FAISS/LanceDB installs.
"""
import json
import math
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from config import DATA_DIR


@dataclass
class Doc:
    meta: dict
    text: str
    chunks: list[dict]
    vecs: np.ndarray
    _bm25: dict | None = field(default=None, repr=False)


_STOP = set("a an the of and or to in on for with by is are was were be as at from that this it its into which "
            "what how why when where who can may will should would could also than then these those their "
            "there such not no do does did has have had".split())


def _terms(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _STOP or len(w) < 2:
            continue
        for suf in ("ing", "es", "ed", "s"):          # crude stemmer: good enough for matching
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


def _bm25_index(doc: "Doc") -> dict:
    if doc._bm25 is None:
        docs = [Counter(_terms(c["text"])) for c in doc.chunks]
        df = Counter(t for d in docs for t in d)
        lens = [sum(d.values()) for d in docs]
        doc._bm25 = {"docs": docs, "df": df, "lens": lens, "avg": (sum(lens) / max(1, len(lens))) or 1}
    return doc._bm25


def _bm25_scores(doc: "Doc", query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    ix = _bm25_index(doc)
    n = len(ix["docs"])
    scores = np.zeros(n, dtype="float32")
    for t in set(_terms(query)):
        df = ix["df"].get(t, 0)
        if not df:
            continue
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for i, d in enumerate(ix["docs"]):
            tf = d.get(t, 0)
            if tf:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * ix["lens"][i] / ix["avg"]))
    return scores


_cache: dict[str, Doc] = {}


def _dir(doc_id: str):
    return DATA_DIR / "docs" / doc_id


def new_id() -> str:
    return uuid.uuid4().hex[:10]


def save(doc_id: str, meta: dict, text: str, chunks: list[dict], vecs: np.ndarray) -> Doc:
    d = _dir(doc_id)
    d.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "id": doc_id, "created": time.time()}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (d / "text.txt").write_text(text, encoding="utf-8")
    (d / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(d / "vectors.npy", vecs)
    doc = Doc(meta, text, chunks, vecs)
    _cache[doc_id] = doc
    return doc


def load(doc_id: str) -> Doc | None:
    if doc_id in _cache:
        return _cache[doc_id]
    d = _dir(doc_id)
    if not (d / "meta.json").exists() or not doc_id.isalnum():
        return None
    doc = Doc(
        json.loads((d / "meta.json").read_text(encoding="utf-8")),
        (d / "text.txt").read_text(encoding="utf-8"),
        json.loads((d / "chunks.json").read_text(encoding="utf-8")),
        np.load(d / "vectors.npy"),
    )
    _cache[doc_id] = doc
    return doc


def update_meta(doc: Doc, **kw) -> None:
    doc.meta.update(kw)
    (_dir(doc.meta["id"]) / "meta.json").write_text(json.dumps(doc.meta, ensure_ascii=False), encoding="utf-8")


def search(doc: Doc, query_vec: np.ndarray, k: int, query_text: str = "") -> list[tuple[int, float]]:
    """Hybrid retrieval: fuse the vector ranking with a BM25 keyword ranking (reciprocal-rank fusion).

    Returns [(chunk_index, fused_score)] best first.
    """
    dense = doc.vecs @ query_vec
    ranks = {int(i): r for r, i in enumerate(np.argsort(-dense))}
    fused = {i: 1.0 / (60 + r) for i, r in ranks.items()}
    if query_text:
        lex = _bm25_scores(doc, query_text)
        for r, i in enumerate(np.argsort(-lex)):
            if lex[i] > 0:
                fused[int(i)] += 1.0 / (60 + r)
    best = sorted(fused.items(), key=lambda kv: -kv[1])[: min(k, len(fused))]
    return [(i, float(v)) for i, v in best]
