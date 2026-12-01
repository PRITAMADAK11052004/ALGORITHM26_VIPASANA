"""Viposana – offline AI question generator (FastAPI + Ollama + RAG)."""
import json
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import ollama_client
import vector_store
from chunker import chunk_pages
from config import MAX_PER_TYPE, MAX_UPLOAD_MB
from embedder import embed_texts
from extractor import ExtractError, extract_pages
from ollama_client import LLMError
from questions import generate_stream
from topics import extract_topics

app = FastAPI(title="Viposana – AI Question Generator")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    return ollama_client.health()


@app.post("/api/documents")
def upload_document(
    file: Optional[UploadFile] = File(None),
    text: str = Form(""),
    title: str = Form(""),
):
    """Accept a file (PDF/DOCX/TXT) or pasted text, chunk it and index it for retrieval."""
    warnings: list[str] = []
    try:
        if file is not None and file.filename:
            data = file.file.read()
            if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
                raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
            pages, warnings = extract_pages(data, file.filename)
            name = file.filename
        elif text.strip():
            pages, name = [text.strip()], "Pasted text"
        else:
            raise HTTPException(400, "Upload a file or paste some text.")
    except ExtractError as e:
        raise HTTPException(400, str(e))

    full_text = "\n\n".join(p for p in pages if p)
    if len(full_text.strip()) < 30:
        raise HTTPException(400, "There is not enough readable text in this material.")

    chunks = chunk_pages(pages)
    vecs, backend = embed_texts([c["text"] for c in chunks])
    doc_id = vector_store.new_id()
    clean_title = title.strip() or (Path(name).stem if name != "Pasted text" else "Study material")
    vector_store.save(doc_id, {"title": clean_title, "source": name, "pages": len(pages),
                               "chars": len(full_text), "chunks": len(chunks),
                               "embed_backend": backend, "topics": None},
                      full_text, chunks, vecs)
    return {"doc_id": doc_id, "title": clean_title, "source": name, "pages": len(pages),
            "chars": len(full_text), "chunks": len(chunks), "embed_backend": backend, "warnings": warnings}


@app.post("/api/documents/{doc_id}/topics")
def detect_topics(doc_id: str):
    doc = vector_store.load(doc_id)
    if not doc:
        raise HTTPException(404, "Material not found. Upload it again.")
    try:
        topics = extract_topics(doc)
    except LLMError as e:
        raise HTTPException(503, str(e))
    vector_store.update_meta(doc, topics=topics)
    return {"topics": topics}


class Unit(BaseModel):
    topic: str = Field(min_length=1, max_length=120)
    subtopic: Optional[str] = Field(default=None, max_length=120)


class GenerateRequest(BaseModel):
    doc_id: str
    units: list[Unit] = Field(min_length=1, max_length=60)
    counts: dict[str, int]
    difficulty: Literal["easy", "medium", "hard", "mixed"] = "mixed"


@app.post("/api/generate")
def generate(req: GenerateRequest):
    doc = vector_store.load(req.doc_id)
    if not doc:
        raise HTTPException(404, "Material not found. Upload it again.")
    counts = {k: max(0, min(MAX_PER_TYPE, int(req.counts.get(k, 0)))) for k in ("mcq", "short", "descriptive")}
    if sum(counts.values()) == 0:
        raise HTTPException(400, "Choose at least one question.")
    units = [u.model_dump() for u in req.units]

    def stream():
        try:
            for ev in generate_stream(doc, units, counts, req.difficulty):
                yield json.dumps(ev, ensure_ascii=False) + "\n"
        except Exception as e:  # noqa: BLE001
            yield json.dumps({"event": "error", "message": f"Unexpected error: {e}"}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
