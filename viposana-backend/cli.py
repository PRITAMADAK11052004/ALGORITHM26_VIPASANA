"""Command-line test of the whole pipeline (no API server or frontend needed).

    python cli.py samples/operating_systems_notes.txt --mcq 4 --short 2 --descriptive 1 --difficulty mixed
"""
import argparse
from pathlib import Path

import vector_store
from chunker import chunk_pages
from embedder import embed_texts
from extractor import extract_pages
from questions import generate_stream
from topics import extract_topics

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--mcq", type=int, default=3)
ap.add_argument("--short", type=int, default=2)
ap.add_argument("--descriptive", type=int, default=1)
ap.add_argument("--difficulty", default="mixed", choices=["easy", "medium", "hard", "mixed"])
ap.add_argument("--topics", help="comma-separated topic names to use (default: all detected)")
a = ap.parse_args()

pages, warns = extract_pages(Path(a.file).read_bytes(), a.file)
text = "\n\n".join(p for p in pages if p)
chunks = chunk_pages(pages)
vecs, backend = embed_texts([c["text"] for c in chunks])
doc = vector_store.save(vector_store.new_id(), {"title": Path(a.file).stem, "embed_backend": backend}, text, chunks, vecs)
print(f"Indexed {len(chunks)} chunks (embeddings: {backend}) {warns or ''}")

print("Finding topics...")
topics = extract_topics(doc)
want = {t.strip().lower() for t in a.topics.split(",")} if a.topics else None
units = [{"topic": t["name"], "subtopic": s} for t in topics if not want or t["name"].lower() in want
         for s in (t["subtopics"] or [None])]
for t in topics:
    print(f"  - {t['name']}: {', '.join(t['subtopics'])}")

n = 0
for ev in generate_stream(doc, units, {"mcq": a.mcq, "short": a.short, "descriptive": a.descriptive}, a.difficulty):
    if ev["event"] == "questions":
        for q in ev["items"]:
            n += 1
            print(f"\nQ{n} [{q['type']}, {q['difficulty']}, {q['marks']} marks] {q['topic']}\n{q['question']}")
            for i, o in enumerate(q["options"] or []):
                print(f"   {'ABCD'[i]}. {o}")
            print(f"   Answer: {q['answer']}\n   Why: {q['explanation']}")
    elif ev["event"] == "warning":
        print("  ! " + ev["message"])
