"""RAG question generation: retrieve study material per topic, then ask the local LLM
for structured questions (MCQ / short answer / descriptive) at the chosen difficulty."""
import random
import re
import uuid
from typing import Iterator

import numpy as np

from config import BATCH_SIZE, CONTEXT_CHARS, SHORT_DOC_CHARS, TOP_K
from embedder import embed_texts
from ollama_client import LLMError, chat_json
from vector_store import Doc, search

TYPES = ["mcq", "short", "descriptive"]
DIFFICULTIES = ["easy", "medium", "hard"]

MARKS = {
    "mcq": {"easy": 1, "medium": 1, "hard": 2},
    "short": {"easy": 2, "medium": 3, "hard": 4},
    "descriptive": {"easy": 5, "medium": 7, "hard": 10},
}

DIFFICULTY_GUIDE = {
    "easy": "Recall and understanding: definitions, facts, simple identification. One idea per question.",
    "medium": "Application and explanation: explain why/how, compare two things, apply a concept to a small example.",
    "hard": "Analysis and evaluation: multi-step reasoning, tricky scenarios, trade-offs, or combining several ideas. "
            "For MCQs make the wrong options plausible.",
}

TYPE_NAME = {"mcq": "multiple-choice questions", "short": "short-answer questions",
             "descriptive": "descriptive (long-answer) questions"}

TYPE_RULES = {
    "mcq": ("- Give exactly 4 options and exactly one correct option; the others must be plausible but clearly wrong.\n"
            "- Options are plain text without letters like 'A)'. Never use 'all of the above' or 'none of the above'.\n"
            "- correct_index is the 0-based position of the correct option.\n"
            "- explanation: say why the correct option is right and briefly why the others are not."),
    "short": ("- A good answer takes 2-4 sentences.\n"
              "- answer: a concise model answer.\n"
              "- explanation: the key points an examiner would look for."),
    "descriptive": ("- The question needs a detailed answer (explain, discuss, compare, evaluate).\n"
                    "- answer: a complete model answer of 5-8 sentences.\n"
                    "- explanation: a short marking scheme listing the main points."),
}

SYSTEM = ("You are an experienced university examiner. You write exam questions strictly from the study "
          "material you are given, never from outside knowledge. You reply with JSON only.")


def _schema(qtype: str) -> dict:
    q = {"question": {"type": "string"}, "explanation": {"type": "string"}}
    req = ["question", "explanation"]
    if qtype == "mcq":
        q["options"] = {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4}
        q["correct_index"] = {"type": "integer"}
        req += ["options", "correct_index"]
    else:
        q["answer"] = {"type": "string"}
        req += ["answer"]
    return {"type": "object",
            "properties": {"questions": {"type": "array", "items": {"type": "object", "properties": q, "required": req}}},
            "required": ["questions"]}


# ── Retrieval ───────────────────────────────────────────────

def build_context(doc: Doc, topic: str, subtopic: str | None, variant: int) -> tuple[str, list[int]]:
    """Return (context_text, source_pages). Short docs are sent whole; long ones use RAG."""
    if len(doc.text) <= SHORT_DOC_CHARS:
        return doc.text.strip(), sorted({c["page"] for c in doc.chunks})
    query = f"{topic}. {subtopic}" if subtopic else topic
    qvec, _ = embed_texts([query], backend=doc.meta.get("embed_backend"))
    hits = search(doc, qvec[0], TOP_K, query_text=query)
    # Different batches for the same topic read different slices, so questions vary.
    start = (variant * 2) % max(1, len(hits) - 3)
    ordered = hits[start:] + hits[:start]
    picked, used = [], 0
    for idx, _score in ordered:
        text = doc.chunks[idx]["text"]
        if used + len(text) > CONTEXT_CHARS and picked:
            break
        picked.append(idx)
        used += len(text)
    picked.sort()                                   # keep reading order
    text = "\n\n".join(doc.chunks[i]["text"] for i in picked)
    return text, sorted({doc.chunks[i]["page"] for i in picked})


# ── Validation ──────────────────────────────────────────────

def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", s.lower()))


def _similar(a: str, b: str) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) > 0.6


def _strip_letter(opt: str) -> str:
    return re.sub(r"^\s*(?:[A-Da-d][.)]|\([A-Da-d]\))\s+", "", str(opt)).strip()


def _normalise(raw: dict, qtype: str) -> dict | None:
    question = str(raw.get("question", "")).strip()
    explanation = str(raw.get("explanation", "")).strip()
    if len(question) < 12:
        return None
    if qtype == "mcq":
        options = [_strip_letter(o) for o in raw.get("options", []) if str(o).strip()]
        idx = raw.get("correct_index")
        if len(options) != 4 or len({o.lower() for o in options}) != 4 or not isinstance(idx, int) or not 0 <= idx < 4:
            return None
        correct = options[idx]
        random.shuffle(options)                      # models like to put the answer in the same slot
        return {"question": question, "options": options, "correct_index": options.index(correct),
                "answer": correct, "explanation": explanation}
    answer = str(raw.get("answer", "")).strip()
    if len(answer) < 8:
        return None
    return {"question": question, "options": None, "correct_index": None,
            "answer": answer, "explanation": explanation}


# ── Planning ────────────────────────────────────────────────

def plan_jobs(units: list[dict], counts: dict, difficulty: str) -> list[dict]:
    """Spread the requested counts over the chosen topics, one LLM call per (type, topic, <=BATCH_SIZE questions).

    With 'mixed' difficulty each call asks for a blend, so few calls are needed (calls are the slow part on CPU).
    """
    alloc: dict[tuple[str, int], list[str]] = {}
    n = 0
    for qtype in TYPES:
        for i in range(int(counts.get(qtype, 0))):
            d = DIFFICULTIES[n % 3] if difficulty == "mixed" else difficulty
            n += 1
            alloc.setdefault((qtype, i % len(units)), []).append(d)
    jobs = []
    for (qtype, ui), diffs in sorted(alloc.items(), key=lambda kv: (TYPES.index(kv[0][0]), kv[0][1])):
        diffs = sorted(diffs, key=DIFFICULTIES.index)
        for start in range(0, len(diffs), BATCH_SIZE):
            batch = diffs[start:start + BATCH_SIZE]
            jobs.append({"type": qtype, "unit": units[ui], "unit_index": ui, "difficulties": batch, "n": len(batch)})
    return jobs


# ── Generation ──────────────────────────────────────────────

def _difficulty_text(diffs: list[str]) -> str:
    if len(set(diffs)) == 1:
        return f"Difficulty: {diffs[0].upper()} - {DIFFICULTY_GUIDE[diffs[0]]}"
    lines = [f"  Question {i}: {d.upper()} - {DIFFICULTY_GUIDE[d]}" for i, d in enumerate(diffs, start=1)]
    return "Difficulty of each question, in order:\n" + "\n".join(lines)


def _generate_batch(doc: Doc, job: dict, variant: int, avoid: list[str]) -> tuple[list[dict], list[int]]:
    topic, sub = job["unit"]["topic"], job["unit"].get("subtopic")
    context, pages = build_context(doc, topic, sub, variant)
    focus = f'"{topic}"' + (f' (focus: "{sub}")' if sub else "")
    good: list[dict] = []
    for attempt in range(2):
        need = job["n"] - len(good)
        if need <= 0:
            break
        avoid_txt = ""
        known = avoid + [g["question"] for g in good]
        if known:
            avoid_txt = "- Do NOT repeat or rephrase these existing questions:\n" + "\n".join(f"  * {q}" for q in known[-8:]) + "\n"
        user = (
            f'STUDY MATERIAL:\n"""\n{context}\n"""\n\n'
            f"TASK: Write {need} {TYPE_NAME[job['type']]} about {focus}.\n"
            f"{_difficulty_text(job['difficulties'][len(good):])}\n"
            "Rules:\n"
            "- Use ONLY facts found in the study material above. If it does not cover something, do not ask about it.\n"
            "- Each question must test a different idea and make sense on its own "
            "(never write 'according to the text/passage/material').\n"
            f"{avoid_txt}{TYPE_RULES[job['type']]}"
        )
        data = chat_json(SYSTEM, user, _schema(job["type"]), temperature=0.5 if attempt == 0 else 0.8,
                         max_tokens=500 * need + 300)
        for raw in data.get("questions", []):
            q = _normalise(raw, job["type"])
            if q and not any(_similar(q["question"], k) for k in known):
                good.append(q)
                known.append(q["question"])
    return good[: job["n"]], pages


def generate_stream(doc: Doc, units: list[dict], counts: dict, difficulty: str) -> Iterator[dict]:
    jobs = plan_jobs(units, counts, difficulty)
    total_q = sum(j["n"] for j in jobs)
    yield {"event": "start", "batches": len(jobs), "questions": total_q}

    seen_by_unit: dict[int, list[str]] = {}
    variants: dict[int, int] = {}
    all_seen: list[str] = []
    produced = 0
    for step, job in enumerate(jobs, start=1):
        ui = job["unit_index"]
        variant = variants.get(ui, 0)
        variants[ui] = variant + 1
        try:
            items, pages = _generate_batch(doc, job, variant, seen_by_unit.get(ui, []))
        except LLMError as e:
            msg = str(e)
            yield {"event": "warning", "message": msg}
            if "Ollama" in msg or "installed" in msg:
                break
            yield {"event": "progress", "done": step, "total": len(jobs)}
            continue
        out = []
        for pos, q in enumerate(items):
            diff = job["difficulties"][min(pos, len(job["difficulties"]) - 1)]
            if any(_similar(q["question"], k) for k in all_seen):
                continue
            all_seen.append(q["question"])
            seen_by_unit.setdefault(ui, []).append(q["question"])
            out.append({
                "id": uuid.uuid4().hex[:8], "type": job["type"], "difficulty": diff,
                "topic": job["unit"]["topic"], "subtopic": job["unit"].get("subtopic"),
                "marks": MARKS[job["type"]][diff], "pages": pages, **q,
            })
        produced += len(out)
        if len(out) < job["n"]:
            yield {"event": "warning",
                   "message": f"Only {len(out)} of {job['n']} {job['type']} questions could be made for “{job['unit']['topic']}”."}
        if out:
            yield {"event": "questions", "items": out}
        yield {"event": "progress", "done": step, "total": len(jobs)}
    yield {"event": "done", "produced": produced}
