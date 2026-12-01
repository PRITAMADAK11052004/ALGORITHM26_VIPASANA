"""Find topics and sub-topics in a syllabus or study material."""
import re

from ollama_client import LLMError, chat_json
from vector_store import Doc

WINDOW_CHARS = 5000
MAX_WINDOWS = 8
MAX_TOPICS = 14
MAX_SUBTOPICS = 8

SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "subtopics": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "subtopics"],
            },
        }
    },
    "required": ["topics"],
}

SYSTEM = ("You analyse course syllabi and study notes. You list the main topics and their sub-topics "
          "exactly as the material presents them. You reply with JSON only.")


def _windows(text: str) -> list[str]:
    paras = [p for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    wins, cur = [], ""
    for p in paras:
        if len(cur) + len(p) > WINDOW_CHARS and cur:
            wins.append(cur)
            cur = ""
        cur += p.strip() + "\n"
    if cur.strip():
        wins.append(cur)
    if len(wins) > MAX_WINDOWS:                     # sample evenly across the document
        step = len(wins) / MAX_WINDOWS
        wins = [wins[int(i * step)] for i in range(MAX_WINDOWS)]
    return wins


def _clean(name: str) -> str:
    name = re.sub(r"^\s*(?:unit|module|chapter|topic|section)?\s*[\dIVXivx]+[.):\-–]\s*", "", name.strip(), flags=re.I)
    return re.sub(r"\s+", " ", name).strip(" .:-–")[:80]


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _merge(batches: list[list[dict]]) -> list[dict]:
    merged: dict[str, dict] = {}
    for batch in batches:
        for t in batch:
            name = _clean(t.get("name", ""))
            if len(name) < 3:
                continue
            entry = merged.setdefault(_key(name), {"name": name, "subtopics": []})
            seen = {_key(s) for s in entry["subtopics"]}
            for s in t.get("subtopics", []) or []:
                s = _clean(s)
                if len(s) >= 3 and _key(s) not in seen and _key(s) != _key(name):
                    entry["subtopics"].append(s)
                    seen.add(_key(s))
    out = list(merged.values())[:MAX_TOPICS]
    for t in out:
        t["subtopics"] = t["subtopics"][:MAX_SUBTOPICS]
    return out


def heuristic_topics(text: str) -> list[dict]:
    """Regex fallback for well-structured syllabi (Unit 1: ..., 1. ..., 1.1 ...)."""
    topics: list[dict] = []
    for raw in text.splitlines():
        line = raw.strip(" \t•*-·")
        if not line or len(line) > 90:
            continue
        m_top = re.match(r"^(?:unit|module|chapter|topic|section)\s*[\dIVX]+\s*[:.\-–]?\s*(.+)$", line, re.I) \
            or re.match(r"^\d+[.)]\s+(.+)$", line)
        m_sub = re.match(r"^\d+\.\d+(?:\.\d+)*[.)]?\s+(.+)$", line)
        if m_sub and topics:
            topics[-1]["subtopics"].append(m_sub.group(1))
        elif m_top:
            topics.append({"name": m_top.group(1), "subtopics": []})
    return _merge([topics])


def extract_topics(doc: Doc) -> list[dict]:
    wins = _windows(doc.text)
    batches: list[list[dict]] = []
    errors: list[str] = []
    for i, win in enumerate(wins, start=1):
        part = f" (excerpt {i} of {len(wins)})" if len(wins) > 1 else ""
        user = (
            f"Here is a syllabus or study material{part}:\n\"\"\"\n{win}\n\"\"\"\n\n"
            "List its main topics, each with its sub-topics.\n"
            "Rules:\n"
            "- Use the wording of the material. Keep each name short (2-6 words).\n"
            f"- At most {MAX_TOPICS if len(wins) == 1 else 6} topics and {MAX_SUBTOPICS} sub-topics per topic.\n"
            "- A topic with no clear sub-topics gets an empty list.\n"
            "- Ignore exam dates, marks, grading policy, book lists and instructions.\n"
            "- Never invent topics that are not in the text."
        )
        try:
            data = chat_json(SYSTEM, user, SCHEMA, temperature=0.2, max_tokens=900)
            batches.append(data.get("topics", []))
        except LLMError as e:
            errors.append(str(e))
            if "Ollama" in str(e) or "installed" in str(e):
                raise                     # server is down / model missing: no point continuing
    topics = _merge(batches)
    if not topics:
        topics = heuristic_topics(doc.text)
    if not topics:
        raise LLMError(errors[0] if errors else "No topics found. Add topics manually.")
    return topics
