"""A stand-in for Ollama used only to test the pipeline without a GPU/model.
Run:  uvicorn tests.fake_ollama:app --port 11434   (from the backend folder)
"""
import json
import re

from fastapi import FastAPI, Request

app = FastAPI()


@app.get("/api/tags")
def tags():
    return {"models": [{"name": "qwen3:4b"}]}


@app.post("/api/chat")
async def chat(req: Request):
    body = await req.json()
    user = body["messages"][-1]["content"]
    props = body["format"]["properties"]
    if "topics" in props:
        return {"message": {"content": json.dumps({"topics": [
            {"name": "Process Management", "subtopics": ["Process states", "CPU scheduling"]},
            {"name": "Memory Management", "subtopics": ["Paging", "Page replacement"]}]})}}
    n = int(re.search(r"Write (\d+)", user).group(1))
    topic = re.search(r'about "([^"]+)"', user).group(1)
    ctx = re.search(r'"""\n(.*?)\n"""', user, re.S).group(1)[:60].replace("\n", " ")
    qprops = props["questions"]["items"]["properties"]
    qs = []
    existing = len(re.findall(r"\* ", user))
    for i in range(n):
        pool = ["Define {t} and state its main purpose.", "Why is a bounded resource important when working with {t}?",
                "Compare two approaches used in {t} and name one drawback of each.",
                "Which statement about {t} is correct according to the notes?",
                "Describe a worked scenario where {t} causes a measurable slowdown.",
                "List the steps the kernel performs when handling {t}.",
                "What problem does {t} solve that earlier designs could not?",
                "Evaluate the trade-offs between speed and fairness in {t}.",
                "Give an example showing how {t} avoids wasted effort."]
        base = pool[(existing + i * 4 + len(topic)) % len(pool)].format(t=topic)
        if "options" in qprops:
            qs.append({"question": base, "options": ["Alpha", "Beta", "Gamma", "Delta"], "correct_index": 2,
                       "explanation": f"Gamma is right. Context starts: {ctx}"})
        else:
            qs.append({"question": base, "answer": "A model answer long enough to pass validation.",
                       "explanation": "Key points go here."})
    return {"message": {"content": json.dumps({"questions": qs})}}
