"""Thin client for the local Ollama server. Nothing here talks to the internet."""
import json
import re
from typing import Optional

import requests

from config import LLM_MODEL, NUM_CTX, OLLAMA_URL, REQUEST_TIMEOUT


class LLMError(RuntimeError):
    pass


def health() -> dict:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        available = LLM_MODEL in names or f"{LLM_MODEL}:latest" in names
        return {"online": True, "model": LLM_MODEL, "model_available": available, "installed": names}
    except Exception:
        return {"online": False, "model": LLM_MODEL, "model_available": False, "installed": []}


_THINK = re.compile(r"<think>.*?</think>", re.S)


def _extract_json(raw: str):
    """Parse JSON from a model reply, tolerating stray <think> blocks and code fences."""
    text = _THINK.sub("", raw or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    raise LLMError("The model did not return valid JSON.")


def chat_json(system: str, user: str, schema: dict, temperature: float = 0.4,
              max_tokens: int = 1400) -> dict:
    """Ask the model for output that must match `schema` (Ollama structured outputs)."""
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": False,          # Qwen3: skip the long reasoning phase, we want JSON fast
        "format": schema,
        "keep_alive": "30m",
        "options": {"temperature": temperature, "num_ctx": NUM_CTX, "num_predict": max_tokens},
    }
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=REQUEST_TIMEOUT)
        if r.status_code == 400 and "think" in r.text.lower():
            # Older Ollama builds don't know the `think` flag: drop it, use Qwen's /no_think switch.
            payload.pop("think")
            payload["messages"][1]["content"] += "\n/no_think"
            r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=REQUEST_TIMEOUT)
        if r.status_code == 404:
            raise LLMError(f"Model '{LLM_MODEL}' is not installed. Run: ollama pull {LLM_MODEL}")
        r.raise_for_status()
    except requests.ConnectionError:
        raise LLMError("Can’t reach Ollama. Start it with: ollama serve")
    except requests.Timeout:
        raise LLMError("The model took too long to answer. Try fewer questions per run.")
    except requests.HTTPError as e:
        raise LLMError(f"Ollama error: {e.response.text[:200]}")
    return _extract_json(r.json().get("message", {}).get("content", ""))


def embed(texts: list[str], model: str) -> Optional[list[list[float]]]:
    r = requests.post(f"{OLLAMA_URL}/api/embed", json={"model": model, "input": texts},
                      timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return r.json()["embeddings"]
