"""Local LLM client (Ollama). No API key, no cloud. Falls back gracefully."""
import json, urllib.request, urllib.error
from .config import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_EMBED_MODEL, USE_OLLAMA

def ollama_available(timeout=2.0):
    if USE_OLLAMA == "off":
        return False
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False

def generate(prompt, model=None, timeout=300):
    """Return text or None if Ollama is unreachable (caller uses fallback)."""
    if not ollama_available():
        return None
    payload = json.dumps({"model": model or OLLAMA_MODEL, "prompt": prompt,
                          "stream": False, "options": {"temperature": 0.1}}).encode()
    req = urllib.request.Request(OLLAMA_URL + "/api/generate", data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()).get("response", "").strip() or None
    except Exception:
        return None

def embed(texts, timeout=120):
    """Dense embeddings via nomic-embed-text. Returns list[list[float]] or None."""
    if not ollama_available():
        return None
    out = []
    try:
        for t in texts:
            payload = json.dumps({"model": OLLAMA_EMBED_MODEL, "prompt": t}).encode()
            req = urllib.request.Request(OLLAMA_URL + "/api/embeddings", data=payload,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out.append(json.loads(r.read())["embedding"])
        return out
    except Exception:
        return None
