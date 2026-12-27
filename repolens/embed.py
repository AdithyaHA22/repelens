"""Embeddings via a local Ollama server."""
import httpx

from .config import EMBED_MODEL, OLLAMA_KEEP_ALIVE, OLLAMA_URL, QUERY_INSTRUCT


def _embed(texts: list[str]) -> list[list[float]]:
    r = httpx.post(f"{OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": texts, "keep_alive": OLLAMA_KEEP_ALIVE}, timeout=300)
    r.raise_for_status()
    return r.json()["embeddings"]


def embed_docs(texts: list[str], batch: int = 32) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), batch):
        out += _embed(texts[i:i + batch])
    return out


def embed_query(q: str) -> list[float]:
    return _embed([f"Instruct: {QUERY_INSTRUCT}\nQuery:{q}"])[0]
