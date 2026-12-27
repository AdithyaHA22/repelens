"""Cross-encoder reranker (local, CPU)."""
from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from .config import MODEL_CACHE, RERANK_MODEL


@lru_cache(maxsize=1)
def _model() -> TextCrossEncoder:
    return TextCrossEncoder(RERANK_MODEL, cache_dir=str(MODEL_CACHE))


def rerank(query: str, hits: list[dict], k: int) -> list[dict]:
    """Rescore hits against the query; returns the top k with a `score` field, best first."""
    if not hits:
        return []
    scores = list(_model().rerank(query, [f"{h['title']}\n{h['text']}" for h in hits]))
    return sorted((h | {"score": float(s)} for h, s in zip(hits, scores)), key=lambda h: -h["score"])[:k]
