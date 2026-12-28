"""Two-stage retrieval over one Chroma collection:
1. metadata filter (kind, path, not flagged as suspicious),
2. semantic (dense) search inside the filtered set, then a cross-encoder rerank of the top hits.
A BM25 keyword stage (narrowing + RRF fusion) used to sit before this; it never beat plain dense search in the evals and was removed."""
from functools import lru_cache

import chromadb

from .config import RERANK_POOL, repo_dir, slug
from .embed import embed_query
from .rerank import rerank


def collection(repo: str, create: bool = False):
    client = chromadb.PersistentClient(path=str(repo_dir(repo) / "chroma"))
    name = slug(repo)[:512]
    if create:
        return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    return client.get_collection(name)


class Index:
    def __init__(self, repo: str):
        self.col = collection(repo)
        got = self.col.get(include=["documents", "metadatas"])
        self.ids, self.docs, self.metas = got["ids"], got["documents"], got["metadatas"]
        self.pos = {i: n for n, i in enumerate(self.ids)}

    def _hit(self, i: str) -> dict:
        return self.metas[self.pos[i]] | {"id": i, "text": self.docs[self.pos[i]]}

    def candidates(self, kind: str | None, path_contains: str | None) -> list[str]:
        """Stage 1: metadata filter."""
        # chunks flagged at ingest as injection-like never reach the model (old indexes have no flag -> .get)
        by_kind = [n for n, m in enumerate(self.metas) if (not kind or m["kind"] == kind) and not m.get("suspicious")]
        allowed = [n for n in by_kind if not path_contains or path_contains.lower() in self.metas[n]["source"].lower()]
        return [self.ids[n] for n in (allowed or by_kind)]  # a path filter that matches nothing (the LLM guessed a bad one) is ignored

    def search(self, query: str, k: int = 5, kind: str | None = None, path_contains: str | None = None,
               use_rerank: bool = True) -> list[dict]:
        """use_rerank=False skips the cross-encoder (for the dense-only ablation)."""
        cands = self.candidates(kind, path_contains)
        if not cands:
            return []
        dense = self.col.query(query_embeddings=[embed_query(query)], n_results=min(RERANK_POOL, len(cands)), ids=cands)["ids"][0]
        pool = [self._hit(i) for i in dense]
        return rerank(query, pool, k) if use_rerank else pool[:k]


@lru_cache(maxsize=4)
def get_index(repo: str) -> Index:
    return Index(repo)
