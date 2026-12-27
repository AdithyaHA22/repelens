"""Three-stage retrieval over one Chroma collection:
1. metadata filter + keyword (BM25) match narrows the candidate set,
2. semantic (dense) search inside the candidates, fused with BM25 rank via RRF,
3. cross-encoder rerank of the fused top hits.
Chroma's native sparse index is cloud-only (see docs/architecture.md), so BM25 is a sidecar."""
import re
from functools import lru_cache

import chromadb
from rank_bm25 import BM25Okapi

from .config import KEYWORD_CANDIDATES, RERANK_POOL, repo_dir, slug
from .embed import embed_query
from .rerank import rerank

STOP = set("a an and are as at be by can do does for from how i in is it of on or the to what when where which why with you my your".split())
MIN_KEYWORD_HITS = 10  # fewer keyword matches than this -> don't narrow, search the whole filtered set semantically


def _tok(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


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
        self.bm25 = BM25Okapi([_tok(m["title"] + " " + d) for m, d in zip(self.metas, self.docs)])

    def _hit(self, i: str) -> dict:
        return self.metas[self.pos[i]] | {"id": i, "text": self.docs[self.pos[i]]}

    def candidates(self, query: str, kind: str | None, path_contains: str | None, keywords: bool = True) -> list[str]:
        """Stage 1: metadata filter, then keyword match. Falls back to the whole filtered set if keywords are too sparse."""
        # chunks flagged at ingest as injection-like never reach the model (old indexes have no flag -> .get)
        by_kind = [n for n, m in enumerate(self.metas) if (not kind or m["kind"] == kind) and not m.get("suspicious")]
        allowed = [n for n in by_kind if not path_contains or path_contains.lower() in self.metas[n]["source"].lower()]
        allowed = allowed or by_kind  # a path filter that matches nothing (the LLM guessed a bad one) is ignored
        words = [w for w in _tok(query) if w not in STOP]
        scores = self.bm25.get_scores(words) if words and keywords else None
        if scores is not None:
            hit = sorted((n for n in allowed if scores[n] > 0), key=lambda n: -scores[n])
            if len(hit) >= MIN_KEYWORD_HITS:
                return [self.ids[n] for n in hit[:KEYWORD_CANDIDATES]]
        return [self.ids[n] for n in allowed]

    def search(self, query: str, k: int = 5, kind: str | None = None, path_contains: str | None = None,
               keywords: bool = True, use_rerank: bool = True) -> list[dict]:
        """keywords=False -> pure dense search (no keyword narrowing, no BM25 fusion); use_rerank=False skips stage 3. Both for ablations."""
        cands = self.candidates(query, kind, path_contains, keywords)
        if not cands:
            return []
        dense = self.col.query(query_embeddings=[embed_query(query)], n_results=min(50, len(cands)), ids=cands)["ids"][0]
        words = [w for w in _tok(query) if w not in STOP]
        bm = self.bm25.get_scores(words) if words and keywords else [0] * len(self.ids)
        sparse = sorted(cands, key=lambda i: -bm[self.pos[i]])[:50] if keywords else []
        fused: dict[str, float] = {}
        for ranking in (dense, sparse):
            for r, i in enumerate(ranking):
                fused[i] = fused.get(i, 0) + 1 / (60 + r)
        pool = [self._hit(i) for i in sorted(fused, key=fused.get, reverse=True)[:RERANK_POOL]]
        return rerank(query, pool, k) if use_rerank else pool[:k]


@lru_cache(maxsize=4)
def get_index(repo: str) -> Index:
    return Index(repo)
