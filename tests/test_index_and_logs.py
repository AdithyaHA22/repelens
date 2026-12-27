import json

import chromadb
import pytest

import repolens.index as index_mod
from repolens import config, run


@pytest.fixture
def ix(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(index_mod, "repo_dir", lambda repo: tmp_path / "r")
    monkeypatch.setattr(index_mod, "embed_query", lambda q: [1.0, 0.0])
    monkeypatch.setattr(index_mod, "rerank", lambda q, hits, k: hits[:k])
    col = index_mod.collection("o/r", create=True)
    docs = [("docs", "docs/tutorial/a.md", "startup events", "lifespan startup shutdown code"),
            ("docs", "docs/advanced/b.md", "cors", "cors middleware origins"),
            ("issue", "#7", "crash", "lifespan crash bug")]
    col.add(ids=["0", "1", "2"], embeddings=[[1, 0], [0, 1], [1, 0]], documents=[d[3] for d in docs],
            metadatas=[{"kind": k, "source": s, "title": t, "url": "u"} for k, s, t, _ in docs])
    return index_mod.Index("o/r")


def test_keyword_stage_runs_first_and_respects_metadata(ix, monkeypatch):
    monkeypatch.setattr(index_mod, "MIN_KEYWORD_HITS", 1)
    assert ix.candidates("lifespan startup", None, None) == ["0", "2"]  # keyword narrowing
    assert ix.candidates("lifespan", "issue", None) == ["2"]  # kind filter
    assert ix.candidates("lifespan", None, "advanced") == ["1"]  # path filter; no keyword match inside it -> whole filtered set
    assert set(ix.candidates("lifespan", None, "nonexistent")) == {"0", "2"}  # bad path filter is ignored, keyword stage still narrows


def test_sparse_keywords_fall_back_to_semantic_over_filtered_set(ix):
    assert set(ix.candidates("lifespan", None, None)) == {"0", "1", "2"}  # < MIN_KEYWORD_HITS matches -> don't narrow
    assert [h["id"] for h in ix.search("zzz unknown", k=2, kind="docs")][0] == "0"


def test_ask_logs_only_needed_sources_without_url(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "LOG_DIR", tmp_path)
    agent = lambda q, cfg=None: {"answer": "a", "verified": True, "trace": ["t"], "retries": 1,
                                 "pool": [{"id": "1"}, {"id": "2"}, {"id": "3"}],  # retrieved, but only 1 and 3 reached the model
                                 "evidence": [{"id": "3", "source": "s3", "title": "t3", "url": "u3", "text": "x", "score": 0.912345},
                                              {"id": "1", "source": "s1", "title": "t1", "url": "u1", "text": "x", "score": 0.4}]}
    out = run.ask("o/r", "why?", agent)
    rec = json.loads((tmp_path / "queries.jsonl").read_text().splitlines()[0])
    assert rec["question"] == "why?" and rec["duration_s"] >= 0 and "total_tokens" in rec["tokens"]
    assert rec["sources"] == [{"id": "3", "source": "s3", "title": "t3", "score": 0.912},
                              {"id": "1", "source": "s1", "title": "t1", "score": 0.4}]
    assert "retrieved" not in rec and "url" not in json.dumps(rec) and out["log"] == rec


def test_log_is_strict_jsonl_one_record_per_line(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "LOG_DIR", tmp_path)
    agent = lambda q, cfg=None: {"answer": "line one\nline two", "verified": True, "trace": ["plan: a"], "retries": 0,
                                 "pool": [], "evidence": [{"id": "1", "source": "s", "title": "t", "score": 0.5}]}
    run.ask("o/r", "first?", agent)
    run.ask("o/r", "second?", agent)
    lines = (tmp_path / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and [json.loads(l)["question"] for l in lines] == ["first?", "second?"]  # a newline in the answer must not split a record
    assert [r["answer"] for r in run.read_log()] == ["line one\nline two"] * 2
    assert not (tmp_path / "queries.log").exists()


def test_cost_is_unknown_for_openai_without_prices(monkeypatch):
    t = {"input_tokens": 1_000_000, "output_tokens": 500_000, "total_tokens": 1_500_000}
    monkeypatch.setattr(run, "PRICE_IN", None); monkeypatch.setattr(run, "PRICE_OUT", None)
    monkeypatch.setattr(run, "PROVIDER", "openai")
    assert run._cost(t) is None
    monkeypatch.setattr(run, "PROVIDER", "ollama")
    assert run._cost(t) == 0.0
    monkeypatch.setattr(run, "PRICE_IN", "2"); monkeypatch.setattr(run, "PRICE_OUT", "4")
    assert run._cost(t) == 4.0  # 1M*2 + 0.5M*4 per 1M
