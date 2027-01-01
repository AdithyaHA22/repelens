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


def test_metadata_filter_and_bad_path_filter(ix):
    assert ix.candidates(None, None) == ["0", "1", "2"]
    assert ix.candidates("issue", None) == ["2"]  # kind filter
    assert ix.candidates(None, "advanced") == ["1"]  # path filter
    assert ix.candidates(None, "nonexistent") == ["0", "1", "2"]  # a path filter that matches nothing is ignored


def test_search_is_dense_only_and_skips_flagged_chunks(ix):
    assert [h["id"] for h in ix.search("zzz unknown", k=2, kind="docs")][0] == "0"  # nearest by vector, no keyword needed
    ix.metas[0]["suspicious"] = True
    assert "0" not in [h["id"] for h in ix.search("zzz unknown", k=3)]


def test_grader_cases_only_differ_by_the_gold_doc(ix, monkeypatch):
    from repolens import evals
    monkeypatch.setattr(evals, "embed_query", lambda q: [1.0, 0.0])
    monkeypatch.setattr(evals, "rerank", lambda q, hits, k: hits[:k])
    cases = evals._grader_cases(ix, "startup?", "docs/tutorial/a.md")
    assert {arm: [e["source"] for e in ev] for arm, ev in cases.items()} == {
        "normal": ["docs/tutorial/a.md", "docs/advanced/b.md"], "gold_removed": ["docs/advanced/b.md"]}


def test_ask_logs_only_needed_sources_without_url(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "LOG_DIR", tmp_path)
    agent = lambda q, cfg=None: {"answer": "a", "verified": True, "trace": ["t"],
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
    agent = lambda q, cfg=None: {"answer": "line one\nline two", "verified": True, "trace": ["plan: a"],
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
