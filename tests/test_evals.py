import json

from repolens import evals
from repolens.agent import UNSURE


def _write(d, name, rows):
    (d / "results").mkdir(parents=True, exist_ok=True)
    (d / "results" / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_rank_and_report_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(evals, "EVAL_DIR", tmp_path / "eval")
    d = evals._dir("o/r")
    assert evals._rank(["x", "gold"], "gold") == 2 and evals._rank(["x"], "gold") is None and evals._rank(["x"], None) is None
    _write(d, "rerank", [
        {"id": "a0", "answerable": True, "gold": "g", "rank": 1, "seconds": 1.0},
        {"id": "a1", "answerable": True, "gold": "g", "rank": 4, "seconds": 1.0},
        {"id": "a2", "answerable": True, "gold": "g", "rank": None, "seconds": 1.0}])
    _write(d, "agent", [
        {"id": "a0", "answerable": True, "gold": "g", "rank": 1, "answer": "ok", "correct": True, "verified": True, "tokens": 100,
         "seconds": 10.0, "pool_sources": ["g"], "first_tool": "search_docs"},
        {"id": "a1", "answerable": True, "gold": "g", "rank": None, "answer": UNSURE, "correct": False, "verified": False, "tokens": 300,
         "seconds": 20.0, "pool_sources": ["z"], "first_tool": "search_docs"},
        {"id": "u0", "answerable": False, "gold": None, "rank": None, "answer": UNSURE, "verified": False, "tokens": 200,
         "seconds": 30.0, "pool_sources": [], "first_tool": "search_docs"}])
    text = evals.report("o/r")
    rerank_row = next(l for l in text.splitlines() if l.startswith("| rerank"))
    assert "67% (2/3)" in rerank_row and "0.42" in rerank_row  # hit@6 and MRR=(1+0.25+0)/3
    agent_row = next(l for l in text.splitlines() if l.startswith("| agent"))
    assert "50% (1/2)" in agent_row  # answer correct
    assert "100% (1/1)" in agent_row  # refuses the unanswerable question
    assert "gold doc in retrieved pool 50% (1/2)" in text


def test_ragas_summary_skips_nan_and_missing_scores():
    from repolens.ragas_eval import summarize
    rows = [{"faithfulness": 1.0, "answer_relevancy": float("nan")}, {"faithfulness": 0.5, "answer_relevancy": None}]
    s = summarize(rows)
    assert s["faithfulness"] == (0.75, 2) and s["answer_relevancy"] == (None, 0)


def test_grader_summary_ignores_normal_cases_where_the_gold_doc_was_not_retrieved():
    row = lambda arm, got, ok: {"arm": arm, "gold_retrieved": got, "sufficient": ok, "invalid": False}
    s = evals.grader_summary([row("normal", True, True), row("normal", True, False), row("normal", False, False),
                              row("gold_removed", False, True), row("gold_removed", False, False), row("gold_removed", False, False)])
    assert "wrongly rejected: 50% (1/2)" in s and "33% (1/3)" in s and "invalid JSON replies: 0" in s
