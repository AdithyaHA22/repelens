import json
from types import SimpleNamespace

from langchain_core.tools import tool

from repolens.agent import UNSURE, build_agent


class FakeLLM:
    """Scripted chat model: replies are picked by prompt keyword."""
    def __init__(self, sufficient_after: int, supported: bool = True):
        self.searches, self.sufficient_after, self.supported = 0, sufficient_after, supported

    def bind_tools(self, tools):
        return self

    def invoke(self, prompt):
        r = lambda c, calls=None: SimpleNamespace(content=c, tool_calls=calls or [])
        if "extra search queries" in prompt or "new search queries" in prompt:
            return r(json.dumps({"queries": ["q"]}))
        if "Call tools now" in prompt:
            self.searches += 1
            return r("", [{"name": "search_docs", "args": {"query": "q", "n": self.searches}}])
        if "enough to answer" in prompt:
            return r(json.dumps({"sufficient": self.searches >= self.sufficient_after, "missing": "x"}))
        if "Answer the question" in prompt:
            return r("Use lifespan [1].")
        return r(json.dumps({"supported": self.supported, "reason": "" if self.supported else "claim [1] not in evidence"}))


@tool
def search_docs(query: str, n: int = 0) -> list[dict]:
    """fake"""
    return [{"id": n, "source": "s", "title": "t", "url": "u", "text": "lifespan docs"}]


def run(llm):
    return build_agent("x/y", llm, tools=[search_docs], rerank_fn=lambda q, hits, k: hits[:k])("how do I run startup code?")


def test_rewrites_until_sufficient_then_answers():
    out = run(FakeLLM(sufficient_after=2))
    assert out["verified"] and out["answer"] == "Use lifespan [1]."
    assert out["retries"] == 1 and len(out["pool"]) == 2


def test_gives_up_when_never_sufficient():
    out = run(FakeLLM(sufficient_after=99))
    assert out["answer"] == UNSURE and out["retries"] == 2


def test_unsupported_answer_is_replaced_and_the_draft_and_reason_are_kept():
    out = run(FakeLLM(sufficient_after=1, supported=False))
    assert out["answer"] == UNSURE and out["rejected_draft"] == "Use lifespan [1]." and out["verify_reason"] == "claim [1] not in evidence"
    assert "claim [1] not in evidence" in out["trace"][-1]


def test_accepted_answer_has_no_rejected_draft():
    out = run(FakeLLM(sufficient_after=1))
    assert out["rejected_draft"] is None and out["verified"]


def test_bad_json_is_retried_once():
    from repolens.agent import _json_call
    replies = iter(["not json", '{"ok": true}'])
    model = SimpleNamespace(invoke=lambda p: SimpleNamespace(content=next(replies), tool_calls=[]))
    assert _json_call(model, "x") == {"ok": True}


def test_original_question_is_always_the_first_query():
    out = run(FakeLLM(sufficient_after=1))
    assert out["queries"][0] == "how do I run startup code?"


def test_evidence_is_capped_to_top_chunks():
    from repolens.config import TOP_EVIDENCE
    out = run(FakeLLM(sufficient_after=3))
    assert len(out["evidence"]) <= TOP_EVIDENCE and len(out["pool"]) == 3


def test_every_step_is_timed_in_the_trace():
    import re
    out = run(FakeLLM(sufficient_after=1))
    steps = ["plan", "evidence", "grade", "draft", "verify"]
    for step in steps:
        line = next(t for t in out["trace"] if t.startswith(step))
        assert re.search(r"\[\d+\.\ds\]$", line), line
    assert re.search(r"tool-choice LLM \d+\.\ds, search \d+\.\ds, rerank \d+\.\ds", next(t for t in out["trace"] if t.startswith("evidence")))
    assert out["trace"][0].startswith("plan:") and out["verified"]


def test_adjacent_chunks_from_one_doc_are_merged_in_document_order():
    from repolens.agent import merge_adjacent
    ev = [{"id": "7", "source": "a.md", "title": "B", "text": "second", "score": 0.9},
          {"id": "20", "source": "a.md", "title": "far", "text": "elsewhere", "score": 0.8},
          {"id": "6", "source": "a.md", "title": "A", "text": "first", "score": 0.5},
          {"id": "8", "source": "b.md", "title": "other doc", "text": "x", "score": 0.4}]  # id 8 but a different source: not merged
    out = merge_adjacent(ev)
    assert [e["id"] for e in out] == ["7", "20", "8"]  # best chunk keeps its slot
    assert out[0]["text"] == "first\n\nsecond" and out[0]["title"] == "A / B" and out[0]["score"] == 0.9 and out[0]["merged"] == ["6", "7"]
    assert merge_adjacent([{"id": "x", "source": "s", "title": "t", "text": "t"}] * 2)[0]["text"] == "t"  # non-numeric ids pass through
