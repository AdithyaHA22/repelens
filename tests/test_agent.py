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
    return build_agent("x/y", llm, tools=[search_docs], rerank_fn=lambda q, hits, k: hits[:k])("how do I fix a startup error?")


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
    assert out["queries"][0] == "how do I fix a startup error?"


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


def test_grade_and_draft_run_at_the_same_time_and_a_draft_for_insufficient_evidence_is_discarded():
    import threading

    class Meet(FakeLLM):
        """The grade call and the draft call each wait for the other: sequential execution would time out and raise."""
        barrier = threading.Barrier(2, timeout=5)

        def invoke(self, prompt):
            if "enough to answer" in prompt or "Answer the question" in prompt:
                Meet.barrier.wait()
            return super().invoke(prompt)

    out = run(Meet(sufficient_after=1))
    assert out["verified"] and out["answer"] == "Use lifespan [1]."
    assert any(t.startswith("draft: kept, ran in parallel") for t in out["trace"])

    out = run(FakeLLM(sufficient_after=2))  # first round insufficient: its speculative draft is thrown away
    assert [t.split(",")[0] for t in out["trace"] if t.startswith("draft:")] == ["draft: discarded", "draft: kept"]


def test_a_failed_speculative_draft_does_not_break_a_run_that_rewrites():
    class DraftFailsOnce(FakeLLM):
        failed = False

        def invoke(self, prompt):
            if "Answer the question" in prompt and not DraftFailsOnce.failed:
                DraftFailsOnce.failed = True
                raise RuntimeError("model hiccup")
            return super().invoke(prompt)

    out = run(DraftFailsOnce(sufficient_after=2))
    assert out["verified"] and out["retries"] == 1


def test_tool_choice_llm_is_skipped_for_plain_docs_questions_and_used_for_release_or_error_cues():
    from repolens.agent import NEEDS_TOOL_CHOICE

    class Counting(FakeLLM):
        calls = 0

        def invoke(self, prompt):
            Counting.calls += "Call tools now" in prompt
            return super().invoke(prompt)

    def ask(q):
        Counting.calls = 0
        out = build_agent("x/y", Counting(sufficient_after=0), tools=[search_docs], rerank_fn=lambda q, h, k: h[:k])(q)
        return out, Counting.calls

    out, n = ask("How do I enable CORS?")
    assert n == 0 and out["verified"] and len(out["pool"]) >= 1
    assert any(t.startswith("tools: tool-choice LLM skipped") for t in out["trace"])
    assert ask("What changed in version 0.100 of FastAPI?")[1] == 1
    assert ask("Why do I get a validation error?")[1] == 1
    assert not NEEDS_TOOL_CHOICE.search("How do I run code at startup and shutdown?")


def test_on_step_reports_each_node_and_returns_the_same_result():
    seen = []
    agent = build_agent("x/y", FakeLLM(sufficient_after=1), tools=[search_docs], rerank_fn=lambda q, hits, k: hits[:k])
    out = agent("how do I fix a startup error?", on_step=lambda s: seen.append(s["trace"][-1].split(":")[0]))
    assert seen[0] == "plan" and seen[-1] == "verify" and out["answer"] == "Use lifespan [1]." and out["verified"]


def test_fast_verify_skips_the_llm_check_only_on_first_pass_answers(monkeypatch):
    import repolens.agent as agent_mod
    monkeypatch.setattr(agent_mod, "FAST_VERIFY", True)
    out = run(FakeLLM(sufficient_after=1, supported=False))  # the LLM verifier would reject this, but it is skipped
    assert out["verified"] and "skipped" in out["verify_reason"]
    out = run(FakeLLM(sufficient_after=2, supported=False))  # one rewrite happened: the LLM check runs and rejects
    assert not out["verified"] and out["answer"] == UNSURE


def test_second_rerank_is_skipped_when_the_whole_pool_fits():
    calls = []
    agent = build_agent("x/y", FakeLLM(sufficient_after=1), tools=[search_docs], rerank_fn=lambda q, h, k: calls.append(1) or h[:k])
    agent("how do I fix a startup error?")
    assert calls == []
