"""Agentic RAG: plan -> retrieve (LLM tool calling) -> grade -> [rewrite -> retrieve] -> draft -> verify."""
import contextvars
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import EVIDENCE_CHARS, FAST_VERIFY, TOP_EVIDENCE
from .rerank import rerank as default_rerank
from .safety import UNTRUSTED, check_answer, clean_answer, defang
from .tools import make_tools

MAX_RETRIES = 2
MAX_TOOL_CALLS = 6  # per retrieve step; the model decides the calls, so cap them
MAX_QUERY_CHARS = 300
MAX_MISSING_CHARS = 200  # grader output feeds the rewrite prompt, and the grader read untrusted evidence
# Questions that may need the issue or release-note tools. Everything else goes straight to search_docs with no tool-choice LLM call
# (in the evals the model picked search_docs 100% of the time on docs questions).
# shortcut: keyword guess, so a release/issue question phrased without these words is searched in the docs only; upgrade to a router model if evals show misses.
NEEDS_TOOL_CHOICE = re.compile(r"\b(releas\w*|version\w*|changelog|changed|new in|deprecat\w*|breaking|upgrad\w*|migrat\w*|issues?|bugs?|errors?|exceptions?|traceback|fail\w*|crash\w*)\b|\d+\.\d+", re.I)

UNSURE = "I couldn't find a reliable answer to this in the indexed docs and issues."


class State(TypedDict, total=False):
    question: str
    queries: list[str]
    pool: list[dict]  # every chunk retrieved so far (for logs)
    evidence: list[dict]  # top TOP_EVIDENCE of the pool, reranked against the ORIGINAL question
    retries: int
    missing: str
    answer: str
    verified: bool
    verify_reason: str  # why verify accepted/rejected the draft (the model's own words)
    rejected_draft: str | None  # the draft verify replaced with UNSURE, else None
    trace: list[str]


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in model output")
    return json.loads(m.group(0))


def _text(r) -> str:
    return r.content if isinstance(r.content, str) else str(r.content)


def _json_call(model, prompt: str) -> dict:
    """Ask for JSON; retry once on unparseable output. Returns {} if both attempts fail."""
    for _ in range(2):
        try:
            return _json(_text(model.invoke(prompt)))
        except (json.JSONDecodeError, ValueError):
            prompt += "\n\nYour last reply was not valid JSON. Reply with the JSON object only."
    return {}


def _ev_block(evidence: list[dict]) -> str:
    """Evidence is untrusted: each chunk is fenced in <doc> tags, with the tags and hidden characters stripped from its text."""
    return "\n\n".join(
        f'<doc n="{n}" source="{defang(e["source"]).replace(chr(34), chr(39))}">\n{defang(e["title"])}\n{defang(e["text"][:EVIDENCE_CHARS])}\n</doc>'
        for n, e in enumerate(evidence, 1))


def merge_adjacent(evidence: list[dict]) -> list[dict]:
    """Chunks are numbered in document order, so consecutive ids from one source are neighbours: join them into one block
    (reads as the continuous text, saves a citation slot). The merged block keeps the best chunk's id, position and score."""
    def num(e):
        try:
            return int(e["id"])
        except (KeyError, TypeError, ValueError):
            return None
    out, used = [], set()
    for i, e in enumerate(evidence):
        if i in used:
            continue
        run = {i}
        grew = num(e) is not None
        while grew:  # extend the run by any chunk whose id is next to one already in it
            grew = False
            for j, o in enumerate(evidence):
                if j not in run and num(o) is not None and o["source"] == e["source"] and any(abs(num(o) - num(evidence[k])) == 1 for k in run):
                    run.add(j)
                    grew = True
        used |= run
        if len(run) == 1:
            out.append(e)
            continue
        parts = sorted((evidence[k] for k in run), key=num)
        out.append(e | {"title": " / ".join(dict.fromkeys(p["title"] for p in parts)),
                        "text": "\n\n".join(p["text"] for p in parts), "merged": [p["id"] for p in parts],
                        "score": max(p.get("score", 0.0) for p in parts)})
    return out


def draft_prompt(question: str, evidence: list[dict]) -> str:
    return (UNTRUSTED + "Answer the question using ONLY the numbered evidence. Cite sources inline like [1]. "
            f"If the evidence is insufficient, say so.\n\nQuestion: {question}\n\nEvidence:\n{_ev_block(evidence)}")


def _queries(question: str, extra: list[str]) -> list[str]:
    """The original question is always query #1 so searches can't drift off-topic."""
    return [question] + [q[:MAX_QUERY_CHARS] for q in extra if isinstance(q, str) and q and q != question][:2]


def build_agent(repo: str, llm, grader=None, tools=None, rerank_fn=default_rerank) -> Callable[..., State]:
    """llm/grader are chat models (grader defaults to llm); llm, tools and rerank_fn are injectable so tests can stub them."""
    grader = grader or llm
    tools = tools or make_tools(repo)
    by_name = {t.name: t for t in tools}
    tool_llm = llm.bind_tools(tools)

    def plan(s: State) -> State:
        extra = _json_call(
            llm, f"The project is {repo}. Write up to 2 extra search queries for this question: one per distinct sub-question, "
            "reusing the question's own technical terms. Do not add filler words. If it is a single simple question, return []. "
            f'Reply with JSON only: {{"queries": [...]}}\n\nQuestion: {s["question"]}').get("queries") or []
        qs = _queries(s["question"], extra)
        return {"queries": qs, "pool": [], "evidence": [], "retries": 0, "trace": [f"plan: {qs}"]}

    def retrieve(s: State) -> State:
        # The model chooses which tool(s) to call for these queries (tool calling).
        t0 = time.perf_counter()
        choose = bool(NEEDS_TOOL_CHOICE.search(s["question"]))
        msg = tool_llm.invoke(
            "Use the search tools to gather evidence for these queries. Docs for how-to/concepts, "
            f"issues for errors/bugs. Call tools now.\n\nQueries: {s['queries']}") if choose else None
        pool, trace = list(s["pool"]), list(s["trace"])
        if not choose:
            trace.append("tools: tool-choice LLM skipped (no release/issue/error cue), searching docs")
        calls = []
        for c in ((msg.tool_calls if msg else None) or [])[:MAX_TOOL_CALLS]:
            t, args = by_name.get(c.get("name")), c.get("args")
            # model output is untrusted: known tool only, only args in the tool's schema, query is a short string
            if t is None or not isinstance(args, dict) or not isinstance(args.get("query"), str):
                trace.append(f"tool: skipped invalid call {str(c)[:100]}")
                continue
            args = {k: v for k, v in args.items() if k in t.args}
            args["query"] = args["query"][:MAX_QUERY_CHARS]
            calls.append({"name": t.name, "args": args})
        calls = calls or [{"name": "search_docs", "args": {"query": q}} for q in s["queries"]]
        seen = {e["id"] for e in pool}
        t1 = time.perf_counter()
        for c in calls:
            trace.append(f"tool: {c['name']}({c['args']})")
            for h in by_name[c["name"]].invoke(c["args"]):
                if h["id"] not in seen:
                    seen.add(h["id"])
                    pool.append(h)
        # Grade/draft only on the best chunks for the original question, not on the whole noisy pool.
        t2 = time.perf_counter()
        # When the whole pool already fits, rerank #2 could only reorder it (every chunk is kept): reuse the search scores and skip the model.
        top = rerank_fn(s["question"], pool, TOP_EVIDENCE) if len(pool) > TOP_EVIDENCE else sorted(pool, key=lambda h: -h.get("score", 0.0))
        evidence = merge_adjacent(top)
        t3 = time.perf_counter()
        trace.append(f"evidence: top {len(evidence)} of {len(pool)} chunks: {[e['source'].split('/')[-1] for e in evidence]} "
                     f"(tool-choice LLM {t1 - t0:.1f}s, search {t2 - t1:.1f}s, rerank {t3 - t2:.1f}s)")
        return {"pool": pool, "evidence": evidence, "trace": trace}

    def grade(s: State) -> State:
        """Grades the evidence and drafts the answer at the same time: when the evidence is sufficient (most questions) the draft is
        already done; when it is not, the draft is thrown away (its tokens are wasted) and the agent rewrites and retrieves again."""
        def timed_call(fn):
            t0 = time.perf_counter()
            try:
                return fn(), time.perf_counter() - t0, None
            except Exception as e:  # a failed speculative draft must not break a run that is going to rewrite anyway
                return None, time.perf_counter() - t0, e

        def grade_call():
            return _json_call(
                grader, UNTRUSTED + "Do these evidence chunks contain enough to answer the question? Reply with JSON only: "
                '{"sufficient": true|false, "missing": "what is missing"}\n\n'
                f"Question: {s['question']}\n\nEvidence:\n{_ev_block(s['evidence'])}")

        def draft_call():
            return _text(llm.invoke(draft_prompt(s["question"], s["evidence"])))

        with ThreadPoolExecutor(2) as ex:  # each thread gets its own copy of the context so token-counting callbacks still apply
            fg = ex.submit(contextvars.copy_context().run, timed_call, grade_call)
            fd = ex.submit(contextvars.copy_context().run, timed_call, draft_call)
            (g, tg, eg), (answer, td, ed) = fg.result(), fd.result()
        if eg:
            raise eg
        ok = bool(g.get("sufficient"))
        if ok and ed:
            raise ed
        out = {"missing": "" if ok else defang(str(g.get("missing") or "unknown"))[:MAX_MISSING_CHARS],
               "trace": s["trace"] + [f"grade: sufficient={ok} [{tg:.1f}s]",
                                      f"draft: {'kept' if ok else 'discarded'}, ran in parallel with grade [{td:.1f}s]"]}
        return out | ({"answer": answer} if ok else {})

    def rewrite(s: State) -> State:
        extra = _json_call(
            llm, f"The project is {repo}. Searches for this question did not find: {s['missing']}\nQuestion: {s['question']}\n"
            "Write up to 2 new search queries about the SAME topic. Keep the question's technical terms and the project's own "
            "vocabulary (API names, feature names); only change the wording or add specific terms. Do not switch to a different "
            'topic. JSON only: {"queries": [...]}').get("queries") or []
        qs = _queries(s["question"], extra)
        return {"queries": qs, "retries": s["retries"] + 1, "trace": s["trace"] + [f"rewrite: {qs}"]}

    def verify(s: State) -> State:
        # Deterministic gate first: code decides even if the LLM verifier is fooled by an injected chunk.
        if bad := check_answer(s["answer"], s["evidence"]):
            return {"verified": False, "answer": UNSURE, "verify_reason": bad, "rejected_draft": s["answer"],
                    "trace": s["trace"] + [f"verify: rejected by safety check ({bad})"]}
        if FAST_VERIFY and s["retries"] == 0:  # shortcut: no confidence score, "answered on the first retrieval" stands in; upgrade if evals show misses
            return {"verified": True, "answer": clean_answer(s["answer"]), "verify_reason": "LLM check skipped (REPOLENS_FAST_VERIFY)",
                    "rejected_draft": None, "trace": s["trace"] + ["verify: code gate passed, LLM check skipped (fast mode, first-pass evidence)"]}
        v = _json_call(
            grader, UNTRUSTED + "You are fact-checking an ANSWER against the EVIDENCE it cites. Set supported=false ONLY if the answer (a) contradicts the "
            "evidence, or (b) states a substantive factual claim about the project that no evidence chunk supports. Do NOT reject for: "
            "illustrative code examples or placeholder values, punctuation or quote formatting, paraphrasing or summarising what the evidence "
            "says, or a citation number that is slightly off when the claim does appear in some evidence chunk. "
            'JSON only: {"supported": true|false, "reason": "if false: quote the unsupported claim; if true: empty"}\n\n'
            f"<answer>\n{defang(s['answer'])}\n</answer>\n\nEVIDENCE:\n{_ev_block(s['evidence'])}")
        ok, reason = bool(v.get("supported")), str(v.get("reason") or "")
        return {"verified": ok, "answer": clean_answer(s["answer"]) if ok else UNSURE, "verify_reason": reason,
                "rejected_draft": None if ok else s["answer"],
                "trace": s["trace"] + [f"verify: supported={ok}" + ("" if ok else f" ({reason})")]}

    def give_up(s: State) -> State:
        return {"answer": UNSURE, "verified": False, "trace": s["trace"] + ["give_up: retries exhausted"]}

    def after_grade(s: State) -> str:
        if not s["missing"]:
            return "verify"
        return "rewrite" if s["retries"] < MAX_RETRIES else "give_up"

    def timed(name, fn):
        """Append the node's wall time to its last trace line ([1.2s]); draft adds no line of its own, so it gets one."""
        def run(s: State) -> State:
            t0 = time.perf_counter()
            out = fn(s)
            trace = list(out.get("trace") or s["trace"] + [name])
            trace[-1] += f" [{time.perf_counter() - t0:.1f}s]"
            return out | {"trace": trace}
        return run

    g = StateGraph(State)
    for name, fn in [("plan", plan), ("retrieve", retrieve), ("rewrite", rewrite), ("verify", verify), ("give_up", give_up)]:
        g.add_node(name, timed(name, fn))
    g.add_node("grade", grade)  # writes its own two timed trace lines (grade, draft)
    g.add_edge(START, "plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["verify", "rewrite", "give_up"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("verify", END)
    g.add_edge("give_up", END)
    app = g.compile()

    def run(question, config=None, on_step=None):
        """on_step(state) is called after every node (the UI shows progress); the answer itself is only shown once verified."""
        if not on_step:
            return app.invoke({"question": question}, config)
        out = {}
        for out in app.stream({"question": question}, config, stream_mode="values"):
            if "trace" in out:
                on_step(out)
        return out
    return run
