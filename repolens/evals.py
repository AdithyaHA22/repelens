"""Eval harness.

gen        build a synthetic question set from the indexed docs (+ unanswerable questions)
run        run ablation variants over it; results are appended per variant (resumable)
report     aggregate results into docs/results.md
grader     accept/reject accuracy of the evidence grader alone: normal evidence vs the same search with the gold doc removed
ragas      RAGAS faithfulness / relevancy / context precision on a sample of agent answers (see ragas_eval.py)
calibrate  export a sample for hand-grading; agreement compares the LLM judge with your grades

Variants: dense (vector only) -> rerank (+cross-encoder) -> agent (full graph). A `hybrid` variant (BM25 + dense) existed until it was removed; its old result files are not reported.
Questions are LLM-written from a doc chunk, so they are easier than real user questions: read absolute numbers with that in mind.
"""
import csv
import json
import random
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.callbacks import UsageMetadataCallbackHandler

from .agent import UNSURE, _json_call, _text, build_agent, draft_prompt, grade_prompt, merge_adjacent
from .config import EVAL_DIR, GRADER_MODEL, MODEL, PROVIDER, RERANK_POOL, slug
from .embed import embed_query
from .llm import make_llm
from .index import get_index
from .rerank import rerank
from .run import ask

SKIP_SOURCES = ("release-notes", "contributing", "_llm-test", "help-fastapi", "external-links", "newsletter", "fastapi-people", "management")
VARIANTS = ("dense", "rerank", "agent")
EVAL_K = 5  # hit@K / MRR cutoff and retrieval-variant k. Fixed so numbers stay comparable when TOP_EVIDENCE changes (it was 5, now 8)
SETTINGS = {"dense": dict(use_rerank=False), "rerank": dict(use_rerank=True)}


JUDGE_MODEL = os.environ.get("REPOLENS_JUDGE_MODEL")  # a local Ollama model that judges answers instead of the answering model


def _judge_llm():
    if not JUDGE_MODEL:
        return make_llm("grader")
    from langchain_ollama import ChatOllama
    return ChatOllama(model=JUDGE_MODEL, reasoning=False, temperature=0)


def _dir(repo: str) -> Path:
    d = EVAL_DIR / slug(repo)
    (d / "results").mkdir(parents=True, exist_ok=True)
    return d


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def gen(repo: str, n: int = 40, n_unanswerable: int = 8, seed: int = 0, exclude: str | None = None) -> None:
    """exclude = a previous questions.jsonl: its source docs are not reused and its unanswerable questions are not repeated."""
    prior = [r for p in (exclude.split(",") if exclude else []) for r in _read(Path(p))]  # comma-separated list of files
    used_src = {r["gold_source"] for r in prior if r["gold_source"]}
    ix = get_index(repo)
    llm = make_llm(temperature=0.3)
    rng = random.Random(seed)
    by_src: dict[str, list] = {}
    for i, d, m in zip(ix.ids, ix.docs, ix.metas):
        if m["kind"] == "docs" and len(d) > 400 and not any(s in m["source"].lower() for s in SKIP_SOURCES) \
                and m["source"] not in used_src:
            by_src.setdefault(m["source"], []).append((i, d, m))
    sources = sorted(by_src)
    rng.shuffle(sources)  # one chunk per source doc, so questions spread across the docs
    rows = []
    for src in sources:
        if len(rows) >= n:
            break
        i, d, m = rng.choice(by_src[src])
        g = _json_call(llm, f"This is a passage from the {repo} documentation. Write ONE question a developer might ask that this passage "
                       "answers, phrased naturally by someone who has not read the docs (never say 'passage' or 'documentation'). Also write a "
                       "short reference answer (1-3 sentences) using only the passage. "
                       f'JSON only: {{"question": "...", "answer": "..."}}\n\nPassage ({m["title"]}):\n{d[:1800]}')
        if g.get("question") and g.get("answer"):
            rows.append({"id": f"a{len(rows):03d}", "answerable": True, "question": g["question"], "reference": g["answer"],
                         "gold_source": src, "gold_chunk": i})
    qs = _json_call(llm, f"Write {n_unanswerable} realistic questions a developer might ask about OTHER frameworks (Django, Flask, Rails, "
                    f"Spring, Express) that the {repo} documentation would not answer. "
                    + (f"Do NOT repeat or rephrase any of these: {[r['question'] for r in prior if not r['answerable']]}. " if prior else "") +
                    'JSON only: {"questions": [...]}').get("questions", [])[:n_unanswerable]
    seen = {r["question"].strip().lower() for r in prior}
    qs = [q for q in qs if q.strip().lower() not in seen]
    rows += [{"id": f"u{k:03d}", "answerable": False, "question": q, "reference": None, "gold_source": None, "gold_chunk": None}
             for k, q in enumerate(qs)]
    (_dir(repo) / "questions.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} questions ({len(rows) - len(qs)} answerable, {len(qs)} unanswerable) -> {_dir(repo) / 'questions.jsonl'}")


def _judge(judge, question: str, reference: str, answer: str) -> bool:
    if answer == UNSURE:
        return False
    g = _json_call(judge, "Does the CANDIDATE answer convey the key facts of the REFERENCE answer? Extra correct detail is fine; "
                   'a contradiction or a missing key point means incorrect. JSON only: {"correct": true|false}\n\n'
                   f"Question: {question}\nREFERENCE: {reference}\nCANDIDATE: {answer}")
    return bool(g.get("correct"))


def _rank(sources: list[str], gold: str | None) -> int | None:
    return sources.index(gold) + 1 if gold in sources else None


def run(repo: str, variants=VARIANTS, limit: int | None = None, answers: bool = False, agent_limit: int | None = None) -> None:
    """Retrieval metrics for every retrieval variant; answers (+judge) only with answers=True; the agent always answers."""
    qs = _read(_dir(repo) / "questions.jsonl")
    if limit:
        qs = qs[:limit]
    ix = get_index(repo)
    llm = make_llm()
    judge = _judge_llm()
    agent = build_agent(repo, llm, make_llm("grader"))
    for v in variants:
        path = _dir(repo) / "results" / f"{v}.jsonl"
        done = {r["id"] for r in _read(path)}
        todo = [q for q in qs if q["id"] not in done]
        if v == "agent" and agent_limit:
            ans = [q for q in todo if q["answerable"]]
            un = [q for q in todo if not q["answerable"]]
            n_un = min(len(un), max(1, agent_limit // 5))  # ~20% unanswerable
            n_ans = agent_limit - n_un
            todo = ans[::max(1, len(ans) // n_ans)][:n_ans] + un[:n_un]
        for q in todo:
            t0 = time.perf_counter()
            rec = {"id": q["id"], "variant": v, "answerable": q["answerable"], "gold": q["gold_source"]}
            if v == "agent":
                out = ask(repo, q["question"], agent, log=False)
                srcs = [e["source"] for e in out["evidence"]]
                rec |= {"answer": out["answer"], "verified": out.get("verified", False), "verify_reason": out.get("verify_reason"),
                        "rejected_draft": out.get("rejected_draft"), "tokens": out["log"]["tokens"]["total_tokens"],
                        "pool_sources": [e["source"] for e in out["pool"]],
                        "first_tool": next((t.split(":")[1].split("(")[0].strip() for t in out["trace"] if t.startswith("tool:")), None)}
            else:
                hits = ix.search(q["question"], k=EVAL_K, kind="docs", **SETTINGS[v])
                srcs = [h["source"] for h in hits]
                if answers:
                    h = UsageMetadataCallbackHandler()
                    rec["answer"] = _text(llm.invoke(draft_prompt(q["question"], hits), {"callbacks": [h]}))
                    rec["tokens"] = sum(u.get("total_tokens", 0) for u in h.usage_metadata.values())
            rec |= {"sources": srcs, "rank": _rank(srcs, q["gold_source"]), "seconds": round(time.perf_counter() - t0, 2)}
            if "answer" in rec and q["answerable"]:
                rec["correct"] = _judge(judge, q["question"], q["reference"], rec["answer"])
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        print(f"{v}: {len(todo)} new results -> {path}")


def _pct(x: int, n: int) -> str:
    return f"{100 * x / n:.0f}% ({x}/{n})" if n else "n/a"


def report(repo: str, out: str = "docs/results.md") -> str:
    K = EVAL_K
    rows = [f"| variant | hit@{K} | MRR | answer correct | false refusals | refuses unanswerable | tokens/q | s/q |", "|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        rs = _read(_dir(repo) / "results" / f"{v}.jsonl")
        if not rs:
            continue
        ans, unans = [r for r in rs if r["answerable"]], [r for r in rs if not r["answerable"]]
        mrr = sum(1 / r["rank"] for r in ans if r["rank"] and r["rank"] <= K) / len(ans) if ans else 0
        graded = [r for r in ans if "correct" in r]
        refusals = [r for r in rs if r.get("answer") == UNSURE]
        cell = lambda cond, xs: _pct(sum(1 for r in xs if cond(r)), len(xs))
        tokens = [r["tokens"] for r in rs if "tokens" in r]
        rows.append(f"| {v} | {cell(lambda r: r['rank'] and r['rank'] <= K, ans)} | {mrr:.2f} | {cell(lambda r: r['correct'], graded)} | "
                    f"{cell(lambda r: r['answer'] == UNSURE, [r for r in ans if 'answer' in r])} | "
                    f"{cell(lambda r: r['answer'] == UNSURE, [r for r in unans if 'answer' in r])} | "
                    f"{sum(tokens) // len(tokens) if tokens else 'n/a'} | {sum(r['seconds'] for r in rs) / len(rs):.1f} |")
    agent = _read(_dir(repo) / "results" / "agent.jsonl")
    extra = ""
    if agent:
        a = [r for r in agent if r["answerable"]]
        extra = (f"\nAgent: gold doc in retrieved pool {_pct(sum(1 for r in a if r['gold'] in r['pool_sources']), len(a))}; "
                 f"first tool was `search_docs` {_pct(sum(1 for r in agent if r['first_tool'] == 'search_docs'), len(agent))}; "
                 f"verified {_pct(sum(1 for r in agent if r['verified']), len(agent))}.\n")
    n = len(_read(_dir(repo) / "questions.jsonl"))
    text = (f"# Eval results — {repo}\n\n{n} synthetic questions (see `{(EVAL_DIR / slug(repo)).as_posix()}/questions.jsonl`). "
            f"hit@{K} = gold source doc in the top {K} results (recomputed from each stored rank, so results saved with a larger cutoff stay comparable); MRR = mean reciprocal rank of the gold doc. "
            f"Answer correctness is judged by `{'ollama:' + JUDGE_MODEL if JUDGE_MODEL else PROVIDER + ':' + GRADER_MODEL}` ("
            f"{'a different model from the one that writes the answers' if JUDGE_MODEL else 'the model that also writes the answers, so treat as noisy'}; run `calibrate`/`agreement` against hand grades). Blank answer columns mean that variant was run retrieval-only.\n\n"
            + "\n".join(rows) + "\n" + extra)
    Path(out).write_text(text, encoding="utf-8")
    return text


def _grader_cases(ix, question: str, gold: str) -> dict[str, list[dict]]:
    """Evidence for both arms: what one search_docs call returns, and what it would return if the gold doc were not indexed.
    One dense query and one rerank serve both, because the arms share most chunks."""
    cands = ix.candidates("docs", None)
    n_gold = sum(ix.metas[ix.pos[i]]["source"] == gold for i in cands)
    ids = ix.col.query(query_embeddings=[embed_query(question)], n_results=min(RERANK_POOL + n_gold, len(cands)), ids=cands)["ids"][0]
    arms = {"normal": ids[:RERANK_POOL], "gold_removed": [i for i in ids if ix.metas[ix.pos[i]]["source"] != gold][:RERANK_POOL]}
    union = [i for i in ids if any(i in a for a in arms.values())]
    ranked = rerank(question, [ix._hit(i) for i in union], len(union))
    return {arm: merge_adjacent([h for h in ranked if h["id"] in keep][:EVAL_K]) for arm, keep in arms.items()}


def grader_summary(rows: list[dict]) -> str:
    """Normal evidence counts only when the gold doc was retrieved; otherwise a rejection may be right."""
    normal = [r for r in rows if r["arm"] == "normal" and r["gold_retrieved"]]
    removed = [r for r in rows if r["arm"] == "gold_removed"]
    return (f"gold doc in evidence, wrongly rejected: {_pct(sum(not r['sufficient'] for r in normal), len(normal))}\n"
            f"gold doc removed, accepted (check by hand: another doc may answer it): {_pct(sum(r['sufficient'] for r in removed), len(removed))}\n"
            f"invalid JSON replies: {sum(r['invalid'] for r in rows)}")


def grader(repo: str, limit: int | None = None) -> None:
    """2 grader calls per answerable question, no planner/draft/verify. Overwrites results/grader.jsonl."""
    ix, model = get_index(repo), make_llm("grader")
    jobs = []
    with ThreadPoolExecutor(8) as ex:  # the grader calls run while the next question's evidence is searched locally
        for q in [q for q in _read(_dir(repo) / "questions.jsonl") if q["answerable"]][:limit]:
            for arm, ev in _grader_cases(ix, q["question"], q["gold_source"]).items():
                rec = {"id": q["id"], "arm": arm, "gold": q["gold_source"], "gold_retrieved": q["gold_source"] in [e["source"] for e in ev],
                       "evidence": [i for e in ev for i in e.get("merged", [e["id"]])], "sources": [e["source"] for e in ev], "model": GRADER_MODEL}
                jobs.append((rec, ex.submit(_json_call, model, grade_prompt(q["question"], ev))))
        rows = [rec | {"sufficient": bool(f.result().get("sufficient")), "invalid": not f.result()} for rec, f in jobs]
    path = _dir(repo) / "results" / "grader.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"{grader_summary(rows)}\n-> {path}")


def calibrate(repo: str, n: int = 15, seed: int = 0) -> None:
    qs = {q["id"]: q for q in _read(_dir(repo) / "questions.jsonl")}
    rs = [r for r in _read(_dir(repo) / "results" / "agent.jsonl") if "correct" in r]
    sample = random.Random(seed).sample(rs, min(n, len(rs)))
    path = _dir(repo) / "hand_grades.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reference", "answer", "judge", "human (fill in: true/false)"])
        w.writerows([r["id"], qs[r["id"]]["question"], qs[r["id"]]["reference"], r["answer"], r["correct"], ""] for r in sample)
    print(f"fill the last column in {path}, then run: python -m repolens eval agreement {repo}")


def agreement(repo: str) -> None:
    rows = [r for r in csv.reader(open(_dir(repo) / "hand_grades.csv", encoding="utf-8"))][1:]
    rows = [r for r in rows if r[5].strip()]
    agree = sum(1 for r in rows if (r[4] == "True") == (r[5].strip().lower() == "true"))
    print(f"judge agrees with your grades on {agree}/{len(rows)}")


def main(args: list[str]) -> None:
    cmd, repo, *rest = args
    opts = {a.split("=")[0].lstrip("-"): a.split("=")[1] for a in rest if "=" in a}
    if cmd == "gen":
        gen(repo, int(opts.get("n", 40)), int(opts.get("unanswerable", 8)), int(opts.get("seed", 0)), opts.get("exclude"))
    elif cmd == "run":
        vs = tuple(opts["variants"].split(",")) if "variants" in opts else VARIANTS
        run(repo, vs, int(opts["limit"]) if "limit" in opts else None, "--answers" in rest,
            int(opts["agent_limit"]) if "agent_limit" in opts else None)
    elif cmd == "report":
        print(report(repo, opts.get("out", "docs/results.md")))
    elif cmd == "grader":
        grader(repo, int(opts["limit"]) if "limit" in opts else None)
    elif cmd == "ragas":
        from .ragas_eval import run as ragas_run  # optional dependency, imported only when asked for
        ragas_run(repo, int(opts.get("limit", 20)))
    elif cmd == "calibrate":
        calibrate(repo)
    elif cmd == "agreement":
        agreement(repo)
