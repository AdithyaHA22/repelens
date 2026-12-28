"""RAGAS cross-check: faithfulness, answer relevancy and context precision for a sample of agent answers.

Re-asks the agent on a sample of answerable eval questions (the stored eval results keep source names, not evidence text), then scores
each answer with RAGAS using the judge model (`REPOLENS_JUDGE_MODEL`, a local Ollama model; falls back to the grader model) and the local
embedding model. Refusals are excluded from the scores and counted. Writes `<eval dir>/<repo>/ragas.jsonl` and prints the means.

Run: python -m repolens eval ragas <repo> [limit=20]
"""
import json
import math
import warnings

from .agent import UNSURE, build_agent
from .config import EMBED_MODEL, OLLAMA_URL
from .evals import _dir, _judge_llm, _read
from .llm import make_llm
from .run import ask

METRICS = ("faithfulness", "answer_relevancy", "llm_context_precision_with_reference")


def summarize(rows: list[dict]) -> dict:
    """Mean per metric over the rows that have a finite score (RAGAS returns NaN when its judge output could not be parsed)."""
    out = {}
    for m in METRICS:
        v = [r[m] for r in rows if isinstance(r.get(m), (int, float)) and not math.isnan(r[m])]
        out[m] = (round(sum(v) / len(v), 3), len(v)) if v else (None, 0)
    return out


def run(repo: str, limit: int = 20) -> dict:
    warnings.filterwarnings("ignore")
    from langchain_ollama import OllamaEmbeddings  # imported here: ragas is an optional extra
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig
    from ragas.metrics._answer_relevance import ResponseRelevancy
    from ragas.metrics._context_precision import LLMContextPrecisionWithReference
    from ragas.metrics._faithfulness import Faithfulness

    qs = [q for q in _read(_dir(repo) / "questions.jsonl") if q["answerable"]]
    qs = qs[::max(1, len(qs) // limit)][:limit]  # evenly spread, not just the first N
    agent = build_agent(repo, make_llm(), make_llm("grader"))
    samples, kept, refused = [], [], 0
    for i, q in enumerate(qs, 1):
        out = ask(repo, q["question"], agent, log=False)
        print(f"asked {i}/{len(qs)}{' (refused)' if out['answer'] == UNSURE else ''}", flush=True)
        if out["answer"] == UNSURE:
            refused += 1
            continue
        kept.append(q)
        samples.append(SingleTurnSample(user_input=q["question"], response=out["answer"], reference=q["reference"],
                                        retrieved_contexts=[e["text"] for e in out["evidence"]]))
    print(f"scoring {len(samples)} answers with RAGAS (several judge calls each, slow)...", flush=True)
    res = evaluate(EvaluationDataset(samples), metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference()],
                   llm=LangchainLLMWrapper(_judge_llm()),
                   embeddings=LangchainEmbeddingsWrapper(OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)),
                   show_progress=False, raise_exceptions=False,
                   run_config=RunConfig(timeout=900, max_workers=4))  # defaults (180 s, 16 workers) time out on one local GPU
    clean = lambda v: None if isinstance(v, float) and math.isnan(v) else v  # NaN is not valid JSON
    rows = [{"id": q["id"], **{m: clean(r.get(m)) for m in METRICS}} for q, r in zip(kept, res.to_pandas().to_dict("records"))]
    (_dir(repo) / "ragas.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    s = summarize(rows)
    print(f"RAGAS on {len(rows)} answered questions ({refused} refusals excluded):")
    for m, (mean, n) in s.items():
        print(f"  {m}: {mean} (n={n})")
    return s
