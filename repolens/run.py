"""Run one question through the agent and append a record to logs/queries.jsonl (strict JSON Lines: one record per line)."""
import json
import time
from datetime import datetime, timezone

from langchain_core.callbacks import UsageMetadataCallbackHandler

from .config import DAILY_TOKEN_BUDGET, GRADER_MODEL, LOG_DIR, MAX_QUESTION_CHARS, MODEL, PRICE_IN, PRICE_OUT, PROVIDER


class LimitError(ValueError):
    """The question was refused before any model call (too long, or the daily token budget is spent)."""


def _tokens_today() -> int:
    today = datetime.now(timezone.utc).date().isoformat()
    return sum(r["tokens"]["total_tokens"] for r in read_log() if r["ts"].startswith(today))


def _cost(tokens: dict) -> float | None:
    """USD from REPOLENS_PRICE_IN/OUT (per 1M tokens). Local models cost 0; OpenAI without prices set is unknown, never guessed."""
    if PRICE_IN is not None and PRICE_OUT is not None:
        return round((tokens["input_tokens"] * float(PRICE_IN) + tokens["output_tokens"] * float(PRICE_OUT)) / 1e6, 6)
    return 0.0 if PROVIDER == "ollama" else None


def ask(repo: str, question: str, agent, log: bool = True, on_step=None) -> dict:
    if len(question) > MAX_QUESTION_CHARS:
        raise LimitError(f"question is {len(question)} characters; the limit is {MAX_QUESTION_CHARS} (REPOLENS_MAX_QUESTION_CHARS)")
    if log and DAILY_TOKEN_BUDGET and _tokens_today() >= DAILY_TOKEN_BUDGET:
        raise LimitError(f"daily token budget of {DAILY_TOKEN_BUDGET} reached (REPOLENS_DAILY_TOKEN_BUDGET); try again tomorrow (UTC)")
    handler = UsageMetadataCallbackHandler()
    t0 = time.perf_counter()
    out = agent(question, {"callbacks": [handler]}, **({"on_step": on_step} if on_step else {}))
    duration = round(time.perf_counter() - t0, 2)
    tokens = {k: sum(u.get(k, 0) for u in handler.usage_metadata.values())
              for k in ("input_tokens", "output_tokens", "total_tokens")}
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo": repo, "question": question, "duration_s": duration,
        "provider": PROVIDER, "model": MODEL, "grader_model": GRADER_MODEL,
        "tokens": tokens, "cost_usd": _cost(tokens),  # embedding and rerank run locally and are not counted
        "verified": out.get("verified", False), "rewrites": out.get("retries", 0), "answer": out["answer"],
        "verify_reason": out.get("verify_reason"), "rejected_draft": out.get("rejected_draft"),  # set only when verify ran / rejected
        # only the chunks that were given to the model (top evidence, ranked by score vs the ORIGINAL question); ids match chunks/<repo>/
        "sources": [{"id": e["id"], "source": e["source"], "title": e["title"], "score": round(e.get("score", 0.0), 3)}
                    for e in out.get("evidence", [])],
        "trace": out["trace"],
    }
    if log:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "queries.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out | {"log": record}


def read_log() -> list[dict]:
    path = LOG_DIR / "queries.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []
