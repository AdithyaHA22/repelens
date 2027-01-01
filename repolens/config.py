import os
import re
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines from .env into os.environ. Real environment variables win; surrounding quotes are tolerated."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        os.environ.setdefault(k.strip().removeprefix("export "), v)


load_dotenv()  # must run before the settings below read the environment

DATA = Path(os.environ.get("REPOLENS_DATA", "data"))
# Chat model provider: "ollama" (local, default) or "openai" (needs OPENAI_API_KEY and REPOLENS_MODEL = the exact OpenAI model id).
# Embeddings and the reranker stay local either way.
PROVIDER = os.environ.get("REPOLENS_PROVIDER", "ollama").lower()
MODEL = os.environ.get("REPOLENS_MODEL") or ("qwen3:8b" if PROVIDER == "ollama" else "")
GRADER_MODEL = os.environ.get("REPOLENS_GRADER_MODEL") or MODEL
# USD per 1M tokens, for the cost line in logs. Unset = unknown for OpenAI (never guessed), 0 for local models.
PRICE_IN = os.environ.get("REPOLENS_PRICE_IN")
PRICE_OUT = os.environ.get("REPOLENS_PRICE_OUT")
EMBED_MODEL = os.environ.get("REPOLENS_EMBED_MODEL", "qwen3-embedding:4b")
RERANK_MODEL = os.environ.get("REPOLENS_RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")  # fastembed cross-encoder, runs on CPU
# The reranker's model files. fastembed's default is %TEMP%, which Windows cleans, causing a ~1 min re-download.
MODEL_CACHE = Path(os.environ.get("REPOLENS_MODEL_CACHE", "models"))
LOG_DIR = Path(os.environ.get("REPOLENS_LOG_DIR", "logs"))
CHUNKS_DIR = Path(os.environ.get("REPOLENS_CHUNKS_DIR", "chunks"))
EVAL_DIR = Path(os.environ.get("REPOLENS_EVAL_DIR", "eval"))
MAX_QUESTION_CHARS = int(os.environ.get("REPOLENS_MAX_QUESTION_CHARS", "1000"))
# Tokens per UTC day across logged questions (CLI + UI; evals run with log=False and are not blocked). 0 = off.
# Defaults to 500k for OpenAI (it costs money), off for local Ollama.
DAILY_TOKEN_BUDGET = int(os.environ.get("REPOLENS_DAILY_TOKEN_BUDGET", "500000" if PROVIDER == "openai" else "0"))
RERANK_POOL = 10  # rerank #1 (inside each search): how many fused hits the cross-encoder rescores (was 20)
FAST_VERIFY = os.environ.get("REPOLENS_FAST_VERIFY") == "1"  # opt-in: skip the LLM verifier (the code gate still runs); off = every answer is LLM-checked
TOP_EVIDENCE = 8  # rerank #2 (agent, whole retrieved pool vs the ORIGINAL question): chunks kept and given to the model (was 6, then 5; back up after a live OAuth2/JWT question was refused for lack of evidence)
EVIDENCE_CHARS = 1500  # cap per evidence chunk in the prompts, applied before neighbours are merged; only oversized chunks (some release notes, up to ~25k) are cut
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
# How long Ollama keeps our models loaded after a request (Ollama's own default is 5m, then the next query pays a cold load).
OLLAMA_KEEP_ALIVE = os.environ.get("REPOLENS_OLLAMA_KEEP_ALIVE", "30m")
# Qwen3-Embedding expects an instruction on queries (not on documents).
QUERY_INSTRUCT = "Given a question about a software project, retrieve the documentation or issue that answers it"


def slug(repo: str) -> str:
    """Also the only gate for user-typed repo names: they become folder names that ingest() deletes."""
    owner, _, name = repo.partition("/")
    if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", p) and set(p) != {"."} for p in (owner, name)):  # no "." / ".." parts
        raise ValueError(f"repo must look like owner/name, got {repo!r}")
    return repo.replace("/", "__")


def repo_dir(repo: str) -> Path:
    return DATA / slug(repo)
