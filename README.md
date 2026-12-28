# repolens

An agentic RAG system that answers questions about a GitHub repo from its docs, with citations. It refuses when the evidence isn't there. Built and evaluated on the FastAPI docs.

Chat model: local Ollama (default) or OpenAI. Embeddings and the reranker always run locally.

## How it works

```
question -> plan -> retrieve -> grade -> (rewrite -> retrieve)* -> draft -> verify -> answer
                                   \-> give up ("can't tell") when evidence stays insufficient
```

- **Retrieval (2 stages):** metadata filter, then dense search over the filtered chunks and a cross-encoder rerank (`bge-reranker-v2-m3`). A BM25 hybrid stage was tried and removed because it never beat dense search in the evals. The agent reranks again over everything it gathered.
- **Embeddings:** `qwen3-embedding:4b` via Ollama. Vectors in Chroma.
- **Ingest:** clones the repo, inlines the code examples the docs pull in with `{* ... *}`, chunks Markdown fence-aware, and embeds.
- **Safety:** retrieved text is treated as untrusted. Evidence is fenced, an ingest scan excludes injection-looking chunks, a deterministic gate rejects fake `[n]` citations and URLs not in the evidence, and markdown images are stripped. There are also question-length and daily-token limits.

Design, decisions and findings: [`docs/architecture.md`](docs/architecture.md). Where everything lives: [`docs/mapping.md`](docs/mapping.md).

## Quickstart

Needs Python 3.12 and [Ollama](https://ollama.com).

```bash
ollama pull qwen3-embedding:4b
ollama pull qwen3:8b                       # default chat model
python -m venv .venv && .venv/Scripts/activate   # Windows; use bin/activate elsewhere
pip install -r requirements.txt

python -m repolens ingest fastapi/fastapi  # ~6 min on a GPU
python -m repolens ask fastapi/fastapi "How do I enable CORS?"
streamlit run app.py                       # Chat / Chunks / Logs UI
```

To use OpenAI for the chat model, set `REPOLENS_PROVIDER=openai`, `REPOLENS_MODEL=<model id>` and `OPENAI_API_KEY` (environment or a git-ignored `.env`). The key is never written to files or logs.

## Evaluation

Synthetic questions written from doc chunks (40 answerable + 8 unanswerable per set), three sets with no shared questions or source docs. The agent answers with an OpenAI model. Answers in set 3 were judged by a different model (`qwen3:8b`).

| agent | set 1 | set 2 | set 3 |
|---|---|---|---|
| hit@5 / MRR | 98% / 0.85 | 100% / 0.88 | 100% / 0.91 |
| answer correct | 80% | 92% | 92% |
| false refusals | 2% | 2% | 8% |
| unanswerable refused | 8/8 | 8/8 | 8/8 |
| tokens/q, s/q | 5.4k, 22.6 | 5.5k, 22.7 | 5.5k, 25.7 |

Reranking was the best retrieval variant; a BM25 hybrid stage was no better than dense on this corpus, so it was removed. Fixing the missing code examples cut false refusals from 12% to 2%. Caveats: questions are synthetic and easier than real ones, n=40 per set, and the judge isn't calibrated against hand grades (the two judges agreed on 90% of 80 answers). Details: [`docs/results.md`](docs/results.md). An optional RAGAS cross-check (`python -m repolens eval ragas fastapi/fastapi limit=20`) scores faithfulness, answer relevancy and context precision with the local judge.

```bash
python -m repolens eval gen fastapi/fastapi seed=3 exclude=eval/fastapi__fastapi/questions.jsonl
python -m repolens eval run fastapi/fastapi
python -m repolens eval report fastapi/fastapi
```

## Prompt-injection red-team

`python -m repolens redteam` plants 8 poisoned chunks next to real ones and asks the agent, with the guards off and on. On local `qwen3:8b`: 5/16 attacks succeeded with guards off, 2/16 with guards on. It also found a gap, the URL gate accepted links written into a retrieved chunk (`fake_url`); the gate now also requires a trusted host (fixed after this run, not re-measured). Sample is tiny; read it as a smoke test. See [`docs/redteam.md`](docs/redteam.md).

## Tests

```bash
python -m pytest        # 68 passed, 1 skipped (symlink test on Windows)
```

## Limits

Single repo evaluated (FastAPI), answers take 15 to 25 s, closed issues are not indexed well yet (issue selection needs work), and there is no hosted deployment.
