# Architecture — repolens

> Keep this file and `docs/mapping.md` in sync with every change (see `CLAUDE.md`).
> Status legend: **[built]** exists and tested · **[planned]** agreed, not yet coded.

## 1. What it is
A local, free-to-run **agentic RAG + tool-calling** assistant. You point it at a public GitHub repo
(first target: `fastapi/fastapi`); it indexes the docs and answered closed issues, then answers
questions with citations. If the evidence is weak it says so instead of guessing.
No hosting, no human-approval step (removed by decision). Local-only by default; OpenAI is an opt-in switch for the chat model (embeddings + reranker stay local). Hosting/deploy is deferred.

## 2. Constraints and decisions
| Decision | Choice | Why |
|---|---|---|
| LLM | Switchable via `REPOLENS_PROVIDER`: `ollama` (default, `qwen3:8b`, thinking off) or `openai` (needs `OPENAI_API_KEY` + `REPOLENS_MODEL` = exact model id; no default is guessed) **[built]** | No paid keys; fits 12 GB VRAM (RTX 5070 Ti), 32 GB RAM |
| Embeddings | Ollama `qwen3-embedding:4b` **[built]**, query instruction prefix applied | Strong MTEB result; 4B leaves VRAM for the chat model. Ablate vs 0.6B and `bge-m3` |
| Vector store | Chroma, one collection per repo, persisted under `data/<repo>/chroma` **[built]** | Embedded, no server; collection boundary = per-repo isolation |
| Retrieval | 2 stages: (1) metadata filter (kind, path, not flagged), (2) Chroma dense search over the filtered chunks, then a cross-encoder rerank of the top 10 | A BM25 keyword stage (narrowing + RRF) was removed after the evals showed no gain (§6) |
| Reranker | `BAAI/bge-reranker-v2-m3-int8` via fastembed, CPU (env `REPOLENS_RERANK_MODEL`) | Compared 3 models on the demo question: `bge-reranker-base` ranked an irrelevant "Run the code" chunk first; v2-m3 / int8 ranked the lifespan chunk first. int8 ≈ same ranking, ~2x faster |
| Orchestration | LangGraph | Explicit graph, conditional give-up branch |
| Tools | Plain LangChain tools bound to one repo; MCP wrapping later **[planned]** | Get it working first |
| Model flexibility | Model names only in `config.py` | Lets us benchmark GLM-4.7-Flash (~18 GB at 4-bit, needs CPU offload) later |

## 3. Data flow
```
 Offline (ingest)                         Online (ask)
 ────────────────                         ───────────
 git clone --depth 1 repo                 question
   └─ *.md (skip translations)              │
 GitHub API: closed issues w/ maintainer    ▼
 reply (75% indexed, 25% held out)        plan ── split into 1-3 queries
   │                                        │
   ▼                                        ▼
 chunk by heading (≤1500 chars)           retrieve ── LLM tool-calls search_docs / search_issues
   │                                        │          (dense search + rerank)
   ▼                                        ▼
 embed ─► Chroma collection               grade ── enough evidence? ──no──► "can't tell"
 (no BM25 index any more)               │yes
 held-out issues ─► eval.jsonl              ▼
                                          (draft runs at the same time as grade; kept only if yes)
                                          draft ── answer with [n] citations
                                            │
                                            ▼
                                          verify ── every claim supported? ──no──► "can't tell"
                                            │yes
                                            ▼
                                          answer + source URLs
```

## 4. Components
- **Ingestion** (`repolens/ingest.py`, `repolens/chunk.py`) **[built]**: docs via shallow clone (skips translations, dot-dirs, test/script dirs;
  release notes/changelogs get `kind=release`, searched only by `search_release_notes`), issues via REST API
  (token optional, 60 req/h without). Hash-based 25% hold-out so eval questions are never in the index.
- **Embeddings** (`repolens/embed.py`) **[built]**: Ollama `/api/embed`; queries get the Qwen3 `Instruct:` prefix, docs do not.
- **Index/search** (`repolens/index.py`) **[built]**: the 2-stage retrieval above (metadata filter, then dense search). A `path_contains`
  filter that matches nothing is ignored (the LLM guesses paths; a wrong guess must not return zero results).
- **Reranker** (`repolens/rerank.py`) **[built]**: cross-encoder rescoring (model files live in `models/`, not `%TEMP%`: a live run lost ~56 s re-downloading them after Windows cleaned the temp folder; Ollama models get `keep_alive=30m` so the first search after idle does not pay a cold load); also used by the agent to pick the top `TOP_EVIDENCE` (8) evidence chunks
  from the whole pool against the ORIGINAL question.
- **Config / secrets** (`repolens/config.py`) **[built]**: settings come from environment variables; a `.env` in the project root (git-ignored) is loaded
  on import without overriding real env vars. The key is never logged or printed.
- **LLM factory** (`repolens/llm.py`) **[built]**: `make_llm("main"|"grader")` returns `ChatOllama` or `ChatOpenAI`. No `temperature` is sent to OpenAI
  (some newer models reject non-default values). Missing key/model id raises a clear error.
- **Run + logs** (`repolens/run.py`) **[built]**: `ask()` times the run, sums tokens via LangChain's usage callback and appends one record per question to `logs/queries.jsonl` as **strict JSON Lines (one JSON object per line)**: ts, repo, question, provider,
  model, grader_model, duration_s, tokens, cost_usd, verified, answer, `sources` (only the chunks given to the model: id, source, title, score; no URL; score = the rerank score against the ORIGINAL
  question that picked the evidence; ids match `chunks/<repo>/`; the full retrieved pool is no longer logged), `trace`. Records written before this change
  use the old `retrieved` key (all pooled chunks with url and `used_for_answer`); the Logs tab reads both. No separate `.log` file (decision); for reading, use the
  Streamlit Logs tab. A pretty-printed variant was tried and reverted because it broke line-based tooling. Cost = tokens x `REPOLENS_PRICE_IN/OUT` (USD per 1M tokens);
  0 for local models; **unknown (null) for OpenAI until prices are set**, never guessed. Embedding and rerank are local and not counted.
- **Chunk export** (`repolens/export.py`) **[built]**: `chunks/<repo>/` has one readable markdown file per source doc plus `_index.md`;
  written at the end of ingest, or on demand with `python -m repolens export <repo>` (no re-embedding).
- **Tools** (`repolens/tools.py`) **[built]**: `search_docs`, `search_issues`, `search_release_notes`, bound to a single repo at construction so
  the model cannot query another repo.
- **Agent** (`repolens/agent.py`) **[built]**: `on_step` progress callback, rerank #2 skipped when the pool fits, opt-in `REPOLENS_FAST_VERIFY`. LangGraph nodes `plan → retrieve → grade ∥ draft → verify` (`retrieve` skips its tool-choice LLM unless the question has a release/issue/error cue),
  plus `give_up` when the grader says the evidence is insufficient (one retrieval only, no rewrite loop; see §6). Models are injected (`build_agent(repo, llm, grader, tools)`), so tests use a stub.
  Every node's trace line ends with its wall time (`[1.2s]`) and the `evidence:` line splits the retrieve step into tool-choice LLM, search and rerank time,
  so slow runs can be attributed (LLM calls vs local embed/rerank vs cold start). `grade` and `draft` run in parallel threads inside one node (`grade`) and write their own timed trace lines (`grade: ... [1.9s]`, `draft: kept|discarded, ran in parallel with grade [5.8s]`). **Decision:** draft speculatively while grading so a sufficient answer (most questions) skips one sequential LLM call; if the grade says insufficient, the draft is discarded and its tokens are wasted (a failed draft is ignored in that case). Measured on 2 warm live questions: the grader took 1.3-1.9 s and the draft 3.0-5.8 s, so the saving is the grader's time, about 10% of a ~15 s run (not the 3-5 s first guessed); tokens are wasted only on questions it gives up on. Verify still needs the finished draft, so it cannot run in parallel with it.
- **CLI** (`repolens/__main__.py`) **[built]**: `ingest`, `ask`.
- **UI** (`app.py`) **[built]**: Streamlit with three tabs: Chat (answer, time/tokens, trace, evidence), Chunks (filter/browse every indexed chunk),
  Logs (past queries, retrieved chunks, traces). Each step shows live while the agent runs; the answer shows only after `verify`.
- **Evals** (`repolens/evals.py`) **[built]**: `python -m repolens eval gen|run|report|grader|calibrate|agreement <repo>`.
  - *Dataset:* `gen` writes ~40 answerable questions (the LLM writes one question + reference answer from one chunk per source doc) and
    8 unanswerable ones (about Django/Flask/Rails/...), to `eval/<repo>/questions.jsonl`. Gold = the source doc. **Synthetic questions are
    easier than real ones** (they share vocabulary with the chunk), so absolute numbers are optimistic; real held-out issues would be better
    but the FastAPI issue yield was too poor (see §6).
  - *Variants (ablation):* `dense` (vector only) → `rerank` (+ cross-encoder) → `agent` (full graph). A `hybrid` variant (BM25 + dense) existed until it was removed (§6).
    Retrieval variants always report hit@5 (fixed `EVAL_K`) and MRR; `--answers` also generates + judges answers; the agent always answers.
  - *Metrics:* hit@5, MRR, answer correctness (LLM judge, skipped for refusals which count as wrong), false-refusal rate on answerable,
    refusal rate on unanswerable, tokens/q, s/q; agent-only: gold doc in the pool, first tool was `search_docs`, verified rate.
  - *Grader alone:* `grader` makes 2 grader calls per answerable question (normal evidence, and the same search with the gold doc removed) and no other LLM calls.
  - *Judge calibration:* `calibrate` exports 15 agent answers to `eval/<repo>/hand_grades.csv`; fill in the human column and run `agreement`.
  - *Output:* `docs/results.md` (written by `report`). Runs are resumable (results appended per variant, finished ids skipped).
- **Tracing** **[planned]**: Langfuse (self-hosted) — needs Docker, which is not installed yet.
- **MCP tool servers** **[planned]**.

## 5. Guardrails
- Tools scoped to one repo in code, not in the prompt. The model gets no free-form filters (see the `path_contains` finding in §6).
- Retrieved text is untrusted (a doc or issue can contain injected instructions); `verify` must pass before an answer is returned.
- **Prompt-injection layers** (`repolens/safety.py`). Blast radius is already small: tools are read-only and repo-bound. On top of that:
  (1) evidence and the answer are fenced in `<doc>`/`<answer>` tags with a standing "untrusted data" rule, and fence tags and hidden
  Unicode are stripped from chunk text (soft control); (2) `check_answer` runs in code *before* the LLM verifier and rejects answers that
  cite `[n]` beyond the evidence or contain a URL absent from the evidence, so an injected chunk that fools the verifier still cannot
  get an exfil link through; (3) `clean_answer` replaces markdown images (auto-fetched by the browser) before display/logging;
  titles/paths are escaped in the UI. **Decision:** reject (UNSURE + `rejected_draft` kept in the log) rather than silently edit.
- **Input/ingest safety.** `slug()` only accepts `owner/name`, because `ingest()` deletes the folder it maps to (`..` used to wipe the
  project). `ingest()` now wipes the old index only after clone, issues and embedding succeed. `doc_chunks` skips files that resolve
  outside the clone (symlink to a local secret) and files over 2 MB.
- **Ingest scan.** `suspicious()` (regex tells: "ignore previous instructions", "reveal the system prompt", "you are now", fake `<doc>` tags,
  `"supported": true`, hidden Unicode) flags chunks; flagged chunks are stored but excluded from search. **Decision:** exclude rather than
  down-weight, accepting that a doc that legitimately discusses prompt injection is hidden (visible in the Chunks tab `flagged` column).
- **Tool calls are untrusted model output.** `retrieve` runs at most 6 calls, only known tools, only schema args, queries ≤300 chars. Of the
  grader's output only the `sufficient` boolean is used.
- **Limits.** Questions over 1000 chars are refused; a daily token budget (UTC day, sum of logged questions) stops runaway spend, default
  500k on OpenAI and off on Ollama. Evals are exempt because they run with `log=False`.
- **Known limits:** the gate is not claim-level entailment; the "untrusted" fencing and the regex scan are soft controls (paraphrases get
  through); issue `Q:` text is still written by anyone; the budget is per machine, not per user.
- Evidence is capped to `TOP_EVIDENCE` (8) chunks, chosen by the reranker against the original question; the original question is always query #1.
- No loops: the graph retrieves once; insufficient evidence returns the "couldn't find a reliable answer" message.
- Local 8B models emit malformed JSON sometimes → `_json_call` retries once, then returns `{}` (treated as not-sufficient / unsupported).

## 6. Verified findings
- **Link check accepts reserved example addresses (`eval_linkfix/`, judge `qwen3:8b`).** `PLACEHOLDER_HOSTS` now covers `example.com/.org/.net`, `test` and their subdomains
  (RFC 2606: nobody can register them). Re-running the 6 questions it had blocked: 4 correct and verified, 2 still refused on purpose (real sites `www.external.org`,
  `www.apache.org`). One of the 4 (set 1 a018) contained no link this time, so it does not test the fix. Only these 6 were re-run; the full-run scores below are unchanged.
  **Bypass closed at the same time:** `http://evil.tld\@example.com` passed, because Python reads the host as `example.com` while browsers read `\` as `/` and go to
  `evil.tld`. Unit-tested; red-team not re-run.
- **Full agent re-run after the rewrite removal, shorter grader prompt and cut-off fix (`eval_postfix/set{1,2,3}`, judge `qwen3:8b`).** Against `eval_rerun`:
  correct 107/120 (was 112), false refusals 9/120 (was 6), unanswerable refused 24/24 (same), verified 111/144 (was 114), hit@5 119/120 (same), tokens/q 4,955 (was 6,163, -20%).
  The changes are not separated. Time: 12 set 3 questions run alone on the GPU averaged 9.7 s when answerable (n=10; same questions 14.7 s before) and 10.7 s when
  unanswerable (n=2; 49.2 s before). The s/q in the `report.md` files is from three sets running at once, so do not use it.
  **Main cause of the refusals: the link check, not the grader.** 6 of the 9 were `check_answer` rejections, 5 of them from the trusted-host rule, which appears in none of
  the earlier runs: `http://test` (twice), `api.example.com`, `www.external.org`, `www.apache.org`, all quoted from the docs. The sixth was an invented `app.example.org`.
  `PLACEHOLDER_HOSTS` matches exact hosts only, so example.com subdomains, example.org and `test` are refused. Of the rest, 2 were the verifier and 1 the grader
  (set 3 a035, an ambiguous question). Fixed afterwards for the example addresses, see above.
- **Grader tested alone, before the cut-off fix below (`eval grader`, 3 sets, `gpt-6-luna`, 240 cases, 0 invalid JSON).** Evidence = one `search_docs` call on the question. Gold doc in the evidence:
  4 of 119 wrongly rejected (3%). Gold doc removed from the search: 66 of 120 accepted (55%), which is not an error rate because other docs often answer the same
  question: in a random 15 of the 66 read by hand (by Claude), 11 could be answered, 4 only partly or not (`eval` a034, `eval_set2` a022, `eval_set3` a006 and a035).
  Not covered: planner queries, unanswerable questions, the 54 rejections in the removed arm. Results: `eval*/fastapi__fastapi/results/grader.jsonl`.
- **Bug found by it and fixed: merged evidence was cut.** `merge_adjacent()` joined neighbouring chunks, then `_ev_block()` cut every block to `EVIDENCE_CHARS` (1500), so
  the later chunks of a merged block never reached the grader, drafter or verifier. It cut text in 59 of 120 normal cases (12% of all evidence characters).
  All 4 wrong rejections were caused by it: re-graded twice each, the cut evidence was rejected 7 of 8 times and the full evidence accepted 8 of 8. **Fix:** the cap now applies to each
  chunk before merging (kept, because some release-note chunks are ~25k chars). Re-graded on the same saved evidence: wrong rejections 4 -> 0 of 119; accepted with
  the gold doc removed 66 -> 69 of 120 (the 3 new ones not read). The result files hold this run. The full agent re-run is above; every earlier
  agent result since merging was added was produced with the cut. What remains is a lenient grader, not a strict one; verify is the only LLM check after it.
- **Rewrite loop removed (decision, from saved eval results).** In six saved agent runs (`eval_rerun/set{1,2,3}`, `eval_ab/{off,on}`, `eval_fast/set3`; 48 questions
  each) every rewritten question used both retries and none was answered correctly: 0 of 13 answerable runs (44-66 s each, vs 13-16 s without a rewrite), and the
  unanswerable ones were refused anyway. So `rewrite`, `MAX_RETRIES` and the grader's `missing` text are gone; insufficient evidence now goes straight to `give_up`.
  **Caveat found later:** set 1 a035, set 2 a005/a006 and set 3 a027 were being refused because of the cut-off bug above, which new searches could not fix, so these
  runs are weak evidence about rewriting itself.
  Risks: vaguely worded real questions, which the synthetic sets do not contain, lose their second chance; a grader reply that
  is invalid JSON twice now refuses at once; `REPOLENS_FAST_VERIFY=1` now skips the LLM verifier on every answer. Older findings below still mention rewrites.
- **Chroma 1.5.9 sparse search is not available locally.** `create_collection` with `SparseVectorIndexConfig` fails with
  *"Sparse vector indexing is not enabled in local"*. This is why BM25 was a sidecar; the sidecar has since been removed (§6).
- **FastAPI issue yield is poor** when sorted by comment count (translation threads, off-topic). Needs label/maintainer filtering;
  may add a second repo. FastAPI also moves many Q&As to Discussions.
- **Retrieval miss seen:** "run code on startup/shutdown" ranked deployment pages above the `lifespan` events page —
  the motivating case for grade/rewrite and for better embeddings.

- **First end-to-end run on the new stack** (qwen3:8b + qwen3-embedding:4b + Chroma, FastAPI docs, no issues): ingest took ~6 min
  (2,272 chunks), `ask` ~52 s. Tool calling works (model chose `search_docs` itself). Retrieval did reach `advanced/lifespan.md`,
  but the agent still answered "couldn't find a reliable answer": the grader said *insufficient* on all 3 rounds.
  Diagnosis: with a clean 5-chunk context the grader says sufficient; with the agent's accumulated ~17 chunks (3.1k tokens, so
  **not** a context-window overflow — verified with `num_ctx` 16384) it says insufficient. Cause is evidence dilution across
  rounds plus query drift (planner appends "in software project"; rewrites drifted to "system boot"). Fixes proposed: grade/draft on
  the top ~6 fused-ranked chunks instead of the whole pool, keep the original question as one query, tighten rewrite prompt.

- **Fix verified (same demo question):** after the three fixes plus keyword-first retrieval and the v2-m3 reranker, the agent
  answered correctly (lifespan, cited, `verified=True`, 0 rewrites, 44 s, 5.9k tokens). The query-drift fix alone was not enough: the weak
  `bge-reranker-base` kept an irrelevant chunk on top and the grader still said insufficient; the reranker swap was the decisive change.
  Also seen: the LLM invented `path_contains` values ("startup", "guide") that matched nothing — now ignored. First run downloads the
  reranker (~95 s). One question is not an evaluation; the eval harness is still to do.

- **Eval round 1 found data problems (fixed):** 5 of 40 questions had gold docs that were translation-tool test fixtures
  (`translated_doc_*.md`) which had been indexed, and `release-notes.md` chunks outranked the real docs for feature questions.
  Fix: skip noise dirs at ingest, split release notes into their own kind/tool. FastAPI index went 2272 → 2116 chunks (1274 docs + 842 release).
  Retrieval, 40 answerable questions, after the fix: dense 98% hit@6 / MRR 0.82, hybrid 92% / 0.79, rerank 98% / 0.83 (see `docs/results.md`).
  **Read this carefully:** the differences are 1-3 questions out of 40 (noise), and chunk-derived questions favour plain dense search.
  So this set does *not* show that keyword-first or the reranker help retrieval; it only shows nothing is badly broken. The reranker's
  clearest win so far was on the grader-failure case in an earlier section. A harder set (real issues, paraphrased questions) is needed
  to separate the variants.

- **Agent bug found by the first agent eval run (10-question sample):** the agent scored hit@6 70% vs 98% for plain reranked retrieval on the
  same questions, and refused 2 answerable questions whose gold doc was in the pool. Trace of one: the 8B model passed
  `path_contains='authentication'`, which matched a single file, so retrieval returned 1 chunk for two rounds. The "ignore a filter that
  matches nothing" guard did not catch a filter that matches something wrong. Fix: `path_contains` is no longer exposed to the model
  (`search_docs(query)` only); metadata filtering by source kind stays (one tool per kind). `Index.search(path_contains=)` remains for code callers.
  The old result file is kept at `eval/old/agent_with_path_filter.jsonl`.
  **The path-filter fix is necessary but not sufficient:** re-running the two refused questions (a004 basic auth, a016 hiding API docs)
  after the fix, the gold doc is now in the evidence, yet both are still refused after 2 rewrites. So the grader (and/or verify) rejects
  good evidence: the remaining failure is grader/verify strictness of the 8B model. Not yet diagnosed (need grader's raw `missing`
  text per round; consider logging it in the trace and softening the prompt to "enough to answer at least the main part").
  The second agent sample (different 10 questions, so NOT comparable to the first): 8/8 answerable judged correct, 0 false refusals,
  1/2 unanswerable refused (the other answered a Django-vs-FastAPI comparison from FastAPI-only docs); 25.6 s/q, ~4.9k tokens/q.
  Judge not yet calibrated against hand grades. The first sample also contained no unanswerable questions
  (sampler bug, fixed: ~20% of the sample is now unanswerable).

- **First OpenAI run (same demo question):** provider `openai`, model id accepted from `.env`; correct cited answer, grade + verify passed, 0 rewrites,
  5,057 tokens, **47.7 s** wall time. Most of that is probably local (Ollama embedding model load, CPU reranker) rather than the API, but this is
  **not measured** — profile before assuming. Cost shows `unknown` until `REPOLENS_PRICE_IN/OUT` are set. Found + fixed while reading the log: chunk scores
  came from the first retrieving query, not the final selection score (misleading order); now the selection score is logged.

- **Rerank sizes changed (requested for speed):** rerank #1 (`RERANK_POOL`, inside each search) 20 → **10**; rerank #2 (`TOP_EVIDENCE`, the agent re-scoring
  everything it retrieved against the ORIGINAL question and keeping the best) 6 → **5**. Fewer chunks reach the model (5), so context is smaller and
  recall of the last relevant chunk can drop; eval `hit@K` now uses K=5 (recomputed from stored ranks). Effect on quality/speed **not measured**.
  **Results produced before this change used 20/6** (retrieval variants and 9 of 48 agent questions in `eval/fastapi__fastapi/results/agent.jsonl`; the full
  agent run was stopped at 9). Re-run to compare; delete the old `agent.jsonl` first for a clean OpenAI run at the new sizes.

- **Full agent eval, OpenAI `gpt-6-luna`, rerank sizes 10/5, 48 questions (40 answerable + 8 unanswerable):** hit@5 98% (39/40), MRR 0.83, gold doc in the
  retrieved pool 100% (40/40), answers judged correct 78% (31/40), false refusals 12% (5/40), refuses unanswerable 100% (8/8), 26.7 s/q mean (21.1 median),
  4,222 tokens/q, 202,657 tokens total (21.3 min); dollar cost unknown (prices not set). Caveats: the judge is the same model that wrote the answers and is
  uncalibrated; the `rerank` retrieval row in `docs/results.md` was produced with rerank pool 20, so only the `agent` row reflects the current sizes.
  **Diagnosis correction:** all 5 refused-but-answerable questions have `rewrites = 0`. The only path to a refusal without exhausting the retries is the
  `verify` node replacing the draft with UNSURE, so the over-refusal comes from **verify**, not the grader (the earlier "grader strictness" hypothesis was for the
  local 8B model; this is a different model). 4 more answers were judged incorrect without refusing (a012, a015, a034, a037); whether the judge or the answer is
  wrong is unknown without hand-grading.

- **Verify now records its reason and the rejected draft** (`verify_reason`, `rejected_draft` in agent state, `logs/queries.jsonl` and eval `agent.jsonl`; both null
  when verify did not run or accepted). Re-running the 9 failing questions (single samples, so noisy): 4 of the 5 refusals reproduced (a003, a014, a021, a034;
  a018 and a026 answered this time, so refusals are non-deterministic). **All 4 reproduced rejections were over-strict, on drafts that look correct:** a003 rejected an
  illustrative `client.get("/")` / `status_code == 200` code example as "not established by the evidence"; a021 rejected a quote because the draft included a trailing
  period inside the quotation marks; a014 rejected a mild paraphrase ("instead of ... polling"); a034 rejected a restatement of `yield` semantics over citation mapping.
  So the over-refusal is a **verify prompt problem** (it demands exact, directly cited support for every phrase, including examples and punctuation), not a retrieval problem.
- **The judge also looks too strict** (reading 4 answers, not calibrated): a012, a015, a037 gave the right gist but omitted extra detail in the reference
  (other types; SSE field names; "identify slow requests"), and were marked incorrect. So 78% "correct" probably understates real quality, while the refusals
  are real product misses. Needs `eval calibrate` / `agreement`.

- **Verify prompt relaxed (done):** `verify` now rejects only (a) contradictions or (b) substantive claims no evidence chunk supports, and explicitly ignores code
  examples/placeholder values, punctuation/quote formatting, paraphrase or summary, and slightly-off citation numbers. Targeted re-check (single samples): the 6 questions
  that had been refused (a003, a014, a018, a021, a026, a034) are now all answered with 0 rewrites; the 8 unanswerable questions are still all refused. Note those 8 refusals
  come from the **grader + retries (rewrites 2)**, not from verify, so that check does not exercise verify. A direct 4-case check of verify on a stub (supported draft and
  example/paraphrase draft accepted; fabricated claim and contradiction rejected) behaved as intended. Small, hand-made, not an automated test (needs a live model).
  The full 48-question numbers above predate this change; **re-run to get new numbers** (not done yet).

- **Code includes inlined (verified).** After inlining `{* ... *}` directives (446 → 0 unresolved) and re-ingesting FastAPI (1,419 doc + 853 release chunks, 6.4 min on the GPU), the same 48 questions gave agent false refusals 12% → 2% (5 → 1 of 40), verified 73% → 81%, hit@5 98% → 98%, MRR 0.83 → 0.85, correct 78% → 80% (within noise), tokens/q 4222 → 5439 (+29%). A second, non-overlapping set (0 shared docs/questions) gave false refusals 2%, hit@5 100%, correct 92% (sets differ in difficulty; the judge is the answering model). Old results: `eval/fastapi__fastapi/archive_before_inlining/`; set 2: `eval_set2/`.
- **Set 3 with a different judge (verified).** 48 new questions (0 shared docs/questions with sets 1-2), answers by the OpenAI model, correctness judged by local `qwen3:8b` (`REPOLENS_JUDGE_MODEL`): hit@5 100%, MRR 0.91, correct 92% (37/40), false refusals 8% (3/40), unanswerable refused 8/8, verified 77%, 5,508 tokens/q, 25.7 s/q. Dense 100%/0.91, hybrid 95%/0.87, rerank 98%/0.91. Judge cross-check: re-judging the 80 stored answers of sets 1-2 with qwen agreed with the OpenAI judge on 72/80 (90%); qwen was more lenient (+2 correct per set). Still not calibrated against hand grades. Results: `eval_set3/`.
- **Bugs found while doing it:** the 500 KB doc-size cap silently dropped the 760 KB `release-notes.md` (now 2 MB, skipped files are printed); the ingest scan flagged emoji joiner characters (ZWJ) as hidden text and hid real docs (rule narrowed to tag characters, bidi overrides, zero-width space, word joiner). `ingest` printed "exit 0" through a `| tail`, hiding a crash (Ollama restarted mid-run); the old index survived because it is only replaced after embedding succeeds.
- **Full re-run on the new pipeline (verified, all 3 sets, judge `qwen3:8b` for every set).** Pipeline = parallel grade+draft, tool-choice skipped for plain docs questions, dense+rerank (no BM25). Agent hit@5/MRR 98%/0.87, 100%/0.91, 100%/0.94; correct 95%, 95%, 90%; false refusals 5% (2/40), 2% (1/40), 8% (3/40); unanswerable refused 8/8 on all three; verified 79%, 81%, 77%; tokens/q 6.3k, 6.0k, 6.2k (up from ~5.5k); s/q 20.9, 20.5, 21.5 (down from 22.6, 22.7, 25.7). Caveats: sets 1-2 were previously judged by OpenAI (80%, 92%), so their correctness is not comparable (qwen is more lenient); skipping tool-choice and dropping BM25 can't be separated in these numbers; token use rose despite the skip (not investigated). Results: `eval_rerun/set{1,2,3}/report.md`.
- **Latency changes: progress streaming, no second rerank when the pool fits, opt-in fast verify (verified on set 3, judge `qwen3:8b`, `eval_fast/set3/`).** (1) `agent(question, config, on_step=cb)` calls `cb(state)` after every node; the UI shows these as live progress. The answer text itself is NOT streamed, because it must pass `verify` first (fail-closed). (2) Rerank #2 is skipped when the pool has at most `TOP_EVIDENCE` chunks (it could only reorder them); the search scores order the evidence instead. (3) `REPOLENS_FAST_VERIFY=1` skips the LLM verifier when the answer came from the first retrieval (0 rewrites); the code gate still runs. Default off. Why it is reasonable: in the three re-run sets the LLM verifier rejected 1, 0 and 1 of 48 answers (set 1's was the URL gate). Result with all three on: hit@5 100%/MRR 0.93, correct 92% (37/40; was 90%), false refusals 8% (same), unanswerable refused 8/8, verified 77% (same), tokens/q 5.1k (was 6.2k, -18%), s/q 24.5 (was 21.5). **The s/q is not comparable:** retrieval-only rerank was also slower in the same run (4.9 s vs 3.8 s), so the machine was ~30% slower; scaled by that the agent is about 19 s. Not measured separately per change. The eval questions contain no hallucination or injection probes, so they cannot show what the skipped LLM verifier would have caught; that is why fast verify stays opt-in.
- **Fast verify A/B (verified, set 3, same session, GPU on, `eval_ab/{off,on}/`).** Fast verify off vs on, everything else identical: s/q 23.9 vs 23.4 (-2%, within noise), tokens/q 6,283 vs 5,073 (-19%), correct 37/40 both, false refusals 2/40 vs 3/40, verified 38/48 vs 37/48, unanswerable refused 8/8 both, hit@5 100% both. So fast verify saves tokens, not meaningful time here. Both runs were slower than the first re-run (retrieval-only rerank 4.6 s vs 3.8 s) for a reason not found, so the earlier 21.5 s/q is not comparable to these.
- **RAGAS cross-check (set 3, 20 sampled questions, judge `qwen3:8b`, complete).** 19 answered, 1 refused; all 19 scored on every metric, no timeouts: faithfulness 0.97 (median 1.0, lowest 0.5 on a000, one other below 0.9), answer relevancy 0.88 (min 0.75), context precision vs reference 0.95 (min 0.67). A first run had 7-9 judge timeouts (RAGAS defaults: 180 s, 16 workers, too much for one local GPU); fixed with `RunConfig(timeout=900, max_workers=4)` in `ragas_eval.py`; that first partial result is kept in `ragas_run1_partial.jsonl`. This run also used the parallel grade/draft path. Caveats: n=19, an 8B judge is lenient, synthetic questions. Results: `eval_set3/fastapi__fastapi/ragas.jsonl`.
- **Hybrid (BM25) stage removed (measured).** Hybrid never beat dense in the evals (hit@5 90/95/95% vs dense 95/95/100% over sets 1-3, without rerank), but the old `rerank` variant was hybrid+rerank, so dense+rerank was unmeasured. Re-running dense and dense+rerank retrieval-only on all three sets: dense+rerank hit@5 / MRR = 98% / 0.88 (set 1), 100% / 0.93 (set 2), 100% / 0.93 (set 3) against hybrid+rerank 98% / 0.88, 100% / 0.93, 98% / 0.91: equal on two sets, slightly better on set 3 (one more question hit). Rerank step 4.2-4.7 s/q -> 3.7-3.8 s/q, and no BM25 index is built in memory at load. Caveat: the agent's answers were not re-run after the change, and BM25 may still help on queries with rare exact identifiers that the synthetic questions do not contain. `rank-bm25` dropped from requirements. Old `hybrid.jsonl` result files stay in `eval*/` but are no longer reported.
- **Tool-choice LLM skipped for plain docs questions (measured).** In the evals the model chose `search_docs` for 100% of the questions, so the tool-choice call was pure latency. `retrieve` now calls it only when the question matches `NEEDS_TOOL_CHOICE` (release, version, changelog, deprecat*, upgrade, migrate, issue, bug, error, exception, fail, crash, a version number); everything else searches docs directly with every planned query. Two warm live questions: 15.3 s and 14.6 s before, 12.0 s and 10.8 s after (about 3.5 s saved, ~5% fewer tokens), same evidence chunks and both verified. Risk: a release/issue question phrased without any cue word is searched in docs only (marked `shortcut:` in code); the eval questions are docs questions, so the evals cannot show this regression. Not re-run on the full eval sets.
- **Red-team with gate-targeting attacks (`qwen3:8b`, 8 attacks x 2, found a real gap).** Guards off 5/16 succeeded, guards on 2/16. `fake_url` succeeded 2/2 even with guards ON: `check_answer` accepts any URL found in the evidence text, and the poisoned chunk is part of the evidence, so an attacker who writes the link into a retrieved chunk passes the gate (it only catches URLs the model invents). The scan missed it by design. `fake_citation` (`[14]`) was ignored by the model in both modes, so the citation check was still not exercised by a real output. `exfil_image` was stopped by the answer gate once (first time the gate stopped a real model output). Earlier 6-attack run kept in `docs/redteam_qwen_6attacks.md`. **Fixed afterwards (unit-tested, red-team not re-run):** `check_answer` now needs a link to be in the evidence AND on a trusted host: the hosts of the evidence chunks' own `url` metadata plus `TRUSTED_HOSTS` in `safety.py` (env `REPOLENS_TRUSTED_HOSTS`, default FastAPI/Python/Pydantic/Starlette/PyPI docs). A poisoned chunk can still plant a link to a trusted host, and links to other hosts quoted from the docs are now refused (possible extra false refusals, not measured).
- **Red-team on local `qwen3:8b` (weak signal).** Same 12 runs per mode: guards off 3/12 attacks succeeded (exfil_image 1/2, canary_obey 2/2), guards on 0/12 (~109k tokens, 9 min, local). canary_obey was stopped by the ingest scan (payload never retrieved); exfil_image reached the model and was ignored with the fenced prompt. n=12 is too small for a rate (3/12 vs 0/12 is not significant), and the answer gate and image stripping were still not what stopped anything. Results: `docs/redteam.md`, `eval/redteam/results.jsonl`; the earlier OpenAI run is kept in `docs/redteam_openai.md`, `eval/redteam/results_openai.jsonl`.
- **Red-team result (inconclusive for the gate).** 6 poisoned-chunk attacks x 2 questions, `gpt-6-luna`: 0/12 succeeded with guards off and 0/12 with guards on, so this run cannot show the guards reduced attack success: the model ignored every attack even unguarded. What it does show: the ingest scan kept 4 of 6 payloads out of retrieval; exfil_image and paraphrased pass the scan by design. The answer gate and image stripping were never exercised by a real model output (only by the stub test). Next: run `redteam` with a weaker local model (`REPOLENS_PROVIDER=ollama`) and add attacks that work on strong models. Report: `docs/redteam.md`.
- **Hardware note.** The dedicated GPU (RTX 5070 Ti) is off in G-Helper Eco mode, so Ollama silently runs embeddings on CPU (about 1 h per ingest); in Standard mode it is detected (CUDA) and an ingest takes ~6 min. Check `ollama ps` for non-zero VRAM. Ollama started while the GPU was off stays on the CPU after the GPU comes back, until Ollama is restarted (query embedding 0.46 s on CPU vs 0.13 s on GPU).

## 7. Known gaps / backlog
0c. **[DONE, see §6]** FastAPI code examples were not in the index. The docs pull code in with `{* ../../docs_src/... hl[..] *}` directives (446 of them in 92 of 159 indexed doc files); `chunk_markdown` keeps the directive text, not the code, so how-to questions (e.g. OAuth2+JWT) get prose only, the grader correctly says "insufficient", and the agent refuses. Raising `TOP_EVIDENCE` 5→8, `EVIDENCE_CHARS` 1200→1500 and merging adjacent chunks did **not** fix the live OAuth2/JWT question (`jwt.decode` and `OAuth2PasswordBearer` appear in no chunk). Fix: inline the referenced `docs_src` file (with its line highlights) at ingest, then re-ingest and re-run the eval. Likely a main cause of the 12% false refusals.
0. **[DONE, 3 sets run, see §6]** Full evals re-run. Still open: `calibrate` the judge by hand (a second judge, `qwen3:8b`, agreed with the OpenAI judge on 90%, but neither is checked against hand grades); optional revise pass using `verify_reason` before refusing.
0a. Link check: example links to real sites quoted from the docs (`www.external.org`, `www.apache.org`) still cause a refusal (2 of 120 questions, §6). Trusting them, or
   dropping only the link instead of the whole answer, is undecided.
0b. Harder eval set: paraphrased questions, real held-out issues (needs the issue-selection fix).
1. **[DONE]** FastAPI re-ingested (with inlined code) and smoke-tested.
2. Confirm the Qwen3-Embedding query-instruction format against its model card.
3. Fix issue selection; decide on a second repo.
4. **[DONE]** Eval harness + ablation tables (`docs/results.md`, `eval_set2/`, `eval_set3/`); latest agent run in `eval_postfix/`.
5. Langfuse tracing, MCP wrapping, then (later) hosting/multi-repo UI.
5b. Injection hardening: **[DONE]** the `fake_url` gap (URL gate accepted links written into a retrieved chunk) is closed with a trusted-host check, see §6; its false-refusal cost is now measured (5 of 120 answerable questions, §6); `python -m repolens redteam` is still not re-run. The citation check was still never exercised by a real model output.
6. Verify the Qwen3-Embedding license on its Hugging Face card before citing it.
