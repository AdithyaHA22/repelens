# Eval results — fastapi/fastapi

48 synthetic questions (see `eval_set2/fastapi__fastapi/questions.jsonl`). hit@5 = gold source doc in the top 5 results (recomputed from each stored rank, so results saved with a larger cutoff stay comparable); MRR = mean reciprocal rank of the gold doc. Answer correctness is judged by `openai:gpt-6-luna` (the model that also writes the answers, so treat as noisy; run `calibrate`/`agreement` against hand grades). Blank answer columns mean that variant was run retrieval-only.

| variant | hit@5 | MRR | answer correct | false refusals | refuses unanswerable | tokens/q | s/q |
|---|---|---|---|---|---|---|---|
| dense | 95% (38/40) | 0.88 | n/a | n/a | n/a | n/a | 2.4 |
| hybrid | 95% (38/40) | 0.87 | n/a | n/a | n/a | n/a | 2.5 |
| rerank | 100% (40/40) | 0.93 | n/a | n/a | n/a | n/a | 4.1 |
| agent | 100% (40/40) | 0.88 | 92% (37/40) | 2% (1/40) | 100% (8/8) | 5481 | 22.7 |

Agent: gold doc in retrieved pool 100% (40/40); first tool was `search_docs` 100% (48/48); verified 81% (39/48); mean rewrites 0.38.
