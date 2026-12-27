# Project rules

- `docs/architecture.md` and `docs/mapping.md` must be updated in the same change as any code change
  (new/moved/renamed/removed file, function or component; new decision or finding).
- Before searching the tree for where something lives, read `docs/mapping.md` first.
- Chat LLM is switchable (`REPOLENS_PROVIDER`): local Ollama (default) or OpenAI (the user's own key, read from `OPENAI_API_KEY` in the environment; never write keys to files, logs or chat).
  Embeddings and the reranker stay local. Hosting/deploy is out of scope until local works.
