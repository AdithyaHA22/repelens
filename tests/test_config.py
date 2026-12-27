import os

from repolens.config import load_dotenv


def test_dotenv_loads_values_and_real_env_wins(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# comment\nRL_A=plain\nRL_B=\"quoted\"\nexport RL_C='single'\n\nRL_D=keep\nbadline\n", encoding="utf-8")
    monkeypatch.setenv("RL_D", "from-shell")
    for k in ("RL_A", "RL_B", "RL_C"):
        monkeypatch.delenv(k, raising=False)
    load_dotenv(f)
    assert (os.environ["RL_A"], os.environ["RL_B"], os.environ["RL_C"]) == ("plain", "quoted", "single")
    assert os.environ["RL_D"] == "from-shell"
    for k in ("RL_A", "RL_B", "RL_C"):
        os.environ.pop(k, None)


def test_missing_dotenv_is_fine(tmp_path):
    load_dotenv(tmp_path / "nope.env")


def test_reranker_model_is_cached_outside_temp(monkeypatch):
    from repolens import rerank
    seen = {}
    monkeypatch.setattr(rerank, "TextCrossEncoder", lambda name, **kw: seen.update(name=name, **kw))
    rerank._model.cache_clear()
    rerank._model()
    rerank._model.cache_clear()
    assert seen["cache_dir"] == str(rerank.MODEL_CACHE) and "temp" not in seen["cache_dir"].lower()


def test_embed_asks_ollama_to_keep_the_model_loaded(monkeypatch):
    from repolens import embed
    sent = {}
    class R:
        def raise_for_status(self): pass
        def json(self): return {"embeddings": [[0.0]]}
    monkeypatch.setattr(embed.httpx, "post", lambda url, json, timeout: sent.update(json) or R())
    embed.embed_query("q")
    assert sent["keep_alive"] == embed.OLLAMA_KEEP_ALIVE
