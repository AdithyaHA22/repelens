"""Chat model factory: local Ollama or OpenAI, chosen by REPOLENS_PROVIDER."""
import os

from .config import GRADER_MODEL, MODEL, OLLAMA_KEEP_ALIVE, PROVIDER


def make_llm(role: str = "main", temperature: float | None = None):
    """role: "main" (plan/tools/draft) or "grader" (grade/verify/judge: deterministic)."""
    model = GRADER_MODEL if role == "grader" else MODEL
    if PROVIDER == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("REPOLENS_PROVIDER=openai but OPENAI_API_KEY is not set in this process's environment")
        if not model:
            raise RuntimeError("REPOLENS_PROVIDER=openai: set REPOLENS_MODEL to the exact OpenAI model id")
        from langchain_openai import ChatOpenAI
        # temperature is not sent: some newer OpenAI models reject anything but the default
        return ChatOpenAI(model=model)
    if PROVIDER != "ollama":
        raise RuntimeError(f"unknown REPOLENS_PROVIDER {PROVIDER!r} (use ollama or openai)")
    from langchain_ollama import ChatOllama
    t = 0 if role == "grader" else temperature
    return ChatOllama(model=model, reasoning=False, keep_alive=OLLAMA_KEEP_ALIVE, **({} if t is None else {"temperature": t}))
