from langchain_core.tools import tool

from .index import get_index


def make_tools(repo: str):
    """Tools are bound to one repo here, so the model can never query another repo's index."""
    ix = get_index(repo)

    def fmt(hits):
        return [{k: h[k] for k in ("id", "source", "title", "url", "text", "score")} for h in hits]

    @tool
    def search_docs(query: str) -> list[dict]:
        """Search the project's documentation and README. Use for how-to and concept questions."""
        # No path filter is exposed to the model: eval traces showed the 8B model guessing paths like "authentication"
        # that matched a single file and starved retrieval. Index.search(path_contains=) still exists for code callers.
        return fmt(ix.search(query, k=5, kind="docs"))

    @tool
    def search_issues(query: str) -> list[dict]:
        """Search past closed GitHub issues that have a maintainer answer. Use for bugs, errors and edge cases."""
        return fmt(ix.search(query, k=3, kind="issue"))

    @tool
    def search_release_notes(query: str) -> list[dict]:
        """Search release notes / changelog. Use only for questions about versions, what changed, or when a feature was added."""
        return fmt(ix.search(query, k=3, kind="release"))

    return [search_docs, search_issues, search_release_notes]
