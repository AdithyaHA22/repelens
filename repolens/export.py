"""Write the indexed chunks to chunks/<repo>/ as readable markdown, one file per source document."""
import shutil

from .config import CHUNKS_DIR, slug
from .index import collection


def export_chunks(repo: str) -> int:
    got = collection(repo).get(include=["documents", "metadatas"])
    out = CHUNKS_DIR / slug(repo)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    by_source: dict[str, list] = {}
    for i, doc, m in zip(got["ids"], got["documents"], got["metadatas"]):
        by_source.setdefault(m["source"], []).append((int(i), doc, m))
    for source, items in by_source.items():
        parts = [f"# {source}\n\n{items[0][2]['url']}\n"]
        for i, doc, m in sorted(items):
            parts.append(f"\n---\n## chunk {i} — {m['title']}  ({m['kind']}, {len(doc)} chars)\n\n{doc}\n")
        (out / (source.removesuffix(".md").replace("/", "__").replace("#", "issue_") + ".md")).write_text("".join(parts), encoding="utf-8")
    index = [f"# {repo} — {len(got['ids'])} chunks in {len(by_source)} sources\n"]
    index += [f"- {s} ({len(v)} chunks)" for s, v in sorted(by_source.items())]
    (out / "_index.md").write_text("\n".join(index), encoding="utf-8")
    return len(got["ids"])
