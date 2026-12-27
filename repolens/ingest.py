"""Index a public GitHub repo: docs (git clone) + answered closed issues (GitHub API)."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

from .chunk import chunk_markdown
from .embed import embed_docs
from .index import collection
from .config import repo_dir
from .safety import suspicious

LANGS = {"de", "es", "fr", "ja", "ko", "pt", "ru", "zh", "zh-hant", "tr", "uk", "it", "pl", "vi", "id", "ar", "fa", "he", "hi", "sv", "nl", "bn"}
NOISE_DIRS = {"tests", "test", "scripts", "fixtures", "node_modules", "vendor", "examples_tests"}  # not user-facing docs
MAINTAINER = {"OWNER", "MEMBER", "COLLABORATOR"}
MAX_DOC_BYTES = 2_000_000  # FastAPI's release-notes.md is ~760 KB and must be indexed
SKIPPED: list[str] = []  # docs skipped for size or for resolving outside the clone (reported by ingest)
MAX_INCLUDE_BYTES = 40_000
# FastAPI docs pull code in with `{* ../../docs_src/x.py hl[1,3] ln[2:9] title["app/main.py"] *}`; without inlining, the index has no code.
INCLUDE = re.compile(r"^[ \t]*\{\*\s*(\S+)([^}]*?)\*\}[ \t]*$", re.M)
LANG = {".py": "python", ".js": "javascript", ".ts": "typescript", ".json": "json", ".html": "html", ".sh": "bash", ".yml": "yaml", ".yaml": "yaml", ".toml": "toml"}
HELDOUT_PCT = 25  # share of answered issues kept out of the index for evals


def heldout(issue_number: int) -> bool:
    return int(hashlib.md5(str(issue_number).encode()).hexdigest(), 16) % 100 < HELDOUT_PCT


UNRESOLVED: list[str] = []  # directives inline_includes could not resolve in the last run (reported by ingest)


def _lines(code: str, spec: str) -> str:
    """Apply an `ln[1:5,9]` selection (1-based, inclusive; open-ended ranges allowed). Anything unparseable keeps all lines."""
    lines, keep = code.splitlines(), []
    try:
        for part in spec.split(","):
            a, sep, b = part.strip().partition(":")
            lo = int(a) if a.strip() else 1
            hi = int(b) if sep and b.strip() else (lo if not sep else len(lines))
            keep += lines[lo - 1:hi]
    except ValueError:
        return code
    return "\n".join(keep)


def inline_includes(md_path: Path, root: Path, text: str, missing: list | None = None) -> str:
    """Replace each code-include directive with the referenced file as a fenced block. The path is tried relative to the doc's
    folder and each parent up to the clone root; files outside the clone (or over 40 KB) are never read. Unresolved directives are
    left as they are (and appended to `missing`). `hl[...]` highlights are dropped.

    shortcut: highlights are lost and files are inlined whole, so a big example can become several chunks; upgrade if answers cite the wrong part.
    """
    top = root.resolve()

    def repl(m):
        target = None
        for base in [md_path.parent, *md_path.parent.parents]:
            c = (base / m.group(1)).resolve()
            if c.is_file() and c.is_relative_to(top):
                target = c
                break
            if base.resolve() == top:
                break
        if target is None or target.stat().st_size > MAX_INCLUDE_BYTES:
            if missing is not None:
                missing.append(m.group(1))
            return m.group(0)
        code = target.read_text(encoding="utf-8", errors="ignore").rstrip("\n")
        if ln := re.search(r"\bln\[([^\]]*)\]", m.group(2)):
            code = _lines(code, ln.group(1))
        title = re.search(r"title(?:=|\[)\"([^\"]*)\"", m.group(2))
        return (f"`{title.group(1)}`\n\n" if title else "") + f"```{LANG.get(target.suffix, '')}\n{code}\n```"

    return INCLUDE.sub(repl, text)


def doc_chunks(repo: str, root: Path) -> list[dict]:
    out, top = [], root.resolve()
    for p in sorted(root.rglob("*.md")):
        # a repo can ship README.md -> ~/.env; never index anything that resolves outside the clone, or huge files
        if not p.resolve().is_relative_to(top) or p.stat().st_size > MAX_DOC_BYTES:
            SKIPPED.append(p.relative_to(root).as_posix())
            continue
        rel = p.relative_to(root).as_posix()
        parts = p.relative_to(root).parts
        if any(x in LANGS or x in NOISE_DIRS or x.startswith(".") for x in parts[:-1]):
            continue
        # release notes/changelogs match every feature name and drown real docs, so they get their own kind (search_release_notes)
        kind = "release" if re.search(r"release[-_ ]?notes|changelog", p.stem, re.I) else "docs"
        text = inline_includes(p, root, p.read_text(encoding="utf-8", errors="ignore"), UNRESOLVED)
        for head, body in chunk_markdown(text, p.stem):
            if len(body) < 80:
                continue
            out.append({"kind": kind, "source": rel, "title": head, "text": body, "suspicious": suspicious(head + "\n" + body),
                        "url": f"https://github.com/{repo}/blob/HEAD/{rel}"})
    return out


def fetch_issues(repo: str, limit: int) -> list[dict]:
    """Closed issues whose thread contains a maintainer reply. Needs GITHUB_TOKEN for >60 req/h."""
    headers = {"Accept": "application/vnd.github+json"}
    if tok := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {tok}"
    out, page = [], 1
    with httpx.Client(headers=headers, timeout=30) as c:
        while len(out) < limit:
            r = c.get(f"https://api.github.com/repos/{repo}/issues",
                      params={"state": "closed", "per_page": 50, "page": page, "sort": "comments", "direction": "desc"})
            r.raise_for_status()
            batch = r.json()
            if not batch:
                break
            for i in batch:
                if "pull_request" in i or not i["comments"]:
                    continue
                cr = c.get(i["comments_url"], params={"per_page": 100})
                cr.raise_for_status()
                answers = [x["body"] for x in cr.json() if x["author_association"] in MAINTAINER]
                if answers:
                    out.append({"number": i["number"], "title": i["title"], "question": i["body"] or "",
                                "answer": "\n\n".join(answers)[:3000], "url": i["html_url"]})
                if len(out) >= limit:
                    break
            page += 1
    return out


def ingest(repo: str, issue_limit: int = 100) -> None:
    d = repo_dir(repo)  # validates the name before anything touches the disk
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "--depth", "1", "-q", f"https://github.com/{repo}.git", tmp + "/r"], check=True)
        UNRESOLVED.clear()
        SKIPPED.clear()
        chunks = doc_chunks(repo, Path(tmp + "/r"))
    print(f"docs chunks: {len(chunks)}; unresolved code includes: {len(UNRESOLVED)} {sorted(set(UNRESOLVED))[:5]}; skipped docs: {SKIPPED[:5]}")

    issues = fetch_issues(repo, issue_limit) if issue_limit else []
    held = [i for i in issues if heldout(i["number"])]
    for i in issues:
        if not heldout(i["number"]):
            text = f"Q: {i['question'][:1500]}\n\nMaintainer answer: {i['answer']}"  # the Q: part is written by anyone
            chunks.append({"kind": "issue", "source": f"#{i['number']}", "title": i["title"], "text": text,
                           "suspicious": suspicious(i["title"] + "\n" + text), "url": i["url"]})
    print(f"issues: {len(issues)} ({len(held)} held out for eval)")
    print(f"flagged as injection-like and excluded from search: {sum(c['suspicious'] for c in chunks)} (see the Chunks tab)")

    vecs = embed_docs([f"{c['title']}\n{c['text']}" for c in chunks])
    shutil.rmtree(d, ignore_errors=True)  # only now: a failed clone/fetch/embed keeps the old index
    d.mkdir(parents=True)
    col = collection(repo, create=True)
    for i in range(0, len(chunks), 500):
        part = chunks[i:i + 500]
        col.add(ids=[str(i + n) for n in range(len(part))], embeddings=vecs[i:i + 500],
                documents=[c["text"] for c in part],
                metadatas=[{k: c[k] for k in ("kind", "source", "title", "url", "suspicious")} for c in part])
    (d / "eval.jsonl").write_text("\n".join(json.dumps(h) for h in held), encoding="utf-8")
    from .export import export_chunks
    export_chunks(repo)
    print(f"indexed {len(chunks)} chunks -> {d}; readable copy in chunks/")


if __name__ == "__main__":
    ingest(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)
