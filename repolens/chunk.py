import re

MAX = 1500
_FENCE = re.compile(r"^\s*(```|~~~)")


def _paragraphs(body: str) -> list[str]:
    """Split on blank lines. A blank line inside a code fence splits it too, but every piece is re-fenced,
    so no chunk starts or ends inside an unclosed fence."""
    paras, cur, opener = [], [], None

    def flush():
        nonlocal cur
        if any(l.strip() for l in cur):
            paras.append("\n".join(cur))
        cur = []

    for line in body.split("\n"):
        if opener is None:
            if _FENCE.match(line):
                opener = line
                cur.append(line)
            elif line.strip():
                cur.append(line)
            else:
                flush()
        elif _FENCE.match(line) and line.strip().startswith(opener.strip()[:3]):  # closing fence
            cur = cur + [line] if len(cur) > 1 else []  # a piece that is only a re-opened fence is dropped
            opener = None
        elif not line.strip():
            if len(cur) > 1:
                cur.append(opener.strip()[:3])
                flush()
                cur = [opener]
        else:
            cur.append(line)
    if opener and len(cur) <= 1:
        cur = []
    flush()
    return paras


def chunk_markdown(text: str, title: str) -> list[tuple[str, str]]:
    """Split by headings (never inside a code fence: `# comment` lines in code are not headings), then pack paragraphs up to MAX chars.
    Returns (heading, body)."""
    sections, head, buf, fenced = [], title, [], False
    for line in text.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        if not fenced and re.match(r"^#{1,4} ", line):
            sections.append((head, "\n".join(buf)))
            head, buf = re.sub(r"\s*\{ #[^}]*\}", "", line.lstrip("# ")).strip(), []
        else:
            buf.append(line)
    sections.append((head, "\n".join(buf)))

    out = []
    for head, body in sections:
        cur = ""
        for para in _paragraphs(body):
            if cur and len(cur) + len(para) > MAX:
                out.append((head, cur.strip()))
                cur = ""
            cur += para + "\n\n"
        if cur.strip():
            out.append((head, cur.strip()))
    return out
