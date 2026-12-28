"""Streamlit UI: pick/index a repo, ask questions, inspect the agent trace and sources."""
import streamlit as st

import pandas as pd

from repolens.agent import build_agent
from repolens.config import DATA, GRADER_MODEL, MODEL, PROVIDER
from repolens.llm import make_llm
from repolens.index import get_index
from repolens.run import LimitError, ask, read_log
from repolens.safety import clean_answer, md_escape

st.set_page_config(page_title="repolens", layout="wide")
st.title("repolens — agentic RAG over a GitHub repo")


def indexed_repos() -> list[str]:
    return sorted(c.parent.name.replace("__", "/", 1) for c in DATA.glob("*/chroma"))


@st.cache_resource
def agent_for(repo: str):
    return build_agent(repo, make_llm(), make_llm("grader"))


with st.sidebar:
    st.caption(f"{PROVIDER}: `{MODEL}` · grader `{GRADER_MODEL}` · embeddings + reranker local")
    repos = indexed_repos()
    repo = st.selectbox("Indexed repo", repos) if repos else None
    st.divider()
    st.subheader("Index a new repo")
    new = st.text_input("owner/name", placeholder="fastapi/fastapi")
    issues = st.number_input("Answered issues to fetch (needs GITHUB_TOKEN above ~10)", 0, 500, 0)
    if st.button("Index", disabled=not new):
        from repolens.ingest import ingest
        try:
            with st.spinner("Cloning, chunking and embedding — takes several minutes…"):
                ingest(new.strip(), int(issues))
        except ValueError as err:  # bad owner/name from slug()
            st.error(str(err))
            st.stop()
        agent_for.clear()
        st.rerun()

if not repo:
    st.info("No repo indexed yet. Index one from the sidebar.")
    st.stop()

chat, chunks_tab, logs_tab = st.tabs(["Chat", "Chunks", "Logs"])

with chat:
    q = st.chat_input(f"Ask a question about {repo}")
    if q:
        st.chat_message("user").write(q)
        with st.chat_message("assistant"):
            try:
                with st.status("Working…", expanded=True) as status:
                    out = ask(repo, q, agent_for(repo), on_step=lambda st_: status.write(st_["trace"][-1][:160]))
                    status.update(label="Done", state="complete", expanded=False)
            except LimitError as err:
                st.error(str(err))
                st.stop()
            (st.success if out.get("verified") else st.warning)(clean_answer(out["answer"]))
            log = out["log"]
            st.caption(f"{log['duration_s']}s · {log['tokens']['total_tokens']} tokens "
                       f"({log['tokens']['input_tokens']} in / {log['tokens']['output_tokens']} out) · cost "
                       f"{'unknown' if log['cost_usd'] is None else '$' + format(log['cost_usd'], '.4f')}")
            with st.expander("Agent trace", expanded=True):
                st.code("\n".join(out["trace"]), language=None)
            with st.expander(f"Evidence used ({len(out['evidence'])} of {len(out['pool'])} retrieved chunks)"):
                for n, e in enumerate(out["evidence"], 1):
                    st.markdown(f"**[{n}]** [{md_escape(e['source'])}]({e['url']}) — {md_escape(e['title'])} · rerank score {e.get('score', 0):.2f}")
                    st.text(e["text"][:600])

with chunks_tab:
    ix = get_index(repo)
    st.caption(f"{len(ix.ids)} chunks. Readable copy on disk: chunks/{repo.replace('/', '__')}/")
    f = st.text_input("Filter (matches source path, title or text)")
    kinds = st.multiselect("Kind", ["docs", "issue"], default=["docs", "issue"])
    rows = [{"id": i, "kind": m["kind"], "source": m["source"], "title": m["title"], "chars": len(d), "flagged": bool(m.get("suspicious")), "text": d}
            for i, d, m in zip(ix.ids, ix.docs, ix.metas)
            if m["kind"] in kinds and (not f or f.lower() in (m["source"] + m["title"] + d).lower())]
    st.write(f"{len(rows)} matching")
    st.dataframe(pd.DataFrame(rows).drop(columns="text"), width="stretch", hide_index=True)
    if rows:
        pick = st.selectbox("Open chunk", [r["id"] for r in rows[:500]])
        st.code(next(r["text"] for r in rows if r["id"] == pick), language="markdown")

with logs_tab:
    log = [r for r in read_log() if r["repo"] == repo]
    if not log:
        st.info("No queries logged yet. Raw file: logs/queries.jsonl")
    else:
        st.dataframe(pd.DataFrame([{"time": r["ts"], "question": r["question"], "seconds": r["duration_s"],
                                    "tokens": r["tokens"]["total_tokens"], "verified": r["verified"],
                                    "rewrites": r["rewrites"], "sources": len(r.get("sources", r.get("retrieved", [])))}
                                   for r in reversed(log)]), width="stretch", hide_index=True)
        pick = st.selectbox("Inspect query", [r["ts"] + " — " + r["question"] for r in reversed(log)])
        r = next(r for r in log if r["ts"] + " — " + r["question"] == pick)
        st.write(clean_answer(r["answer"]))  # old log records predate the in-agent cleaning
        st.dataframe(pd.DataFrame(r.get("sources", r.get("retrieved", []))), width="stretch", hide_index=True)  # old records used "retrieved"
        st.code("\n".join(r["trace"]), language=None)
