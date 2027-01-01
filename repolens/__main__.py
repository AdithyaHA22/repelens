import sys



def main():
    cmd, *a = sys.argv[1:] or ["help"]
    if cmd == "ingest":
        from .ingest import ingest
        ingest(a[0], int(a[1]) if len(a) > 1 else 100)
    elif cmd == "ask":
        from .llm import make_llm
        from .agent import build_agent
        from .run import LimitError, ask
        agent = build_agent(a[0], make_llm(), make_llm("grader"))
        try:
            out = ask(a[0], a[1], agent)
        except LimitError as err:
            sys.exit(str(err))
        print("\n".join(out["trace"]), "\n\n" + out["answer"])
        for n, e in enumerate(out["evidence"], 1):
            print(f"[{n}] {e['url']}")
        print(f"\n{out['log']['duration_s']}s, tokens {out['log']['tokens']}, cost_usd {out['log']['cost_usd']}")
    elif cmd == "eval":
        from .evals import main as eval_main
        eval_main(a)
    elif cmd == "redteam":
        from .redteam import main as redteam_main
        redteam_main(int(a[0]) if a else 2)
    elif cmd == "export":
        from .export import export_chunks
        print(f"exported {export_chunks(a[0])} chunks to chunks/")
    else:
        print("usage: python -m repolens ingest <owner/repo> [issue_limit] | export <owner/repo> | eval gen|run|report|grader|calibrate|agreement <owner/repo> [opts] | redteam [runs_per_attack] | ask <owner/repo> \"question\"")


main()
