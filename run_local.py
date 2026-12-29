"""Run the agent on a task file without the console, calling the corpus tools in-process.

  python my_agent/run_local.py --tasks tasks/dev.jsonl --out preds_dev.jsonl --provider anthropic
  python scoring/score.py --tasks tasks/dev.jsonl --gold gold/dev_gold.jsonl --preds preds_dev.jsonl --judge ollama:qwen3.5:9b

Hard track: --tasks tasks/hard/dev.jsonl and set PAPERPILOT_CORPUS=corpus/hard/papers.jsonl.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("baselines", "tools", "my_agent"):
    sys.path.insert(0, str(ROOT / sub))
import corpus_tools  # noqa: E402
from solver import Solver  # noqa: E402


def local_post(name, args):
    """Same contract as the console's tools endpoint: {"result": ...} or {"error": ...}."""
    out = corpus_tools.call_tool(name, args)
    if isinstance(out, str) and out.startswith("error:"):
        return {"error": out[len("error: "):]}
    return {"result": out if name == "read" else json.loads(out)}


def main():
    from llm import Agent, add_provider_args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", nargs="*", help="only these task IDs")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-tool-calls", type=int, default=15)
    ap.add_argument("--no-fill", action="store_true")
    ap.add_argument("--ctx", type=int, help="Ollama context window in tokens (default 32768); 8192-16384 is much faster on a CPU")
    ap.add_argument("--clip-chars", type=int, help="longest tool result shown to the model (default 30000); 8000 suits a small model")
    ap.add_argument("--trap-score-fp", type=float, help="find_papers: abstain when the best search hit scores below this (dev data suggests 17)")
    ap.add_argument("--trap-score-gc", type=float, help="grounded_claims: abstain when the best search hit scores below this (dev data suggests 26; one trap only)")
    ap.add_argument("--no-claim-fill", action="store_true", help="grounded_claims: skip the pass that adds claims for uncited papers")
    ap.add_argument("--table-per-paper", action="store_true", help="comparison_table: code reads the results sections, the model fills one paper per call")
    ap.add_argument("--table-chars", type=int, default=3500, help="longest results excerpt per paper for --table-per-paper")
    ap.add_argument("--temperature", type=float, help="Ollama sampling temperature (default: the model's own); 0 with --seed makes runs repeatable")
    ap.add_argument("--seed", type=int, help="Ollama sampling seed, for repeatable runs")
    ap.add_argument("--no-relevance-check", action="store_true", help="find_papers and grounded_claims: skip the yes/no check of the top abstracts")
    ap.add_argument("--no-second-look", action="store_true", help="grounded_claims: keep claims from off-topic papers instead of searching again with rewordings")
    ap.add_argument("--no-whole-tables", action="store_true", help="comparison_table: caption +-3 lines instead of whole tables")
    ap.add_argument("--rebuild-tables", type=int, default=2, help="comparison_table: best N tables per paper rebuilt by the model into row/column/value lines (0 = off)")
    ap.add_argument("--no-caption-list", action="store_true", help="comparison_table: no list of all table captions in the excerpt")
    ap.add_argument("--no-screen", action="store_true", help="grounded_claims: no per-paper screening of the top search candidates (a second claim-writing pass instead)")
    ap.add_argument("--no-sceptic-check", action="store_true", help="find_papers: one relevance check of three abstracts at once (yes/no) instead of the per-paper sceptical check")
    ap.add_argument("--expand-queries", action="store_true", help="grounded_claims: the model rewords the question for extra searches (off by default: it made the agent answer more traps)")
    ap.add_argument("--table-sections", action="store_true", help="comparison_table: excerpts from the best-matching sections instead of the paper's tables")
    ap.add_argument("--lite", action="store_true", help="small local model: code retrieves, one JSON-mode call answers (recommended for qwen3:4b)")
    add_provider_args(ap)
    args = ap.parse_args()
    import llm as llm_module
    if args.ctx:
        llm_module.OLLAMA_NUM_CTX = args.ctx
    if args.clip_chars:
        llm_module.TOOL_RESULT_CHARS = args.clip_chars
    tasks = [json.loads(l) for l in open(args.tasks, encoding="utf-8") if l.strip()]
    if args.ids:
        tasks = [t for t in tasks if t["id"] in args.ids]
    if args.provider == "ollama":
        from local_llm import LocalAgent
        llm = LocalAgent(args.model, args.effort, temperature=args.temperature, seed=args.seed)
    else:
        llm = Agent(args.provider, args.model, args.effort)
    solver = Solver(llm, args.max_tool_calls, tool_budget=args.max_tool_calls,
                    fill_ranking=not args.no_fill, post=local_post, lite=args.lite, claim_fill=not args.no_claim_fill, relevance_check=not args.no_relevance_check, table_tables=not args.table_sections, expand_queries=args.expand_queries, second_look=not args.no_second_look, whole_tables=not args.no_whole_tables, rebuild_tables=args.rebuild_tables, caption_list=not args.no_caption_list, screen_candidates=not args.no_screen, fp_sceptic=not args.no_sceptic_check, table_per_paper=args.table_per_paper, table_chars=args.table_chars, trap_scores={k: v for k, v in (('find_papers', args.trap_score_fp), ('grounded_claims', args.trap_score_gc)) if v is not None})

    def one(task):
        res = solver.solve(task)
        print(f"{task['id']:>8} {task['type']:<18} abstain={res['abstain']!s:<5} calls={res['trace'].get('tool_calls')}"
              f" {res['trace'].get('error', '')}", flush=True)
        return {"id": task["id"], **res}

    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        preds = list(pool.map(one, tasks))
    with open(args.out, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(preds)} predictions to {args.out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
