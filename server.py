"""The HTTP agent the PaperPilot console talks to.

  python my_agent/server.py --provider anthropic --port 8001
Then give the console the URL http://127.0.0.1:8001 (http://host.docker.internal:8001 from Docker).
"""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baselines"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from solver import Solver  # noqa: E402


def make_handler(solver, name):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send(200, {"name": name}) if self.path == "/health" else self.send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/solve":
                return self.send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                task, tools_url = req["task"], req["tools_url"]
            except (ValueError, KeyError) as e:
                return self.send(400, {"error": f"bad request: {e}"})
            res = solver.solve(task, tools_url)
            t = res["trace"]
            print(f"{task.get('id')}: abstain={res['abstain']} calls={t.get('tool_calls')} "
                  f"{t.get('seconds')}s {t.get('error', '')}", flush=True)
            self.send(200, res)

    return Handler


def main():
    from llm import Agent, add_provider_args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-tool-calls", type=int, default=15, help="per item, for the model's own loop")
    ap.add_argument("--tool-budget", type=int, help="the budget the console enforces, if any (used by citation_links)")
    ap.add_argument("--no-fill", action="store_true", help="do not pad find_papers rankings with extra candidates")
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
    if args.provider == "ollama":
        from local_llm import LocalAgent
        llm = LocalAgent(args.model, args.effort, temperature=args.temperature, seed=args.seed)
    else:
        llm = Agent(args.provider, args.model, args.effort)
    solver = Solver(llm, args.max_tool_calls, args.tool_budget, fill_ranking=not args.no_fill, lite=args.lite, claim_fill=not args.no_claim_fill, relevance_check=not args.no_relevance_check, table_tables=not args.table_sections, expand_queries=args.expand_queries, second_look=not args.no_second_look, whole_tables=not args.no_whole_tables, rebuild_tables=args.rebuild_tables, caption_list=not args.no_caption_list, screen_candidates=not args.no_screen, fp_sceptic=not args.no_sceptic_check, table_per_paper=args.table_per_paper, table_chars=args.table_chars, trap_scores={k: v for k, v in (('find_papers', args.trap_score_fp), ('grounded_claims', args.trap_score_gc)) if v is not None})
    name = f"my-agent ({llm.provider}:{llm.model})"
    print(f"{name} on http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(solver, name)).serve_forever()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
