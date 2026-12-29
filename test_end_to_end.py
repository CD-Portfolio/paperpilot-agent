"""My agent, over real HTTP, against the real console and scorer, on the fixture corpus."""
import json
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "app"))
from conftest import A, B, FIXTURE_CORPUS, GOLD, QUOTE_A, TASKS  # noqa: E402,F401
import server as app  # noqa: E402
import server as _  # noqa: E402,F401

sys.path.insert(0, str(ROOT / "my_agent"))
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("agent_http", ROOT / "my_agent" / "server.py")
agent_http = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_http)
from solver import Solver  # noqa: E402


class FixtureLLM:
    """Stands in for the model: makes a few real tool calls, then answers like a competent agent would."""
    provider, model = "fixture", "fixture"

    def run(self, system, user, tools, call_tool, max_tool_calls=15):
        def done(obj):
            return json.dumps(obj), {"steps": 1, "input_tokens": 1, "output_tokens": 1}
        if "protein" in user:
            call_tool("search", {"query": "protein folding diffusion", "k": 3})
            return done({"abstain": True, "output": {"reason": "no such paper"}})
        if user.startswith("Topic: retrieval augmented generation"):
            call_tool("search", {"query": "retrieval augmented generation", "k": 5})
            return done({"abstain": False, "output": {"ranked_ids": [B]}})
        if "Columns" in user:
            call_tool("read", {"paper_id": A, "section": "Results"})
            call_tool("read", {"paper_id": B, "section": "Method"})
            return done({"abstain": False, "output": {"rows": [
                {"paper_id": A, "cells": {"headline_number": "88.0%", "family": "attack"}, "evidence": {}},
                {"paper_id": B, "cells": {"headline_number": "21", "family": "retrieval"}, "evidence": {}}]}})
        if user.startswith("Question"):
            call_tool("read", {"paper_id": A, "section": "Results"})
            return done({"abstain": False, "output": {"answer": "88.0%.", "claims": [
                {"text": "The suffix attack reaches 88.0% attack success rate.", "paper_id": A, "quote": QUOTE_A}]}})
        return done({"abstain": False, "output": {"questions": ["Does the fixture defense hold under adaptive attacks?"]}})


def req(url, body=None):
    r = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                               method="POST" if body is not None else "GET", headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=10).read())


def serve(srv):
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_agent_scores_perfectly_through_the_console(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)
    tasks, gold = tmp_path / "t.jsonl", tmp_path / "g.jsonl"
    tasks.write_text("\n".join(json.dumps(t) for t in TASKS), encoding="utf-8")
    gold.write_text("\n".join(json.dumps(g) for g in GOLD), encoding="utf-8")
    agent = serve(ThreadingHTTPServer(("127.0.0.1", 0), agent_http.make_handler(Solver(FixtureLLM()), "fixture-agent")))
    tmp = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = tmp.server_address[1]
    tmp.server_close()
    bench = app.Bench({"dev": (tasks, gold)}, FIXTURE_CORPUS, "127.0.0.1", port, "none")
    serve(app.serve(bench, "127.0.0.1", port))
    base, agent_url = f"http://127.0.0.1:{port}", f"http://127.0.0.1:{agent.server_address[1]}"
    assert req(base + "/api/check_agent", {"agent_url": agent_url})["ok"]
    run_id = req(base + "/api/runs", {"agent_url": agent_url, "split": "dev", "workers": 2})["id"]
    for _ in range(100):
        state = req(f"{base}/api/runs/{run_id}")
        if state["status"] not in ("running", "scoring"):
            break
        time.sleep(0.1)
    assert state["status"] == "done", state
    assert all(i["status"] == "answered" for i in state["items"]), state["items"]
    per = state["results"]["per_type"]
    for typ in ("find_papers", "comparison_table", "citation_links", "traps"):
        assert per[typ]["primary_mean"] == 1.0, (typ, per[typ])
    # Without a judge the claims score has no primary number; check the parts that need no judge.
    m = per["grounded_claims"]["metrics"]
    assert m["quote_match_rate"] == 1.0 and m["supporting_recall"] == 1.0 and m["valid_id_rate"] == 1.0
