"""Choose the trap threshold from data, with no language model: print the coverage of every find_papers and
grounded_claims task whose gold says whether it is a trap.

  .venv\\Scripts\\python.exe my_agent\\calibrate_trap.py tasks\\dev.jsonl gold\\dev_gold.jsonl
  set PAPERPILOT_CORPUS=corpus\\hard\\papers.jsonl   (PowerShell: $env:PAPERPILOT_CORPUS="corpus\\hard\\papers.jsonl")
  .venv\\Scripts\\python.exe my_agent\\calibrate_trap.py tasks\\hard\\dev.jsonl gold\\hard\\dev_gold.jsonl
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("tools", "baselines", "my_agent"):
    sys.path.insert(0, str(ROOT / sub))
from run_local import local_post  # noqa: E402
from trapcheck import coverage  # noqa: E402


def main(tasks_path, gold_path):
    tasks = [json.loads(l) for l in open(tasks_path, encoding="utf-8") if l.strip()]
    gold = {g["id"]: g for g in map(json.loads, open(gold_path, encoding="utf-8")) if g}
    print(f"{'id':<8}{'type':<17}{'trap':<6}{'missing':<9}{'best_hit':<10}{'papers_half':<12}{'top_score':<10}words not found in the top 40 hits")
    for t in tasks:
        q = t["input"].get("topic") or t["input"].get("question")
        if t["type"] not in ("find_papers", "grounded_claims") or not q:
            continue
        hits = local_post("search", {"query": q, "k": 40}).get("result") or []
        c = coverage(q, hits)
        top = hits[0].get("score") if hits and isinstance(hits[0], dict) else None
        print(f"{t['id']:<8}{t['type']:<17}{str(gold.get(t['id'], {}).get('trap')):<6}{c['ratio']:<9}{c['best_hit']:<10}"
              f"{c['papers_half']:<12}{str(round(top, 1)) if top is not None else '-':<10}{c['missing']}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
