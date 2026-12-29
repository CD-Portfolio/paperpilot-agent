# PaperPilot Agent

This agent was built for the PaperPilot-Bench benchmark (research-paper tasks: retrieval, comparison tables, grounded claims, citation links, follow-up questions, traps). It is not a standalone side project: its architecture - code does retrieval and every check, the model reads and judges, solvers abstain on traps, rejected output goes back to the model once for repair - is being adapted into my own NPC MemoryBench project as the agent_memory condition, where the agent writes and maintains structured NPC memory and code verifies every update. See npc-memory-bench in this profile.

Results on PaperPilot-Bench (qwen3.5:9b via Ollama, temperature 0): macro 0.868 on test (30 items), 0.902 on hard_test (15 items), 0.912 on dev, 0.922 on hard_dev. 55 unit tests plus one end-to-end test.

---

# my_agent: our PaperPilot-Bench agent

The folder goes in the root of the benchmark repository, next to `app/`, `baselines/`, `scoring/` and `tools/`. It uses
their code (`baselines/llm.py`, `baselines/agent_prompts.py`, `tools/corpus_tools.py`, `scoring/`) and changes none of it.

No web access and no outside API: the agent sees the library only through the four benchmark tools.

## Model and launch settings

| Setting | Value |
|---|---|
| Model | `qwen3.5:9b` on Ollama (`ollama pull qwen3.5:9b`; digest 56671c2ab938, the same model as the benchmark's judge) |
| Sampling | temperature 0, seed 42 (`--temperature 0 --seed 42`) |
| Comparison tables | code reads the tables, the model fills one paper per call, up to 8000 characters of excerpt per paper (`--table-per-paper --table-chars 8000`) |
| Context window | 32768 tokens; tool results clipped at 30000 characters (the defaults) |
| Tool calls | about 15 per item in the model's own loop (`--max-tool-calls 15`, the default); no extra budget set in the console |
| Everything else | defaults: all checks on |

The full launch flags, as in every reported run:

```
--provider ollama --model qwen3.5:9b --temperature 0 --seed 42 --table-per-paper --table-chars 8000
```

## Files

| File | What it does |
|---|---|
| `server.py` | HTTP agent the console connects to (`GET /health`, `POST /solve`); all flags are listed by `--help` |
| `solver.py` | One solver per task type: retrieval and checks in code, reading and judging by the model |
| `prompts.py` | System prompt (7 rules), one prompt per task type, and the prompts for the checks |
| `local_llm.py` | Ollama client: tool-calling loop and JSON-mode calls, with temperature and seed |
| `toolbox.py` | Wrapper over the four tools: cleans arguments, caches, records every ID and text it has seen |
| `verify.py` | The scorer's own rules re-implemented as checks: verbatim quotes, numbers, IDs |
| `citations.py` | citation_links, solved by code from the papers' reference sections (no model call) |
| `trapcheck.py`, `calibrate_trap.py` | Optional abstain-by-search-score check and its calibration on dev (off in the final agent) |
| `run_local.py` | Runs a task file without the console (used for our synthetic sets) |
| `test_my_agent.py`, `test_end_to_end.py` | 55 unit tests and one end-to-end test on a three-paper toy corpus, no network and no model |
| `synth/` | Our own task sets: traps, combination traps, plain-word traps, answerable controls, tables (see `synth/README.md`) |

## How it works

Code does the retrieval and every check; the model reads and judges. Traps (no answer in the library) are hidden
inside the five task types, so every solver can abstain.

- **find_papers**: code runs a first search and puts the hits in the prompt; the model searches more (up to about 15
  tool calls) and ranks. Invented IDs are dropped. The top 3 are then checked one by one: the model, told to act
  as a sceptical reviewer, says in one sentence what the paper itself studies and answers whether it is a paper about
  the topic. If all 3 are "no", the agent abstains. Otherwise the ranking is filled to 10 from the search ranking.
- **grounded_claims**: draft, then every quote and number is checked against the library text as the scorer checks
  it; rejected claims go back to the model once for repair. The cited papers get a relevance check (with a second
  search in other words before off-topic claims are dropped), and the top 8 search candidates are each screened on
  title and abstract; claims are added for papers that pass. No verified claim means abstain.
- **citation_links**: code only. Each paper's reference section is matched against the set's arXiv numbers and titles.
- **comparison_table**: code finds each paper's tables (whole tables, every caption listed), the model rebuilds the
  best two into row / column / value lines, then fills one paper per call; values and evidence lines are verified.
- **followup_questions**: the model reads limitations and future-work sections and writes 3 to 5 single questions,
  each checked by a search for whether the library already answers it.
- Missing paper IDs in a task (comparison_table, followup_questions) mean abstain, decided by code.

`../experiments/` holds the runs reported for this agent.

## Running it

Setup of the benchmark repository (corpus, `.venv`) is described in the benchmark's own README. Then:

```bash
.venv/bin/python -m pytest -q my_agent
```

Agent (with Ollama running and the model pulled):

```bash
.venv/bin/python my_agent/server.py --provider ollama --model qwen3.5:9b --port 8001 --temperature 0 --seed 42 --table-per-paper --table-chars 8000
```

In the console (`.venv/bin/python app/server.py`, http://127.0.0.1:8765), use `http://127.0.0.1:8001` as the agent
URL. This works on any machine with a GPU that holds the 9B model. The environment of our reported runs (GPU, Ollama
version, KV cache) and how much scores vary from run to run are in `../experiments/README.md`.

Without the console:

```bash
.venv/bin/python my_agent/run_local.py --provider ollama --model qwen3.5:9b --ctx 32768 --clip-chars 30000 --temperature 0 --seed 42 --table-per-paper --table-chars 8000 --tasks tasks/dev.jsonl --out preds_dev.jsonl
```

Switches that turn single parts off: `--no-sceptic-check` (one relevance check of three abstracts at once instead of
the per-paper check), `--no-screen` (a second claim-writing pass instead of screening), `--no-relevance-check`,
`--no-second-look`, `--no-whole-tables`, `--rebuild-tables 0`, `--no-fill`.
