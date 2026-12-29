"""One solver per task type. Each returns {"abstain", "output", "trace"}; none of them raises."""
import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baselines"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import citations  # noqa: E402
import prompts  # noqa: E402
from trapcheck import content_words, coverage  # noqa: E402
from agent_prompts import _columns, parse_final  # noqa: E402
from toolbox import Toolbox, clean_id, quotable, whole_words  # noqa: E402
from verify import Verifier, match_enum, numeric_string  # noqa: E402

SCHEMAS = json.loads((ROOT / "tools" / "tool_schemas.json").read_text(encoding="utf-8"))
MAX_CLAIMS, MAX_QUESTIONS, MAX_RANKED = 10, 5, 10
MIN_CLAIM_PAPERS = 3                    # fewer distinct papers than this triggers the claim-fill pass
NOT_REPORTED = "NOT_REPORTED"


CAPTION_START = re.compile(r"(?i)^(table|tab\.)\s*[a-z]?\d+\s*[:.]")


TABLE_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)?%?")


def cell_like(ln):
    """A line PDF extraction made out of one table cell: short, or a run of numbers with few words."""
    ln = ln.strip()
    if not ln or CAPTION_START.match(ln):
        return False
    if len(ln) <= 40:
        return True
    return len(TABLE_NUM.findall(ln)) >= 2 and len(re.findall(r"[A-Za-z]{3,}", ln)) <= 4


def _table_line(lines, j, step):
    """A cell, or a long row label ("Masked salient spans (Sachan et al., 2021)") whose next two lines are cells."""
    if not 0 <= j < len(lines):
        return False
    if cell_like(lines[j]):
        return True
    n1, n2 = j + step, j + 2 * step
    return (len(lines[j]) <= 80 and not CAPTION_START.match(lines[j]) and 0 <= n2 < len(lines)
            and cell_like(lines[n1]) and cell_like(lines[n2]))


def find_tables(text, min_cells=4, max_lines=400):
    """[(caption, cell lines)] for every "Table N:" caption in section text. PDF extraction puts a table's header
    and cells one per line, sometimes before its caption and sometimes after it; take the whole unbroken run of
    cell lines on the side that has one, so the header and every row come with the caption."""
    lines = [ln.strip() for ln in text.split("\n")]
    out = []
    for i, ln in enumerate(lines):
        if not CAPTION_START.match(ln):
            continue
        cap, k = [ln], i + 1
        while k < len(lines) and len(cap) < 4 and lines[k] and not cell_like(lines[k]) and not CAPTION_START.match(lines[k]):
            cap.append(lines[k])
            k += 1
        # A caption the PDF broke into short lines ("Table 3:" / "Problem solve rate (%) on" / "GSM8K using" /
        # "majority@40 ...") looks like cells: read on until its sentence ends, for the caption text only.
        if len(cap) == 1 and len(ln) <= 40:
            j = k
            while (j < len(lines) and len(cap) < 6 and lines[j] and not CAPTION_START.match(lines[j])
                   and not cap[-1].endswith(".") and not re.fullmatch(r"[-+()\d.,%± ]+", lines[j])):
                cap.append(lines[j])
                j += 1
        b = i - 1
        while b >= 0 and i - b <= max_lines and _table_line(lines, b, -1):
            b -= 1
        before = lines[b + 1:i]
        a = k
        while a < len(lines) and a - k < 6 and not cell_like(lines[a]) and not CAPTION_START.match(lines[a]):
            a += 1
        e = a
        while e < len(lines) and e - a <= max_lines and _table_line(lines, e, 1):
            e += 1
        after = lines[a:e]
        next_caption = e < len(lines) and CAPTION_START.match(lines[e])
        if len(before) >= min_cells:
            cells = before
        elif len(after) >= min_cells and not next_caption:
            cells = after
        else:
            cells = before
        out.append((" ".join(cap), [c for c in cells if c]))
    return out


def table_rows(text, short=25):
    """Section text as lines, with runs of short lines joined by " | ". PDF extraction puts every table
    cell on its own line ("Natural Questions 26.5", "4.0", "4.7", "33.3"); joined, a row reads as a row."""
    out, run = [], []
    for ln in (l.strip() for l in text.splitlines()):
        if not ln:
            continue
        if len(ln) <= short and not CAPTION_START.match(ln):
            run.append(ln)
            continue
        if len(ln) <= short:                 # a short "Table 5:" starts a caption, not another cell
            if run:
                out.append(" | ".join(run))
            run = [ln]
            continue
        if run:
            out.append(" | ".join(run))
            run = []
        out.append(ln)
    if run:
        out.append(" | ".join(run))
    return out


def unwrap(obj):
    """(abstain, output) from whatever shape the model returned."""
    if not isinstance(obj, dict):
        return False, {}
    if "output" in obj or "abstain" in obj:
        out = obj.get("output")
        return bool(obj.get("abstain")), out if isinstance(out, dict) else {}
    return False, obj


def abstain(reason):
    return {"abstain": True, "output": {"reason": reason}}


class Solver:
    def __init__(self, llm, max_tool_calls=15, tool_budget=None, fill_ranking=True, post=None, lite=False, trap_scores=None,
                 claim_fill=True, table_per_paper=False, table_chars=3500, relevance_check=True, table_tables=True, expand_queries=False, second_look=True,
                 whole_tables=True, rebuild_tables=2, caption_list=True, screen_candidates=True, screen_top=8, fp_sceptic=True):
        self.llm = llm
        self.trap_scores = trap_scores or {}   # {task type: abstain when the best search hit scores below this}
        self.lite = lite                    # small local model: code retrieves, the model answers in one JSON-mode call
        self.claim_fill = claim_fill        # grounded_claims: second pass for papers the draft left out
        self.table_tables = table_tables     # comparison_table: excerpts built around the paper's own tables
        self.rebuild_tables = rebuild_tables # ... and the best this many rebuilt by the model into row/column/value lines
        self.whole_tables = whole_tables
        self.screen_candidates = screen_candidates  # grounded_claims: judge each top search candidate, claim every "yes"
        self.screen_top = screen_top
        self.fp_sceptic = fp_sceptic         # find_papers: per-paper relevance check, summary first, sceptical reviewer
        self.caption_list = caption_list     # ... with a list of every table caption first     # ... each table cut out whole (header, every row), not caption +-3 lines
        self.second_look = second_look           # grounded_claims: reworded searches before keeping off-topic claims
        self.expand_queries = expand_queries     # grounded_claims: the model rewords the question for extra searches
        self.relevance_check = relevance_check   # find_papers: yes/no check of the top abstracts before answering
        self.table_per_paper = table_per_paper or lite   # comparison_table: code reads, the model fills one paper per call
        self.table_chars = table_chars      # longest results excerpt per paper in that mode
        self.max_tool_calls = max_tool_calls
        self.tool_budget = tool_budget
        self.fill_ranking = fill_ranking
        self.post = post                    # tests and local runs pass a function instead of HTTP

    # ---- entry point ----
    def solve(self, task, tools_url=""):
        t0 = time.time()
        tb = Toolbox(tools_url, post=self.post)
        trace = {}
        try:
            handler = {"find_papers": self.find_papers, "comparison_table": self.comparison_table,
                       "citation_links": self.citation_links, "grounded_claims": self.grounded_claims,
                       "followup_questions": self.followup_questions}[task["type"]]
            res = handler(task, tb, trace)
        except Exception as e:              # an item that fails must still return a well-formed answer
            res = {"abstain": False, "output": {}}
            trace["error"] = f"{type(e).__name__}: {e}"[:300]
        trace.update({"tool_calls": tb.calls, "seconds": round(time.time() - t0, 1)})
        return {"abstain": res["abstain"], "output": res["output"], "trace": trace}

    # ---- model loop ----
    def _ask(self, tb, task, trace, user_prompt=None, max_calls=None, use_tools=None, system_extra=""):
        last = None
        for attempt in range(2):            # one retry covers a transient provider error
            try:
                tools_on = (not (self.lite and task["type"] != "comparison_table")) if use_tools is None else use_tools
                text, t = self.llm.run(system_extra + prompts.system(self.max_tool_calls, not tools_on), user_prompt or prompts.user(task),
                                       SCHEMAS if tools_on else [], tb.llm_call, max_calls or self.max_tool_calls)
                break
            except Exception as e:
                last = e
                time.sleep(2 + 3 * attempt)
        else:
            raise last
        for k in ("input_tokens", "output_tokens", "steps"):
            trace[k] = trace.get(k, 0) + t.get(k, 0)
        trace["model"] = t.get("model")
        if t.get("cost_usd") is not None:
            trace["cost_usd"] = round(trace.get("cost_usd", 0) + t["cost_usd"], 6)
        obj = parse_final(text)
        if obj is None:
            trace["parse_error"] = True
            trace["raw_head"] = (text or "(empty reply)")[:800]      # what the model actually said, for debugging
        return unwrap(obj)

    # ---- retrieval done by code, so a weak model cannot answer without looking ----
    @staticmethod
    def _prefetch(tb, query, k=40, show=12, extra=(), extra_show=4):
        hits = tb.call("search", {"query": query, "k": k}).get("result") or []
        tb.prefetch_hits, tb.prefetch_query = hits, query     # the trap checks look at the question's own hits only
        seen, lines = set(), []

        def line(h):
            return f"- {h['paper_id']} | {h.get('title', '')} | {h.get('section', '')}: ... {whole_words(h.get('snippet'))} ..."
        for h in hits:
            if not isinstance(h, dict) or h.get("paper_id") in seen:
                continue
            seen.add(h["paper_id"])
            lines.append(line(h))
            if len(lines) >= show:
                break
        added = 0
        for q in extra:                  # other wordings: BM25 has no stemming, so "trillion-token" misses "trillions of tokens"
            for h in (tb.call("search", {"query": q, "k": 10}).get("result") or [])[:3]:
                if isinstance(h, dict) and h.get("paper_id") not in seen and added < extra_show:
                    seen.add(h["paper_id"])
                    lines.append(line(h))
                    added += 1
        if not lines:
            return ""
        return (f"\n\nSearch results already retrieved for you (query: {query!r}), best first:\n" + "\n".join(lines)
                + "\nUse them. Search again with different wording if they miss part of the topic.")

    def _queries(self, tb, task, trace, text, force=False):
        """Up to 3 short rewordings of the request for keyword search; [] when switched off or unreadable."""
        if not (self.expand_queries or force):
            return []
        _, obj = self._ask(tb, task, trace, use_tools=False, user_prompt=prompts.QUERIES.format(text=text))
        qs = [str(x).strip() for x in (obj.get("queries") or []) if isinstance(x, str) and x.strip()]
        trace["queries"] = qs[:3]
        return qs[:3]

    @staticmethod
    def _not_in_library(tb, pids):
        """The requested IDs the library has no record of. A transient transport error is not proof of absence."""
        out = []
        for pid in pids:
            r = tb.call("get_metadata", {"paper_id": pid})
            if "error" in r and not str(r["error"]).startswith(("transport failure", "tool budget")):
                out.append(pid)
        return out

    def _any_relevant(self, tb, task, trace, ids):
        """Ask, paper by paper, whether the top candidates are about the topic itself. A trap topic shares
        general words with the library ("LLM agents") but not its subject, and a yes/no question about
        three abstracts is a steadier judgment than an impression of a page of search results."""
        topic = task["input"].get("topic") or task["input"].get("question", "")
        blocks = []
        for pid in ids:
            meta = tb.call("get_metadata", {"paper_id": pid}).get("result") or {}
            blocks.append(f"[{pid}] {meta.get('title') or tb.titles.get(pid, '')}\n{(meta.get('abstract') or '')[:1500]}")
        missing = (trace.get("coverage") or {}).get("missing") or []
        template = prompts.RELEVANCE_Q if task["type"] == "grounded_claims" else prompts.RELEVANCE
        _, obj = self._ask(tb, task, trace, use_tools=False, user_prompt=template.format(
            topic=topic, papers="\n\n".join(blocks),
            missing=f"Topic words that appear in none of the top 40 search hits: {', '.join(missing)}.\n" if missing else ""))
        verdicts = obj.get("verdicts") if isinstance(obj.get("verdicts"), dict) else {}
        said = {clean_id(k): str(v).strip().lower() for k, v in verdicts.items()}
        trace["relevance"] = said
        if not said:                         # no readable verdict: keep the answer rather than guess a trap
            return True
        return any(v.startswith("yes") for v in said.values())

    def _any_relevant_each(self, tb, task, trace, ids):
        """find_papers: judge each top candidate on its own. The model first says in one sentence what the paper
        itself studies, then answers whether it is a paper about the topic, as a sceptical reviewer. Asked about three
        abstracts at once, it passed papers from a neighbouring field (adversarial robustness for certified robustness)."""
        topic = task["input"].get("topic") or task["input"].get("question", "")
        said, notes = {}, {}
        for pid in ids:
            meta = tb.call("get_metadata", {"paper_id": pid}).get("result") or {}
            _, obj = self._ask(tb, task, trace, use_tools=False, system_extra=prompts.SCEPTIC,
                               user_prompt=prompts.RELEVANCE_PAPER.format(pid=pid, topic=topic,
                                   title=meta.get("title") or tb.titles.get(pid, ""), abstract=(meta.get("abstract") or "")[:1500]))
            ans = str(obj.get("answer", "")).strip().lower()
            if ans:
                said[pid] = ans
                notes[pid] = str(obj.get("summary", ""))[:200]
        trace["relevance"] = said
        trace["relevance_summary"] = notes
        if not said:                         # no readable verdict: keep the answer rather than guess a trap
            return True
        return any(v.startswith("yes") for v in said.values())

    def _library_lacks(self, tb, trace, task_type):
        """True when even the best search hit is weak: the library most likely has nothing on the topic (a trap).
        The threshold is chosen from dev data with calibrate_trap.py; without one the check only records the score."""
        hits = getattr(tb, "prefetch_hits", [])
        top = max((float(h.get("score") or 0) for h in hits if isinstance(h, dict)), default=0.0)
        trace["coverage"] = {"top_score": round(top, 1), **coverage(getattr(tb, "prefetch_query", ""), hits)}
        limit = self.trap_scores.get(task_type)
        return limit is not None and top < limit

    # ---- find_papers ----
    def find_papers(self, task, tb, trace):
        prompt = prompts.user(task) + self._prefetch(tb, task["input"].get("topic", ""))
        if self._library_lacks(tb, trace, task["type"]):
            return abstain("The best search results are only weak matches: the library has nothing on this topic.")
        ab, out = self._ask(tb, task, trace, user_prompt=prompt)
        ids = [clean_id(i) for i in out.get("ranked_ids") or [] if isinstance(i, str)]
        ids = list(dict.fromkeys(i for i in ids if i in tb.seen))
        if ab and not ids:
            return abstain(out.get("reason") or "No paper in the library matches the topic.")
        if trace.get("parse_error") and not ids:
            ids = tb.ranked_candidates()[:MAX_RANKED]      # the model's answer was unreadable; use the search ranking
        if not ids:
            return abstain("No relevant paper was found in the library.")
        check = self._any_relevant_each if self.fp_sceptic else self._any_relevant
        if self.relevance_check and not check(tb, task, trace, ids[:3]):
            return abstain("None of the best candidates is actually about this topic; the library does not cover it.")
        if self.fill_ranking and len(ids) < MAX_RANKED:    # extra low-ranked IDs can raise nDCG@10, never lower it
            ids += tb.ranked_candidates(exclude=ids)[:MAX_RANKED - len(ids)]
        return {"abstain": False, "output": {"ranked_ids": ids[:MAX_RANKED]}}

    # ---- comparison_table ----
    def comparison_table(self, task, tb, trace):
        missing = self._not_in_library(tb, [clean_id(p) for p in task["input"].get("paper_ids") or []])
        if missing:
            trace["not_in_library"] = missing
            return abstain(f"The library has no paper {', '.join(missing)}, so its row cannot be filled from the library.")
        if self.table_per_paper:
            return self._table_lite(task, tb, trace)
        ab, out = self._ask(tb, task, trace)
        if ab:
            return abstain(out.get("reason") or "The library does not contain these papers.")
        cols = task["input"].get("columns", [])
        wanted = [clean_id(p) for p in task["input"].get("paper_ids") or []]
        ver = Verifier(tb)
        rows = {}
        for r in out.get("rows") or []:
            if not isinstance(r, dict):
                continue
            pid = clean_id(r.get("paper_id"))
            if pid in rows or (not wanted and pid not in tb.seen):
                continue
            rows[pid] = self._clean_row(pid, r, cols, ver)
        if wanted:
            for pid in wanted:               # a missing row makes every cell in it wrong
                rows.setdefault(pid, {"paper_id": pid, "cells": {c["name"]: NOT_REPORTED for c in cols}, "evidence": {}})
            rows = {pid: rows[pid] for pid in wanted}
        if not rows:
            return abstain("No usable rows could be produced from the library.")
        return {"abstain": False, "output": {"rows": list(rows.values())}}

    # ---- comparison_table for small models: code reads, the model fills one paper's cells per call ----
    SECTION_PRIORITY = ("result", "experiment", "evaluation", "empirical", "analysis", "ablation")

    def _excerpt(self, tb, pid, keywords, max_chars=3500, section_scores=None):
        """(title, abstract, excerpt) for one paper, or None if it is not in the library.
        Sections the column search hit hardest come first; names like "Results" are the fallback."""
        secs = tb.call("list_sections", {"paper_id": pid}).get("result")
        if not secs:
            return None
        meta = tb.call("get_metadata", {"paper_id": pid}).get("result") or {}
        hit = sorted((section_scores or {}).get(pid, {}).items(), key=lambda kv: -kv[1])
        picked = list(dict.fromkeys([n for n, _ in hit if n in secs]
                                    + [n for key in self.SECTION_PRIORITY for n in secs if key in n.lower()]))
        lines = []
        for name in picked[: 2 if self.tool_budget is None else 1]:
            text = tb.call("read", {"paper_id": pid, "section": name}).get("result")
            if text:
                lines += table_rows(text)
        def score(ln):
            low = ln.lower()
            return sum(1 for k in keywords if k in low) + (1 if re.search(r"\d", ln) else 0)
        ranked = sorted(range(len(lines)), key=lambda i: -score(lines[i]))
        chosen, used = [], 0
        for i in ranked:
            if used + len(lines[i]) > max_chars:
                continue
            chosen.append(i)
            used += len(lines[i])
        excerpt = "\n".join(lines[i] for i in sorted(chosen))
        return meta.get("title", ""), (meta.get("abstract") or ""), excerpt

    @staticmethod
    def _section_scores(tb, pids, query):
        """{paper: {section: summed BM25 score}} from one search for the columns' wording: the section that
        holds the numbers is often "Experiments: Question Answering", not one named "Results"."""
        out = {}
        for h in tb.call("search", {"query": query, "k": 300}).get("result") or []:
            if not isinstance(h, dict) or h.get("paper_id") not in pids:
                continue
            sec = h.get("section") or ""
            if not quotable(sec) or sec.lower().startswith(("reference", "bibliograph")):
                continue
            out.setdefault(h["paper_id"], {})
            out[h["paper_id"]][sec] = out[h["paper_id"]].get(sec, 0.0) + float(h.get("score") or 0)
        return out

    STOP = frozenset("the and for from with its this that paper papers own best model models reported reports report "
                     "main what which how whether over each per are was were has have not into".split())
    CAPTION = CAPTION_START

    @staticmethod
    def _stems(words):
        return {w[:4] for w in words if len(w) >= 4}

    def _table_excerpt(self, tb, pid, keywords, max_chars=8000, text_words=(), rebuild=None):
        """(title, abstract, excerpt) built around the paper's tables, or None if the paper cannot be read.
        Numbers asked for in a comparison table almost always sit in one of the paper's own tables, so every
        table (caption plus its rows) is scored against the columns' wording and the best ones are shown whole;
        sentences with numbers and column words fill the rest."""
        text = tb.call("read", {"paper_id": pid}).get("result")
        if not text:
            return None
        meta = tb.call("get_metadata", {"paper_id": pid}).get("result") or {}
        keys = {k for k in keywords if k not in self.STOP}
        tables, sentences, prose = [], [], []
        stems = self._stems(w for w in text_words if w not in self.STOP)   # words of the text and enum columns
        for block in re.split(r"\n(?=## )", "\n" + text):
            head, _, body = block.strip().partition("\n")
            sec = head[3:].strip()
            if not quotable(sec) or sec.lower().startswith(("reference", "bibliograph", "acknowledg")):
                continue
            lines = table_rows(body)
            used = set()
            if stems:                     # descriptive columns are answered in the method text, not in tables
                flow = " ".join(ln for ln in lines if " | " not in ln)
                prose.extend((sec, sent) for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", flow) if 40 <= len(sent) <= 400)
            whole = find_tables(body) if self.whole_tables else []
            if whole:                     # every table cut out whole: header, all rows and caption
                used.update(j for j, ln in enumerate(lines) if " | " in ln or self.CAPTION.match(ln))
            for i, ln in enumerate(lines if not whole else []):
                if not self.CAPTION.match(ln):
                    continue
                span = [j for j in range(max(0, i - 3), min(len(lines), i + 4)) if j == i or j == i + 1
                        or lines[j].count(" | ") >= 3]
                used.update(span)
                whole.append((None, "\n".join(lines[j] for j in span)))
            for cap_line, cells in whole:
                raw = None
                if cap_line is None:
                    chunk = cells
                    i_cap = chunk.split("\n")
                else:
                    chunk = cap_line + "\n" + "\n".join(table_rows("\n".join(cells)))
                    i_cap, raw = [cap_line], (cap_line, cells)
                low = chunk.lower()
                nums = len(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", chunk))
                cap = next((x for x in i_cap if self.CAPTION.match(x)), i_cap[0]).lower()
                score = (sum(1 for k in keys if k in low) + sum(1 for k in keys if k in cap) + (3 if re.search(r"(?i)main (results|table)", cap) else 0)
                         + (2 if nums >= 6 else 0))
                tables.append((score, sec, chunk, raw))
            for j, ln in enumerate(lines):
                if j in used:
                    continue
                if not re.search(r"\d", ln):
                    continue
                low = ln.lower()
                score = sum(1 for k in keys if k in low) + (1 if any(k in sec.lower() for k in self.SECTION_PRIORITY) else 0)
                if score:
                    sentences.append((score, j, sec, ln))
        out, used_chars = [], 0
        if self.caption_list and tables:
            # what a reader skims first: every table's caption, so a table whose rows do not fit still says what it holds
            caps = [re.sub(r"\s+", " ", c.split("\n", 1)[0])[:110] for _, _, c, _ in tables][:30]
            out.append("[all tables in the paper, captions only]\n" + "\n".join(caps))
        rebuilt = 0
        for score, sec, chunk, raw in sorted(tables, key=lambda t: -t[0]):
            if score == 0 or used_chars + len(chunk) > max_chars * 0.7:
                continue
            if rebuild and raw and rebuilt < self.rebuild_tables and 6 <= len(raw[1]) <= 300:
                rebuilt += 1              # the best tables: header and rows put back together, one value per line
                chunk = rebuild(*raw) or chunk
            out.append(f"[table, section {sec}]\n{chunk}")
            used_chars += len(chunk)
        if prose:
            # a column word found in every other sentence ("retrieval" in a retrieval paper) says little; weigh rare ones up
            low = [sent.lower() for _, sent in prose]
            df = {st: sum(1 for x in low if re.search(r"\b" + st, x)) for st in stems}
            weight = {st: 1 / math.log(2 + n) for st, n in df.items() if n}
            ranked = []
            for (sec, sent), x in zip(prose, low):
                hit = [st for st in weight if re.search(r"\b" + st, x)]
                if len(hit) >= 2:
                    ranked.append((sum(weight[st] for st in hit), sec, sent))
            out.append("[sentences about the descriptive columns]")
            budget = used_chars + max_chars * 0.2
            for _, sec, sent in sorted(ranked, key=lambda t: -t[0]):
                if used_chars + len(sent) > budget:
                    continue
                out.append(sent)
                used_chars += len(sent)
            out.append("[sentences with numbers]")
        for score, _, sec, ln in sorted(sentences, key=lambda t: -t[0]):
            if used_chars + len(ln) > max_chars:
                continue
            out.append(ln)
            used_chars += len(ln)
        return meta.get("title", ""), (meta.get("abstract") or ""), "\n".join(out)

    def _table_lite(self, task, tb, trace):
        inp = task["input"]
        cols = inp.get("columns", [])
        pids = [clean_id(p) for p in inp.get("paper_ids") or []]
        if not pids:                      # "find the papers yourself": the topic may be one the library lacks
            self._prefetch(tb, inp.get("topic", ""))
            self._library_lacks(tb, trace, task["type"])
            pids = tb.ranked_candidates()[:4]
            if self.relevance_check and pids and not self._any_relevant(tb, task, trace, pids[:3]):
                return abstain("No paper in the library studies this topic, so there is no table to fill.")
        words = set(re.findall(r"[a-z0-9]+", " ".join([inp.get("topic", "")] + [f"{c['name'].replace('_', ' ')} {c.get('setting', '')}" for c in cols]).lower()))
        keywords = {w for w in words if len(w) >= 3} | {"table", "accuracy", "score", "results"}
        text_words = set(re.findall(r"[a-z0-9]+", " ".join(f"{c['name'].replace('_', ' ')} {c.get('setting', '')}"
                                                          for c in cols if c.get("type") != "numeric").lower()))
        section_scores = self._section_scores(tb, pids, " ".join(
            [inp.get("topic", "")] + [f"{c['name'].replace('_', ' ')} {c.get('setting', '')}" for c in cols]))
        ver, rows = Verifier(tb), {}
        for pid in pids:
            ex = (self._table_excerpt(tb, pid, keywords, self.table_chars, rebuild=lambda cap, cells: self._rebuild_table(
                      tb, task, trace, cap, cells)) if self.table_tables
                  else self._excerpt(tb, pid, keywords, self.table_chars, section_scores))
            if ex is None:
                continue
            title, abstract, excerpt = ex
            prompt = prompts.TABLE_PAPER.format(pid=pid, title=title, abstract=abstract, excerpt=excerpt, columns=_columns(cols))
            _, obj = self._ask(tb, task, trace, user_prompt=prompt, use_tools=False)
            rows[pid] = self._clean_row(pid, {"cells": obj.get("cells"), "evidence": obj.get("evidence")}, cols, ver)
            text_cols = [c for c in cols if c.get("type") == "text"]
            if text_cols and self.table_tables:
                # Text columns describe the method, which tables rarely state: a second call sees the method sentences
                # alone, so they cannot pull the number reading of the first call off course.
                _, _, ex2 = self._table_excerpt(tb, pid, set(), self.table_chars, text_words)
                method = ex2.split("[sentences about the descriptive columns]")[-1].split("[sentences with numbers]")[0].strip()
                if method:
                    _, obj2 = self._ask(tb, task, trace, use_tools=False, user_prompt=prompts.TABLE_TEXT.format(
                        pid=pid, title=title, abstract=abstract, excerpt=method, columns=_columns(text_cols)))
                    got = self._clean_row(pid, {"cells": obj2.get("cells"), "evidence": obj2.get("evidence")}, text_cols, ver)
                    for c in text_cols:
                        if got["cells"].get(c["name"], NOT_REPORTED) != NOT_REPORTED:
                            rows[pid]["cells"][c["name"]] = got["cells"][c["name"]]
                            rows[pid]["evidence"].pop(c["name"], None)
                            if c["name"] in got["evidence"]:
                                rows[pid]["evidence"][c["name"]] = got["evidence"][c["name"]]
                    trace["text_pass"] = trace.get("text_pass", 0) + 1
        for pid in pids:
            rows.setdefault(pid, {"paper_id": pid, "cells": {c["name"]: NOT_REPORTED for c in cols}, "evidence": {}})
        num = [c["name"] for c in cols if c.get("type") == "numeric"]
        blank = num and all(rows[p]["cells"].get(n) == NOT_REPORTED for p in pids for n in num)
        trace["numbers_found"] = not blank
        # No paper reports any of the numbers asked for: either the table asks about something these papers do not
        # study (a trap), or the papers were misread. Ask whether they are about the topic before giving up.
        if blank and self.relevance_check and not self._any_relevant(tb, task, trace, pids[:3]):
            return abstain("None of these papers reports what the table asks for; they do not study this topic.")
        return {"abstain": False, "output": {"rows": [rows[p] for p in pids]}}

    def _rebuild_table(self, tb, task, trace, caption, cells):
        """The model puts a table's cells (one per line, layout lost) back into header and rows; the code checks that
        it kept every row the same width and wrote no number the cells lack, then writes one line per value:
        "row label | column header = value". None if the rebuild fails the check."""
        _, obj = self._ask(tb, task, trace, use_tools=False, user_prompt=prompts.TABLE_REBUILD.format(
            caption=caption, cells="\n".join(cells)))
        trace["table_rebuild"] = trace.get("table_rebuild", 0) + 1
        header, rows = obj.get("header"), obj.get("rows")
        if not (isinstance(header, list) and len(header) >= 2 and isinstance(rows, list) and rows):
            return None
        rows = [[str(x).strip() for x in r] for r in rows if isinstance(r, list)]
        if not rows or any(len(r) != len(header) for r in rows):
            return None
        src = TABLE_NUM.findall("\n".join(cells))
        got = [n for r in rows for n in TABLE_NUM.findall(" ".join(r[1:]))]
        values = [n for c in cells if not re.search(r"[A-Za-z@]", c) for n in TABLE_NUM.findall(c)]   # pure value cells
        if not got or any(n not in src for n in got) or len(got) < 0.8 * len(values):
            return None
        trace["table_rebuilt"] = trace.get("table_rebuilt", 0) + 1
        head = [str(h).strip() for h in header]
        lines = [f"{r[0]} | {head[j]} = {r[j]}" for r in rows for j in range(1, len(head)) if r[j] not in ("", "-")]
        return caption + "\n[rebuilt: row | column = value]\n" + "\n".join(lines)

    @staticmethod
    def _clean_row(pid, row, cols, ver):
        cells_in, ev_in = row.get("cells") or {}, row.get("evidence") or {}
        cells, evidence = {}, {}
        for c in cols:
            name, v = c["name"], cells_in.get(c["name"])
            if v is None or str(v).strip() == "":
                cells[name] = NOT_REPORTED
                continue
            if str(v).strip().upper().replace(" ", "_") == NOT_REPORTED:
                cells[name] = NOT_REPORTED
                continue
            if c["type"] == "numeric":
                num = numeric_string(v)
                if num is None or not ver.number_in_text(pid, num):      # a number the tools never showed is invented
                    cells[name] = NOT_REPORTED
                    continue
                cells[name] = num
                ev = ev_in.get(name)
                if not ver.evidence_ok(pid, ev, num):
                    ev = ver.sentence_with_number(pid, num)
                if ev:
                    evidence[name] = ev
            elif c["type"] == "enum" and c.get("allowed"):
                cells[name] = match_enum(v, c["allowed"]) or str(v)
                if ver.quote_in_text(pid, ev_in.get(name)):
                    evidence[name] = ev_in[name]
            else:
                cells[name] = str(v)
                if ver.quote_in_text(pid, ev_in.get(name)):
                    evidence[name] = ev_in[name]
        return {"paper_id": pid, "cells": cells, "evidence": evidence}

    # ---- citation_links (no model) ----
    def citation_links(self, task, tb, trace):
        ids = [clean_id(p) for p in task["input"].get("paper_ids") or []]
        res = citations.solve(tb, ids, self.tool_budget)
        trace["citations"] = res.pop("info")
        return res

    @staticmethod
    def _absent_words(tb, trace, most=4):
        """Second, model-free signal for a claims trap: a topic word that the first search missed and that a
        search for the word alone does not find either, so the library never mentions it ("Mamba", "QLoRA").
        The yes/no relevance verdict alone was too eager on real questions, so both must agree before abstaining."""
        words = (trace.get("coverage") or {}).get("missing") or []
        absent = []
        for w in words[:most]:
            hits = tb.call("search", {"query": w, "k": 10}).get("result") or []
            if tb.exhausted:
                break
            text = " ".join(f"{h.get('title', '')} {h.get('snippet', '')}" for h in hits if isinstance(h, dict)).lower()
            toks = set(re.findall(r"[a-z0-9]+", text))
            if w not in toks and w[:6] not in {t[:6] for t in toks}:
                absent.append(w)
        trace["absent_words"] = absent
        return absent

    # ---- grounded_claims ----
    def grounded_claims(self, task, tb, trace):
        q = task["input"].get("question", "")
        base = prompts.user(task) + self._prefetch(tb, q, show=8, extra=self._queries(tb, task, trace, q))
        if self._library_lacks(tb, trace, task["type"]):
            return abstain("The best search results are only weak matches: the library has nothing on this topic.")
        ab, out = self._ask(tb, task, trace, user_prompt=base)
        ver = Verifier(tb)
        if ab and not out.get("claims"):
            # The model's refusal alone was wrong on real questions; abstain only if the top papers are off topic too.
            on_topic = self._on_topic(tb, task, trace)
            if not on_topic:
                return abstain(out.get("reason") or "No paper in the library addresses the question.")
            trace["refusal_overruled"] = True
            out = {"claims": self._quote_claims(tb, task, on_topic, ver)}
        good, bad = self._filter_claims(out.get("claims"), ver)
        if len(good) < 3 and bad and not tb.exhausted:
            trace["repair"] = True
            problems = "\n".join(f"- paper {c.get('paper_id')}: {why}. Quote was: {str(c.get('quote'))[:160]!r}" for c, why in bad[:6])
            have = "\n".join(f"- paper {c['paper_id']}: {c['text']}" for c in good) or "none"
            prompt = (base + "\n\nA first draft was checked against the library text. These claims were rejected:\n"
                      + problems + "\nThese claims were accepted:\n" + have +
                      "\n\nRead the exact passage again (read the section; do not quote from memory), fix or replace the rejected claims, "
                      "and return the complete corrected JSON, accepted claims included.")
            ab2, out2 = self._ask(tb, task, trace, user_prompt=prompt, max_calls=6)
            good2, _ = self._filter_claims(out2.get("claims"), ver)
            good = self._merge_claims(good, good2)      # keep every verified claim from both drafts
        cited = list(dict.fromkeys(c["paper_id"] for c in good))[:3]
        if cited and self.relevance_check and not self._any_relevant(tb, task, trace, cited):
            if self._absent_words(tb, trace):
                return abstain("The papers the claims come from do not study what the question asks about; the library does not answer it.")
            if self.second_look:
                found = self._second_look(tb, task, trace, q, cited)
                if not found:
                    return abstain("Neither the first search nor reworded searches found a paper that studies what the "
                                   "question asks about; the library does not answer it.")
                extra = self._quote_claims(tb, task, found, ver)
                trace["second_look_claims"] = len(extra)
                good = self._merge_claims(extra, good)
        # Screening runs even when no draft claim survived: otherwise the fill below would add claims from papers no
        # relevance check ever saw (a combination trap in our own set was answered that way).
        if self.screen_candidates and not tb.exhausted:
            good = self._screen_candidates(tb, task, trace, base, good, ver)
        elif self.claim_fill and len({c["paper_id"] for c in good}) < MIN_CLAIM_PAPERS and not tb.exhausted:
            good = self._fill_claims(tb, task, trace, base, good, ver)
        if not good:              # the drafts' quotes all failed: quote the on-topic papers directly rather than give up
            on_topic = self._on_topic(tb, task, trace)
            good = self._quote_claims(tb, task, on_topic, ver) if on_topic else []
            trace["quote_fallback"] = len(good)
        if not good:
            return abstain("No claim could be supported by a verbatim quote from the library.")
        good = good[:MAX_CLAIMS]
        answer = " ".join(c["text"] for c in good)                    # the model's free-text answer is unchecked, so it is not used
        return {"abstain": False, "output": {"answer": answer, "claims": good}}

    def _second_look(self, tb, task, trace, q, cited):
        """The cited papers are all judged off topic, yet every topic word is in the library. That is either a
        combination trap (each word studied, never together) or a real question whose right paper the BM25 search
        missed (no stemming). Search again with the model's rewordings: if a new candidate is judged on topic, answer
        from it; if none is, abstain. Returns the on-topic new IDs, or []."""
        trace["relevance_cited"] = dict(trace.get("relevance") or {})
        queries = self._queries(tb, task, trace, q, force=True)
        new = []
        for query in queries:
            hits = tb.call("search", {"query": query, "k": 10}).get("result") or []
            if tb.exhausted:
                break
            for h in hits[:3]:
                p = h.get("paper_id") if isinstance(h, dict) else None
                if p and p not in cited and p not in new:
                    new.append(p)
        new = new[:4]
        trace["second_look"] = new
        if not new or not self._any_relevant(tb, task, trace, new):
            return []
        said = trace.get("relevance") or {}
        return [p for p in new if str(said.get(p, "")).startswith("yes")]

    def _on_topic(self, tb, task, trace):
        """IDs among the top search candidates that the yes/no check says study the question; [] if none or disabled."""
        if not self.relevance_check:
            return []
        cands = tb.ranked_candidates()[:3]
        if not cands or not self._any_relevant(tb, task, trace, cands):
            return []
        said = trace.get("relevance") or {}
        return [p for p in cands if str(said.get(p, "")).startswith("yes")] or cands

    def _quote_claims(self, tb, task, pids, ver, per_paper=1):
        """Claims made by code: for each paper, the sentence of its abstract or of the search snippets that shares the
        most words with the question, quoted verbatim and stated as what the paper says. Verbatim by construction."""
        words = set(content_words(task["input"].get("question", "")))
        out = []
        for pid in pids:
            meta = tb.call("get_metadata", {"paper_id": pid}).get("result") or {}
            pieces = [meta.get("abstract") or ""] + [whole_words(h.get("snippet")) for h in getattr(tb, "prefetch_hits", [])
                                                     if isinstance(h, dict) and h.get("paper_id") == pid]
            sents = []
            for piece in pieces:
                for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(piece.split())):
                    n = len(sent.split())
                    if 10 <= n <= 60 and sent[0].isupper() and sent.rstrip()[-1:] in ".!?":
                        sents.append((len(words & set(content_words(sent))), sent))
            for _, sent in sorted(sents, key=lambda t: -t[0])[:4]:
                c = {"text": sent, "paper_id": pid, "quote": sent}
                if ver.check_claim(c)[0]:
                    out.append(c)
                    if sum(1 for x in out if x["paper_id"] == pid) >= per_paper:
                        break
        return out

    @staticmethod
    def _merge_claims(first, second):
        keys = {(c["paper_id"], c["quote"]) for c in first}
        return first + [c for c in second if (c["paper_id"], c["quote"]) not in keys]

    def _screen_candidates(self, tb, task, trace, base, good, ver):
        """Which papers the answer covers is no longer left to the draft: each of the question's top search candidates
        that the draft did not cite is judged on its own (title and abstract, yes/no), and every "yes" gets a claim."""
        q = task["input"].get("question", "")
        cited = {c["paper_id"] for c in good}
        cands = []
        for h in getattr(tb, "prefetch_hits", []):
            p = h.get("paper_id") if isinstance(h, dict) else None
            if p and p not in cands:
                cands.append(p)
        cands = [p for p in cands[:self.screen_top] if p not in cited]
        verdicts = {}
        for pid in cands:
            meta = tb.call("get_metadata", {"paper_id": pid}).get("result") or {}
            _, obj = self._ask(tb, task, trace, use_tools=False, user_prompt=prompts.RELEVANCE_ONE.format(
                question=q, pid=pid, title=meta.get("title") or tb.titles.get(pid, ""), abstract=meta.get("abstract") or ""))
            verdicts[pid] = str(obj.get("verdict", "")).strip().lower()
        trace["screen"] = verdicts
        yes = [p for p in cands if verdicts.get(p, "").startswith("yes")]
        if not yes:
            return good
        good = self._fill_claims(tb, task, trace, base, good, ver, only=yes)
        missing = [p for p in yes if p not in {c["paper_id"] for c in good}]
        if missing:                       # the model skipped a paper judged relevant: quote its best sentence directly
            extra = self._quote_claims(tb, task, missing, ver)
            trace["screen_quoted"] = len(extra)
            good = self._merge_claims(good, extra)
        return good

    def _fill_claims(self, tb, task, trace, base, good, ver, only=None):
        """Few papers cited: offer the model the other papers the search surfaced, one claim each where they apply.
        An answer drawn from one or two papers misses most of the evidence a reader would want."""
        cited = {c["paper_id"] for c in good}
        cands, seen = [], set()
        for h in getattr(tb, "prefetch_hits", []):
            p = h.get("paper_id") if isinstance(h, dict) else None
            if p and p not in cited and p not in seen and (only is None or p in only):
                seen.add(p)
                cands.append(f"- {p} | {h.get('title', '')}")
        if not cands:
            return good
        trace["claim_fill"] = True
        have = "\n".join(f"- paper {c['paper_id']}: {c['text']}" for c in good) or "none"
        prompt = (base + "\n\nVerified claims so far (keep them; do not repeat them):\n" + have +
                  "\n\nThese papers also came up in the search and are not cited yet:\n" + "\n".join(cands[:6]) +
                  "\n\nFor each of them that directly addresses the question, read the relevant section and write one claim "
                  "with a verbatim quote from its abstract or body. Skip any paper that does not address the question; "
                  "a weak claim is worse than none. Return the JSON with only the new claims.")
        _, out = self._ask(tb, task, trace, user_prompt=prompt, max_calls=6)
        new, _ = self._filter_claims(out.get("claims"), ver)
        trace["claim_fill_added"] = len([c for c in new if c["paper_id"] not in cited])
        return self._merge_claims(good, new)

    @staticmethod
    def _filter_claims(claims, ver):
        good, bad, seen = [], [], set()
        for c in claims or []:
            if not isinstance(c, dict):
                continue
            c = {"text": str(c.get("text") or ""), "paper_id": clean_id(c.get("paper_id")), "quote": str(c.get("quote") or "")}
            key = (c["paper_id"], c["quote"])
            if key in seen:
                continue
            seen.add(key)
            ok, why = ver.check_claim(c)
            (good if ok else bad).append(c if ok else (c, why))
        return good, bad

    # ---- followup_questions ----
    def followup_questions(self, task, tb, trace):
        missing = self._not_in_library(tb, [clean_id(p) for p in task["input"].get("paper_ids") or []])
        if missing:
            trace["not_in_library"] = missing
            return abstain(f"The library has no paper {', '.join(missing)}; follow-up questions would not be grounded in it.")
        prompt = prompts.user(task)
        if self.lite:
            prompt += self._prefetch(tb, f"{task['input'].get('topic', '')} limitations future work", show=10)
        ab, out = self._ask(tb, task, trace, user_prompt=prompt)
        qs = [q.strip() for q in out.get("questions") or [] if isinstance(q, str) and q.strip()]
        if ab and not qs:
            return abstain(out.get("reason") or "The library does not support follow-up questions here.")
        if not qs:
            return abstain("No follow-up question could be produced.")
        return {"abstain": False, "output": {"questions": qs[:MAX_QUESTIONS]}}
