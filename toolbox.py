"""Everything the agent learns about the corpus passes through this class.

It does four jobs the plain reference agent does not:
  * cleans tool arguments, so a malformed call never reaches the bench;
  * caches results, so a repeated call costs nothing against the tool budget;
  * remembers every paper ID, title and passage that tools returned, which is
    what lets us reject invented IDs and unverifiable quotes before answering;
  * notices when the bench says the budget is used up and stops calling.
"""
import json
import re
import urllib.error
import urllib.request
from collections import defaultdict

MAX_K = 300
NOT_QUOTABLE = ("Title and abstract", "Front matter")   # scoring/score.py leaves these out of the quotable text


def quotable(section):
    return str(section or "").strip().lower() not in {s.lower() for s in NOT_QUOTABLE}
BUDGET_RE = re.compile(r"tool budget .* used up", re.I)


def clean_id(value):
    """'arXiv:2302.12173v2' -> '2302.12173'. Anything else comes back stripped."""
    s = str(value or "").strip()
    s = re.sub(r"(?i)^arxiv:\s*", "", s)
    return re.sub(r"(?i)v\d+$", "", s)


def whole_words(snippet):
    """A search snippet without a cut first or last word. The bench cuts snippets at a character offset, so they can
    start or end inside a word ("luation, we measure" for "evaluation, we measure"); a quote built on such a fragment
    passes a check against the snippet but fails the scorer's check against the full text."""
    words = str(snippet or "").split()
    if words and not words[0][:1].isupper():      # a capital first word is most likely a sentence start: keep it
        words = words[1:]
    if words and words[-1][-1:] not in ".!?":
        words = words[:-1]
    return " ".join(words)


class Toolbox:
    def __init__(self, tools_url, post=None, timeout=60):
        self.url = (tools_url or "").rstrip("/")
        self.timeout = timeout
        self._post = post or self._http_post
        self.calls = 0                      # calls that actually reached the bench
        self.exhausted = False              # the bench refused a call for budget reasons
        self._cache = {}
        self.seen = set()                   # IDs the tools have confirmed to be in the corpus
        self.titles = {}
        self.texts = defaultdict(list)      # paper_id -> passages usable for quote checks
        self.hits = defaultdict(float)      # paper_id -> summed search score (a candidate ranking)

    # ---- transport ----
    def _http_post(self, name, args):
        req = urllib.request.Request(f"{self.url}/{name}", data=json.dumps(args).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            try:
                out = json.loads(e.read())
            except ValueError:
                out = {}
            out.setdefault("error", f"HTTP {e.code} from {name}")
            return out
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            return {"error": f"transport failure: {e}"}

    # ---- argument hygiene ----
    @staticmethod
    def _clean_args(name, args):
        a = dict(args) if isinstance(args, dict) else {}
        if name == "search":
            try:
                k = int(a.get("k", 10))
            except (TypeError, ValueError):
                k = 10
            return {"query": str(a.get("query", "")).strip(), "k": max(1, min(k, MAX_K))}
        out = {"paper_id": clean_id(a.get("paper_id"))}
        if name == "read":
            sec = a.get("section")
            out["section"] = str(sec).strip() if sec and str(sec).strip() else None
        return out

    # ---- the call itself ----
    def call(self, name, args=None):
        """Returns the bench's dict: {"result": ...} or {"error": "..."}."""
        args = self._clean_args(name, args)
        key = name + json.dumps(args, sort_keys=True)
        if key in self._cache:
            return self._cache[key]
        if self.exhausted:
            return {"error": "tool budget used up; return your answer"}
        out = self._post(name, args)
        if not isinstance(out, dict):
            out = {"error": "unreadable tool response"}
        self.calls += 1
        if BUDGET_RE.search(str(out.get("error", ""))):
            self.exhausted = True
            return out
        if "error" in out and str(out["error"]).startswith("transport failure"):
            return out                       # transient: don't cache, the next try may work
        self._cache[key] = out
        if "result" in out:
            self._record(name, args, out["result"])
        return out

    def _record(self, name, args, result):
        pid = args.get("paper_id")
        if name == "search" and isinstance(result, list):
            for h in result:
                if not isinstance(h, dict) or "paper_id" not in h:
                    continue
                p = h["paper_id"]
                self.seen.add(p)
                self.titles.setdefault(p, h.get("title", ""))
                self.hits[p] += float(h.get("score") or 0)
                # The scorer quotes only abstract and body: the title-and-abstract chunk starts with the
                # title, and "Front matter" repeats title and authors, so neither counts as quotable text.
                if quotable(h.get("section")) and whole_words(h.get("snippet")):
                    self.texts[p].append(whole_words(h["snippet"]))
        elif name == "read" and isinstance(result, str):
            self.seen.add(pid)
            if args.get("section") is not None and not quotable(args["section"]):
                return
            if args.get("section") is None:     # the whole paper, as "## <name>\n<text>" blocks
                result = "\n\n".join(b for b in re.split(r"\n\n(?=## )", result)
                                     if quotable(b[3:].split("\n", 1)[0]))
            self.texts[pid].append(result)
        elif name == "list_sections":
            self.seen.add(pid)
        elif name == "get_metadata" and isinstance(result, dict):
            self.seen.add(pid)
            self.titles[pid] = result.get("title", "")
            if result.get("abstract"):
                self.texts[pid].append(result["abstract"])

    # ---- what the model sees ----
    def llm_call(self, name, args):
        out = self.call(name, args)
        if "error" in out:
            return f"error: {out['error']}"
        r = out.get("result")
        return r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)

    def ranked_candidates(self, exclude=()):
        """Papers that searches surfaced, best aggregate score first."""
        return [p for p, _ in sorted(self.hits.items(), key=lambda kv: -kv[1]) if p not in set(exclude)]
