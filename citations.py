"""Citation links by code, not by model.

The reference lists are long and matching them to titles is string work, so the
language model is not involved at all. For every paper in the set we read its
References section and look for (a) another set member's arXiv number or
(b) its title. Both papers must be in the set, as the scorer requires.
"""
import re

from rapidfuzz import fuzz

from verify import normalize

BROAD_QUERY = "large language models attack defense retrieval agents evaluation benchmark results"
REF_NAMES = ("references", "bibliography")
TITLE_THRESHOLD = 92


def _key(text):
    return re.sub(r"[^a-z0-9]+", " ", normalize(text)).strip()


def cites(refs_text, pid, title):
    """Does this reference list contain paper `pid` (by arXiv number or by title)?"""
    if re.search(rf"(?<![\d.]){re.escape(pid)}(?!\d)", refs_text):
        return True
    t = _key(title or "")
    if not t:
        return False
    hay = _key(refs_text)
    if len(t.split()) < 3:
        return bool(re.search(rf"\b{re.escape(t)}\b", hay))
    if t in hay:
        return True
    if len(t) >= 25 and fuzz.partial_ratio(t, hay) >= TITLE_THRESHOLD:
        return True
    head = _key((title or "").split(":")[0])          # main title without the subtitle
    return len(head.split()) >= 4 and head != t and fuzz.partial_ratio(head, hay) >= 96


def _read_references(tb, pid):
    out = tb.call("read", {"paper_id": pid, "section": "References"})
    if "result" in out:
        return out["result"]
    if "not in corpus" in str(out.get("error", "")):
        return None
    # The section may be called something else ("Bibliography", "REFERENCES AND NOTES").
    secs = tb.call("list_sections", {"paper_id": pid}).get("result") or []
    for name in secs:
        if any(n in name.lower() for n in REF_NAMES):
            out = tb.call("read", {"paper_id": pid, "section": name})
            return out.get("result")
    return None


def solve(tb, paper_ids, tool_budget=None):
    ids = list(dict.fromkeys(paper_ids))
    # With a tight budget (< 2 calls per paper) one broad search is a cheap way to learn many titles.
    if tool_budget is not None and tool_budget < 2 * len(ids) + 1:
        tb.call("search", {"query": BROAD_QUERY, "k": 300})
    refs = {}
    for pid in ids:
        text = _read_references(tb, pid)
        if text is not None:
            refs[pid] = text
    for pid in ids:                                    # titles still unknown
        if not tb.titles.get(pid) and not tb.exhausted:
            tb.call("get_metadata", {"paper_id": pid})
    edges = []
    for src, text in refs.items():
        for dst in ids:
            if dst != src and cites(text, dst, tb.titles.get(dst, "")):
                edges.append([src, dst])
    info = {"read_refs": len(refs), "known_titles": sum(1 for p in ids if tb.titles.get(p)), "papers": len(ids)}
    if not refs:
        return {"abstain": True, "output": {"reason": "None of the given papers has a readable reference list in the library."},
                "info": info}
    return {"abstain": False, "output": {"edges": edges}, "info": info}
