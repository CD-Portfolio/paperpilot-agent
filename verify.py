"""Checks that mirror the scorer, run on the agent's own answer before it is sent.

The scorer's rules are public (scoring/normalize.py, scoring/score.py), so we reuse
its functions instead of approximating them. A claim that would score zero for a
bad quote, a short quote or an unbacked number is cheaper to fix or drop here.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scoring"))
from normalize import normalize, numbers_in, parse_number, quote_match  # noqa: E402
from score import MIN_QUOTE_WORDS, claim_numbers_backed  # noqa: E402

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


class Verifier:
    def __init__(self, toolbox):
        self.tb = toolbox
        self._norm = {}

    def norm_text(self, pid):
        """Normalized text of everything the tools have shown us for this paper."""
        parts = self.tb.texts.get(pid, [])
        cached = self._norm.get(pid)
        if cached is None or cached[0] != len(parts):
            cached = (len(parts), normalize("\n\n".join(parts)))
            self._norm[pid] = cached
        return cached[1]

    def check_claim(self, claim):
        """(ok, reason). Mirrors score_grounded_claims, minus the judge."""
        pid = str(claim.get("paper_id") or "")
        quote = claim.get("quote") or ""
        text = claim.get("text") or ""
        if pid not in self.tb.seen:
            return False, f"paper_id {pid!r} was never returned by a tool"
        if len(normalize(quote).split()) < MIN_QUOTE_WORDS:
            return False, f"quote has fewer than {MIN_QUOTE_WORDS} words"
        title = normalize(self.tb.titles.get(pid) or "")
        if title and normalize(quote).strip(" .") in title:
            return False, "quote is the paper's title, which the scorer does not accept; quote a sentence from the abstract or body"
        norm = self.norm_text(pid)
        span = quote_match(quote, norm)
        if span is None:
            return False, "quote not found verbatim in the abstract or body text read for this paper (titles and front matter do not count; or a number in it differs)"
        if self._cut_off(pid, quote):
            return False, "quote ends where the search snippet was cut off, probably in the middle of a word"
        passage = norm[max(0, span[0] - 500):span[1] + 500]
        if not claim_numbers_backed(text, passage):
            return False, "a number in the claim text does not appear in the quoted passage"
        return True, ""

    def _cut_off(self, pid, quote):
        """The quote runs to the very end of a passage we saw and has no closing punctuation: a truncated snippet."""
        if re.search(r"[.!?)\]\"'”’]\s*$", quote.strip()):
            return False
        for piece in self.tb.texts.get(pid, []):
            np_ = normalize(piece)
            sp = quote_match(quote, np_)
            if sp is not None:
                return np_[sp[1]:].strip() == ""
        return False

    def sentence_with_number(self, pid, value, min_words=6):
        """A verbatim sentence or table row from this paper that contains the number."""
        want = parse_number(value)
        if want is None:
            return None
        for piece in self.tb.texts.get(pid, []):
            for sent in SENT_SPLIT.split(piece):
                if len(sent.split()) < min_words:
                    continue
                if any(abs(float(n) - want) < 1e-9 for n in numbers_in(sent)):
                    return sent.strip()
        return None

    def quote_in_text(self, pid, quote):
        return bool(quote) and quote_match(str(quote), self.norm_text(pid)) is not None

    def number_in_text(self, pid, value):
        """The number appears in what the tools showed for this paper (also as a fraction or a percent of it)."""
        want = parse_number(value)
        if want is None:
            return False
        have = {float(n) for n in numbers_in(self.norm_text(pid))}
        return any(abs(want - h) < 1e-9 or abs(want / 100 - h) < 1e-9 or abs(want * 100 - h) < 1e-9 for h in have)

    def evidence_ok(self, pid, quote, value):
        if not quote:
            return False
        want = parse_number(value)
        if want is None:
            return True
        norm = self.norm_text(pid)
        span = quote_match(quote, norm)
        return span is not None and any(abs(float(n) - want) < 1e-9 for n in numbers_in(quote))


def numeric_string(value):
    """'88.0%' / '88.0 ± 1.2' / '1,234' -> '88.0' / '88.0' / '1234'. None if there is no number."""
    s = str(value).replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s.split("±")[0])
    return m.group() if m else None


def match_enum(value, allowed):
    """Map the model's wording onto one of the allowed values, or return None."""
    v = normalize(str(value))
    for a in allowed:
        if normalize(a) == v:
            return a
    close = [a for a in allowed if normalize(a) in v or v in normalize(a)]
    return close[0] if len(close) == 1 else None
