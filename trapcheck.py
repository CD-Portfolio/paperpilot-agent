"""Does the library cover the words of the topic at all?

A trap asks for something the library does not contain ("protein structure prediction with diffusion models" in a
library about language models). A small model cannot tell, but the search results can: if a distinctive word of
the topic occurs in no title or snippet of the top hits, the library most likely has nothing on it.
"""
import re

STOP = set("""with from using based this that these those their about into over under between across through
toward towards approach approaches method methods model models study studies analysis survey review paper papers
learning large language neural network networks system systems task tasks data new novel recent work works
what which when where does how why are were been being have has had can could would should may might using used
use evaluation evaluating benchmark benchmarks improving improve improved effect effects role""".split())


def content_words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 4 and w not in STOP]


def coverage(topic, hits):
    """{'ratio': share of topic words found in no hit, 'missing': [...]}. Ratio is 0 when the topic has no content words."""
    words = list(dict.fromkeys(content_words(topic)))
    if not words:
        return {"ratio": 0.0, "missing": [], "best_hit": 1.0, "papers_half": 0}
    text = " ".join(f"{h.get('title', '')} {h.get('snippet', '')}" for h in hits if isinstance(h, dict)).lower()
    tokens = set(re.findall(r"[a-z0-9]+", text))
    prefixes = {t[:6] for t in tokens}

    def found(w):
        return w in tokens or w[:6] in prefixes
    missing = [w for w in words if not found(w)]

    def share(h):
        toks = set(re.findall(r"[a-z0-9]+", f"{h.get('title', '')} {h.get('snippet', '')}".lower()))
        pre = {x[:6] for x in toks}
        return sum(1 for w in words if w in toks or w[:6] in pre) / len(words)
    shares = [(h.get("paper_id"), share(h)) for h in hits if isinstance(h, dict)]
    return {"ratio": round(len(missing) / len(words), 2), "missing": missing,
            "best_hit": round(max((s for _, s in shares), default=0.0), 2),      # most topic words inside one hit
            "papers_half": len({p for p, s in shares if s >= 0.5})}              # papers with a hit holding half of them
