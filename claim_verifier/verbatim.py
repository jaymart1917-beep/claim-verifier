"""Anti-hallucination check: is a quoted passage really in the source text?

Both sides are reduced to a canonical form that ignores what PDF extraction
and typography change (whitespace, line-break hyphens, dash and quote styles,
ligatures, '×' vs 'x', mojibake), but keeps every letter and digit in order.
A paraphrase therefore never matches; a faithful copy always does.
"""

from __future__ import annotations

import re
import unicodedata

_MAP = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
    "\u00d7": "x", "\u2212": "-", "\u00b7": ".", "\u2009": " ", "\u00a0": " ",
}
_DROP_RE = re.compile(r"[^a-z0-9.%]+")    # keep letters, digits, decimal points, percent


def canonical(text: str) -> str:
    """Lowercase alphanumeric skeleton of `text` (plus '.' and '%')."""
    text = unicodedata.normalize("NFKC", text or "")
    for src, dst in _MAP.items():
        text = text.replace(src, dst)
    text = text.replace("\ufffd", "")          # mojibake placeholder: drop it
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = _DROP_RE.sub("", text)
    return re.sub(r"\.{2,}", ".", text)


def contains(source: str, quote: str) -> bool:
    """True if `quote` appears in `source` up to formatting differences."""
    q = canonical(quote).strip(".")
    return bool(q) and q in canonical(source)


SNAP_THRESHOLD = 90       # rapidfuzz ratio for accepting a near-copy as the real span

MIN_QUOTE_WORDS = 4
_ELLIPSIS_RE = re.compile(r"\s*(?:\.\s?\.\s?\.|\u2026|\[\s*\.\.\.\s*\])\s*")


def check_quote(source: str, quote: str) -> tuple[bool, str]:
    """Validate a judge's quote against the source. Returns (ok, problem).

    Quotes may elide text with '...'; each piece must then appear in the
    source, in order. Every piece must be long enough to mean something:
    a bare '28.4' would match almost any results table.
    """
    quote = (quote or "").strip().strip("\"“”'")
    if not quote:
        return False, "no quote given"
    pieces = [p for p in _ELLIPSIS_RE.split(quote) if p.strip()]
    if sum(len(p.split()) for p in pieces) < MIN_QUOTE_WORDS:
        return False, f"quote is shorter than {MIN_QUOTE_WORDS} words"
    if len(pieces) > 1 and any(len(p.split()) < 3 for p in pieces):
        return False, "a piece between '...' is shorter than 3 words"
    src = canonical(source)
    pos = 0
    for piece in pieces:
        c = canonical(piece).strip(".")
        if not c:
            continue
        found = src.find(c, pos)
        if found == -1:
            where = "anywhere in" if src.find(c) == -1 else "in order in"
            return False, f"quote not found {where} the source: \"{piece[:80]}\""
        pos = found + len(c)
    return True, ""


def snap_quote(passages: list[str], quote: str) -> str | None:
    """If `quote` is a near-copy of a real span in the passages (a word swapped,
    e.g. 'Adam' for 'The method'), return the real span; else None.

    Strict on purpose: the span must be >= SNAP_THRESHOLD similar AND contain
    exactly the same figures, so a changed number or a paraphrase never snaps.
    """
    from rapidfuzz import fuzz

    from .evidence import figures

    q = " ".join((quote or "").split())
    if len(q.split()) < MIN_QUOTE_WORDS:
        return None
    best, best_score = None, 0.0
    for passage in passages:
        flat = " ".join(passage.split())
        if len(flat) < len(q):
            score, cand = fuzz.ratio(q.lower(), flat.lower()), flat
        else:
            al = fuzz.partial_ratio_alignment(q.lower(), flat.lower())
            a, b = al.dest_start, al.dest_end
            while a < b and flat[a].isspace():                # trim edge spaces first,
                a += 1
            while b > a and flat[b - 1].isspace():
                b -= 1
            while a > 0 and not flat[a - 1].isspace():        # then extend to whole words
                a -= 1
            while b < len(flat) and not flat[b].isspace():
                b += 1
            score, cand = al.score, flat[a:b]
        if score > best_score:
            best, best_score = cand.strip(), score
    if best is None or best_score < SNAP_THRESHOLD or figures(best) != figures(q):
        return None
    # Trim edge words the alignment dragged in: "efficient, has ..." / "... parameters. The"
    first_q = q.split()[0].lower().strip(",.;:")
    if best.split()[0].lower().strip(",.;:") != first_q:
        best = re.sub(r"^\S+[,;:]\s+", "", best)
    best = re.sub(r"(?<=[.!?])\s+\S+$", "", best)
    return best
