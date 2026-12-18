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
