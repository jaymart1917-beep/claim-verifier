"""Step 5: find the passages of a source most likely to support or refute a claim.

The source text is flattened to single spaces (the same form the verbatim
quote check uses), split into sentences, grouped into overlapping windows of
a few sentences, and ranked against the claim with BM25, plus boosts for
numbers of the same quantity as the claim's. Each chosen passage is shown with
two more sentences after it.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from .extract import SENT_SPLIT_RE, _protect
from .models import Passage

WINDOW = 4            # sentences per passage
STRIDE = 2            # step between windows, so passages overlap by one sentence
MAX_SENTENCE = 600    # chars; longer "sentences" (tables, equations) are cut up
TOP_K = 3
QUANTITY_BONUS = 0.4  # x best BM25 score, per claim quantity (unit) a passage gives a number for
CLOSE_BONUS = 0.4     # x best BM25 score, per claim quantity a passage gives a SIMILAR number for
CLOSE_RATIO = 1.5     # "similar": within this factor ('1202-layer' for a claim of '1000 layers')
EXTEND = 2            # sentences added after each chosen passage: results often follow the setup

_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
          "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUM_WORD_RE = re.compile(
    rf"\b(?:({'|'.join(_TENS)})(?:[- ]({'|'.join(_UNITS[1:10])}))?|({'|'.join(_UNITS)}))\b", re.IGNORECASE)


def words_to_digits(text: str) -> str:
    """'Thirty-six percent' -> '36 percent', so it matches '36%'."""
    def sub(m: re.Match) -> str:
        if m.group(3):
            return str(_UNITS.index(m.group(3).lower()))
        value = 10 * (_TENS.index(m.group(1).lower()) + 2)
        return str(value + (_UNITS.index(m.group(2).lower()) if m.group(2) else 0))
    return _NUM_WORD_RE.sub(sub, text)

STOPWORDS = set("""
a an and are as at be been being by can could did do does for from had has have he her his i if in into is
it its itself may might more most much must no not of on or our over shall she should so such than that the
their them then there these they this those through to too under up us was we were what when where which while
who whom why will with would you your also however thus therefore cited work paper study report authors author
""".split())

TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*%?|[a-z][a-z0-9\-]*", re.IGNORECASE)


def flatten(text: str) -> str:
    """Collapse every run of whitespace (including PDF line breaks) to one space."""
    return " ".join(text.split())


def _stem(word: str) -> str:
    """Tiny suffix stripper: enough to match 'layers'/'layer', 'trained'/'training'."""
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + repl
    return word


def tokenize(text: str) -> list[str]:
    """Lowercased content words, lightly stemmed; numbers kept whole ('28.4', '80.5')."""
    out = []
    for tok in TOKEN_RE.findall(words_to_digits(text).lower()):
        if tok[0].isdigit():
            out.append(tok.rstrip("%").replace(",", ""))
            continue
        for part in tok.split("-"):          # 'english-to-german' -> english, german
            if part and part not in STOPWORDS and len(part) > 1:
                out.append(_stem(part))
    return out


def figures(text: str) -> set[str]:
    """Standalone numbers ('28.4', '36%', 'thirty-six'), not parts of names
    like 'CIFAR-10' or 'GPT-3'."""
    return {t.rstrip("%").replace(",", "") for t in TOKEN_RE.findall(words_to_digits(text)) if t[0].isdigit()}


_UNIT_ALIASES = {"m": "million", "b": "billion", "bn": "billion", "k": "thousand", "%": "percent"}
_NUM_UNIT_RE = re.compile(r"(\d+(?:[.,]\d+)*)\s*(%|[A-Za-z]+)?(?:[\s-]+([A-Za-z]+))?(?:[\s-]+([A-Za-z]+))?")


def quantities(text: str) -> set[str]:
    """Words that directly follow a number, i.e. what is being counted:
    '50 billion training tokens' -> {billion, train, token}; '110M parameters'
    -> {million, parameter}. Stops at the first stopword."""
    out: set[str] = set()
    for m in _NUM_UNIT_RE.finditer(words_to_digits(text)):
        for word in m.groups()[1:]:
            if not word:
                continue
            word = _UNIT_ALIASES.get(word.lower(), word.lower())
            if word in STOPWORDS or len(word) < 2:
                break
            out.add(_stem(word))
    return out


def numbered(text: str) -> set[tuple[float, str]]:
    """(value, unit) for each number and the words that follow it, as in quantities():
    '1000 layers' -> {(1000.0, 'layer')}, 'a 1202-layer network' -> {(1202.0, 'layer')}."""
    out: set[tuple[float, str]] = set()
    for m in _NUM_UNIT_RE.finditer(words_to_digits(text)):
        try:
            value = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        for word in m.groups()[1:]:
            if not word:
                continue
            word = _UNIT_ALIASES.get(word.lower(), word.lower())
            if word in STOPWORDS or len(word) < 2:
                break
            out.add((value, _stem(word)))
    return out


def _close(a: float, b: float) -> bool:
    return a > 0 and b > 0 and max(a, b) / min(a, b) <= CLOSE_RATIO


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence in `text` (already flattened)."""
    protected = _protect(text)           # same length: abbreviation dots are masked
    spans, start = [], 0
    for m in SENT_SPLIT_RE.finditer(protected):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    out = []
    for s, e in spans:
        while e - s > MAX_SENTENCE:          # cut very long runs at a space
            cut = text.rfind(" ", s, s + MAX_SENTENCE)
            cut = cut if cut > s else s + MAX_SENTENCE
            out.append((s, cut))
            s = cut + 1
        if text[s:e].strip():
            out.append((s, e))
    return out


def chunk(text: str, window: int = WINDOW, stride: int = STRIDE) -> list[Passage]:
    """Overlapping windows of sentences. Offsets index into flatten(text)."""
    flat = flatten(text)
    spans = sentence_spans(flat)
    if not spans:
        return []
    passages = []
    for i in range(0, max(1, len(spans) - window + stride), stride):
        group = spans[i:i + window]
        if not group:
            break
        s, e = group[0][0], group[-1][1]
        passages.append(Passage(text=flat[s:e].strip(), score=0.0, start=s))
        if i + window >= len(spans):
            break
    return passages


def rank(claim: str, text: str, k: int = TOP_K) -> list[Passage]:
    """Top-k passages for `claim`, best first.

    Each chosen passage runs EXTEND sentences past its window, since the sentence that
    settles a claim often follows the ones that match its words ("We explore ... over
    1000 layers ..." then "The testing result of this 1202-layer network is worse ...").
    A passage is skipped if it overlaps a chosen one, or if most of its sentences are
    already shown: abstracts often appear twice in a paper's text.
    """
    passages = chunk(text)
    if not passages:
        return []
    query = tokenize(claim)
    corpus = [tokenize(p.text) for p in passages]
    if not query or not any(corpus):
        return passages[:k]
    scores = list(BM25Okapi(corpus).get_scores(query))
    best = max(max(scores), 1e-9)
    # Boost passages that give a number for the same quantity as the claim,
    # whatever the value: "300 billion tokens" for a claim of "50 billion tokens".
    # (Boosting the claim's exact figures was measured to hurt: it pulls in
    # unrelated passages that happen to repeat the number.)
    units = quantities(claim)
    if units:
        for i, p in enumerate(passages):
            scores[i] += QUANTITY_BONUS * best * min(2, len(units & quantities(p.text)))
    # And a further boost for a similar number of the same thing: in a paper where most
    # passages mention some layer count, '1202-layer' is what a '1000 layers' claim is about.
    claim_numbers = numbered(claim)
    if claim_numbers:
        for i, p in enumerate(passages):
            found = numbered(p.text)
            hits = sum(any(u == fu and _close(v, fv) for fv, fu in found) for v, u in claim_numbers)
            scores[i] += CLOSE_BONUS * best * min(2, hits)

    flat = flatten(text)
    spans = sentence_spans(flat)
    order = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)
    chosen: list[Passage] = []
    shown: set[str] = set()
    for i in order:
        p = passages[i]
        end = p.start + len(p.text)
        after = [e for s0, e in spans if s0 >= end][:EXTEND]
        end = after[-1] if after else end
        if any(min(end, c.start + len(c.text)) - max(p.start, c.start) > 0.5 * (end - p.start) for c in chosen):
            continue
        sentences = [flat[s0:e].strip() for s0, e in spans if s0 >= p.start and e <= end]
        if sentences and sum(x not in shown for x in sentences) / len(sentences) < 0.5:
            continue
        chosen.append(Passage(text=flat[p.start:end].strip(), score=round(float(scores[i]), 3), start=p.start))
        shown.update(sentences)
        if len(chosen) == k:
            break
    return chosen
