"""Step 6: ask the LLM whether the source passages support the claim.

The LLM only chooses between SUPPORTED, PARTIAL, UNSUPPORTED and
CONTRADICTED. FABRICATED and UNVERIFIABLE are decided by code beforehand.
Every verdict that leans on the source must come with a quote that is found
verbatim in the source text; otherwise the judge gets one retry, then the
verdict is downgraded to UNVERIFIABLE.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .evidence import figures, quantities, tokenize
from .models import Claim, Passage, ResolveStatus, Source, Verdict
from .verbatim import check_quote, snap_quote

LLM_VERDICTS = ["SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED"]
NEEDS_QUOTE = {"SUPPORTED", "PARTIAL", "CONTRADICTED"}

JUDGE_SYSTEM = """You are a meticulous fact-checker. You decide whether passages from a cited source support a claim made in a research report.

Use ONLY the passages. Ignore anything you know about the topic from elsewhere: if the passages do not say it, it is not supported, even if it is true.

Verdicts:
- SUPPORTED: the passages state the claim, including its numbers, scope and qualifiers.
- CONTRADICTED: the passages give a DIFFERENT value for the same quantity the claim gives a number for (e.g. claim says 20x, source says 8x; claim says 90.5%, source says 80.5%), or state the opposite finding about the same thing. A wrong number is always CONTRADICTED, never PARTIAL, even if the rest of the claim is right.
- PARTIAL: every number in the claim matches, but the claim is broader, stronger or more certain than the source (e.g. "every task" where the source says "eleven tasks"), or adds a part the passages don't cover.
- UNSUPPORTED: the passages do not address the claim. If the source is about a related topic but never states the claimed fact or number, that is UNSUPPORTED, not CONTRADICTED: silence is not contradiction.

Judge meaning, not wording: a faithful paraphrase of the source is SUPPORTED. Compare every number in the claim digit by digit with the source.

The input has two parts. WHAT THE REPORT SAYS gives the atomic claim and the report's original sentence it came from: judge what the report actually said, so if the atomic claim dropped a hedge or qualifier that is in the sentence, judge the sentence's meaning, and only the part attributed to this source's citation id. "The cited work" in a claim means this source. WHAT THE SOURCE SAYS gives numbered passages from the cited source.

Fill the fields in order: first the quote, then the reason, then the verdict that follows from them.
"quote": copy, character for character, the sentence or sentences from the SOURCE passages that best support or refute the claim (at least 4 words). Never quote the report's claim or sentence. Never paraphrase, never combine words from different places, never fix typos. Use "" only for UNSUPPORTED.
"reason": one or two plain sentences explaining the verdict, naming any number or scope difference."""

# Field order matters: constrained decoding generates properties in order, so
# evidence and reasoning come BEFORE the verdict they should determine.
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "quote": {"type": "string"},
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": LLM_VERDICTS},
    },
    "required": ["quote", "reason", "verdict"],
}


def number_conflict(claim_text: str, quote: str, min_overlap: float = 0.5) -> bool:
    """Deterministic check for the commonest contradiction: same statement,
    different figure ('20x deeper' vs '8x deeper'). True when the quote shares
    most of the claim's words and each side has a figure the other lacks."""
    claim_figs, quote_figs = figures(claim_text), figures(quote)
    # The quote must give a figure the claim doesn't. (The claim's own figure may
    # still appear in the quote, attached to something else: "110M" for BERT-Base.)
    if not (claim_figs and quote_figs - claim_figs):
        return False
    if quantities(claim_text) & quantities(quote):
        return True        # a different number for the same counted thing ("billion tokens")
    words = {t for t in tokenize(claim_text) if not t[0].isdigit()}
    if not words:
        return False
    quote_words = set(tokenize(quote))
    return len(words & quote_words) / len(words) >= min_overlap


def _one_edit(a: str, b: str) -> bool:
    """True when b is a with one character inserted, deleted or changed."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def _rounds_to(precise: str, rounded: str) -> bool:
    """'3.57' rounds to '3.6', '28.41' to '28.4': a less precise figure, not a different one."""
    try:
        places = len(rounded.split(".")[1]) if "." in rounded else 0
        return len(precise) > len(rounded) and round(float(precise), places) == float(rounded)
    except ValueError:
        return False


def near_miss(claim_text: str, quote: str) -> str | None:
    """A claim figure missing from the quote while the quote has one a single digit away
    ('0.99' vs '0.999'). That is the same figure misstated, even when the quote names the
    thing differently ('beta2' for 'decay rate of the second-moment estimate') and shares
    too few words for number_conflict(). Returns 'claim vs quote', or None.

    Skipped: figures with fewer than two digits (any two single digits are one edit
    apart), years (a nearby year is usually another event), and roundings ('3.57' -> '3.6')."""
    claim_figs, quote_figs = figures(claim_text), figures(quote)
    def eligible(f: str) -> bool:
        digits = f.replace(".", "")
        is_year = f.isdigit() and len(f) == 4 and 1900 <= int(f) <= 2099
        return len(digits) >= 2 and not is_year
    pairs = [(c, q) for c in sorted(claim_figs - quote_figs) if eligible(c)
             for q in sorted(quote_figs - claim_figs)
             if eligible(q) and _one_edit(c, q) and not _rounds_to(q, c) and not _rounds_to(c, q)]
    if not pairs:
        return None
    # The closest value: for '0.99' that is beta2's '0.999', not beta1's '0.9'.
    c, q = min(pairs, key=lambda cq: abs(float(cq[0]) - float(cq[1])) / max(float(cq[0]), 1e-9))
    return f"{c} vs {q}"


@dataclass
class Judgment:
    verdict: Verdict
    reason: str = ""
    quote: str = ""
    flags: list[str] = field(default_factory=list)


def precheck(source: Source | None, text_kind: str) -> Judgment | None:
    """Verdicts that need no LLM: missing sources and missing text."""
    if source is None or source.status == ResolveStatus.NOT_FOUND:
        notes = "; ".join(source.notes) if source and source.notes else "no matching record"
        return Judgment(Verdict.FABRICATED, f"The cited source could not be found ({notes}).")
    if source.status == ResolveStatus.LOOKUP_FAILED:
        return Judgment(Verdict.UNVERIFIABLE, "Source lookup failed because the APIs returned errors.",
                        flags=["lookup failed: rerun later"])
    if source.status == ResolveStatus.AMBIGUOUS:
        return Judgment(Verdict.UNVERIFIABLE,
                        f"Only a near match was found: \"{source.title}\" ({source.year}).",
                        flags=["ambiguous source match"])
    if text_kind == "none":
        return Judgment(Verdict.UNVERIFIABLE, "The source exists but no text (not even an abstract) is accessible.")
    return None


def build_prompt(claim: Claim, key: str, source: Source, text_kind: str, passages: list[Passage]) -> str:
    authors = ", ".join(source.authors[:3]) + (" et al." if len(source.authors) > 3 else "")
    kind = "full text" if text_kind == "full_text" else "ABSTRACT ONLY (the full text was not accessible)"
    blocks = "\n\n".join(f"[P{i}] {p.text}" for i, p in enumerate(passages, 1))
    return ("=== WHAT THE REPORT SAYS (check this; never quote it) ===\n"
            f"Citation id: [{key}]\n"
            f"Atomic claim: {claim.text}\n"
            f"Original sentence in the report: {claim.sentence or claim.text}\n\n"
            "=== WHAT THE SOURCE SAYS (quote only from these passages) ===\n"
            f"Source: \"{source.title}\" ({authors}, {source.year}). Passages are from the {kind}.\n\n"
            f"{blocks}\n\n"
            "Return JSON: {\"quote\": ..., \"reason\": ..., \"verdict\": ...}")


def judge(llm, claim: Claim, key: str, source: Source, text_kind: str, passages: list[Passage],
          source_text: str, review: int = 1) -> Judgment:
    """LLM verdict with the verbatim-quote check enforced (one retry).

    review 2 and 3 are independent re-judgments for second_opinion(): the same claim and
    passages in another order, so the model reads them afresh (and the cache keeps each).
    """
    if not passages:
        return Judgment(Verdict.UNVERIFIABLE, "No passages could be extracted from the source text.")
    if review == 2:
        passages = passages[::-1]
    elif review == 3:
        passages = passages[1:] + passages[:1]
    user = build_prompt(claim, key, source, text_kind, passages)
    if review > 1:
        user += f"\n\n(Independent review {review}: read every passage before deciding.)"
    flags: list[str] = []
    data: dict = {}
    for attempt in range(2):
        data = llm.chat_json(JUDGE_SYSTEM, user, JUDGE_SCHEMA, name="verdict", max_tokens=700)
        verdict = str(data.get("verdict", "")).upper()
        if verdict not in LLM_VERDICTS:
            verdict = "UNSUPPORTED"
            flags.append("judge returned an invalid verdict")
        data["verdict"] = verdict
        if verdict not in NEEDS_QUOTE:
            break
        ok, problem = check_quote(source_text, data.get("quote", ""))
        if ok:
            break
        snapped = snap_quote([p.text for p in passages], data.get("quote", ""))
        if snapped and check_quote(source_text, snapped)[0]:
            flags.append("quote corrected to the exact source text")
            data["quote"] = snapped
            break
        if attempt == 0:
            flags.append(f"quote rejected, retried ({problem})")
            from .verbatim import contains
            if contains(f"{claim.text} {claim.sentence}", data.get("quote", "")):
                problem = "you quoted the REPORT's claim or sentence, not the source"
            user += (f"\n\nYour previous answer's quote failed the check: {problem}. "
                     "Copy the quote exactly from one passage, character for character, or answer "
                     "UNSUPPORTED with an empty quote if no passage addresses the claim.")
        else:
            return Judgment(Verdict.UNVERIFIABLE,
                            f"The judge said {verdict} but could not quote the source verbatim.",
                            data.get("quote", ""), flags + [f"quote not found verbatim ({problem})"])

    verdict = Verdict(data["verdict"])
    reason = str(data.get("reason", "")).strip()
    quote = str(data.get("quote", "")).strip() if verdict.value in NEEDS_QUOTE else ""
    missing = figures(claim.text) - figures(quote)
    if verdict == Verdict.SUPPORTED and missing:
        # Support must cover the claim's numbers; a quote without them can't.
        shown = ", ".join(sorted(missing))
        miss = near_miss(claim.text, quote)
        if number_conflict(claim.text, quote):
            verdict = Verdict.CONTRADICTED
            flags.append(f"SUPPORTED overruled: the quote gives a different figure than the claim's {shown}")
        elif miss:
            verdict = Verdict.CONTRADICTED
            flags.append(f"SUPPORTED overruled: the quote gives a figure one digit away from the claim's ({miss})")
        else:
            verdict = Verdict.PARTIAL
            flags.append(f"SUPPORTED downgraded: the claim's figure {shown} is not in the quoted evidence")
    elif verdict == Verdict.CONTRADICTED:
        # A figure mismatch is checked in code. Anything else rests on the model
        # alone, so say so. (A second LLM "confirm" call was tried and removed:
        # the 8B model's answers contradicted its own explanations.)
        flags.append("contradiction confirmed: figures differ for the same statement"
                     if number_conflict(claim.text, quote) or near_miss(claim.text, quote) else
                     "contradiction rests on the judge's reading alone: check by hand")
    if text_kind == "abstract_only":
        if verdict == Verdict.UNSUPPORTED:
            # Silence in an abstract is not evidence the paper doesn't say it.
            return Judgment(Verdict.UNVERIFIABLE, f"Only the abstract was available and it does not address "
                            f"the claim. {reason}".strip(), "", flags + ["abstract only"])
        flags.append("abstract only")
    return Judgment(verdict, reason, quote, flags)


# --- second opinion -------------------------------------------------------------------------
# Loosely worded claims sit near the line between two verdicts, and the 8B judge can tip
# either way (the same claim flipped between CPU and GPU runs at temperature 0). Those get
# an independent second look; a disagreement gets a third, and the middle verdict wins.
BORDERLINE = {Verdict.PARTIAL, Verdict.UNSUPPORTED}
SCALE = [Verdict.SUPPORTED, Verdict.PARTIAL, Verdict.UNSUPPORTED, Verdict.CONTRADICTED]


UNCONFIRMED = "contradiction rests on the judge's reading alone"


def _rank(j: Judgment) -> int | None:
    """Position on the support scale, or None for a judgment that can't vote.

    Re-reviews lean towards CONTRADICTED (in the eval and the sample report most of their
    CONTRADICTED votes were wrong), so one without differing figures votes as UNSUPPORTED.
    """
    if j.verdict == Verdict.CONTRADICTED and any(f.startswith(UNCONFIRMED) for f in j.flags):
        return SCALE.index(Verdict.UNSUPPORTED)
    if j.verdict in SCALE:
        return SCALE.index(j.verdict)
    if j.verdict == Verdict.UNVERIFIABLE and "abstract only" in j.flags:
        return SCALE.index(Verdict.UNSUPPORTED)     # judge() renames UNSUPPORTED on abstracts
    return None                                     # the quote check failed: no usable verdict


def second_opinion(llm, claim: Claim, key: str, source: Source, text_kind: str,
                   passages: list[Passage], source_text: str) -> Judgment:
    """judge(), plus independent re-judgments when the first verdict is borderline."""
    first = judge(llm, claim, key, source, text_kind, passages, source_text)
    if first.verdict not in BORDERLINE or len(passages) < 2:
        return first
    second = judge(llm, claim, key, source, text_kind, passages, source_text, review=2)
    if _rank(second) is None:
        first.flags.append("second opinion could not quote the source: first verdict kept")
        return first
    if _rank(second) == _rank(first):
        first.flags.append(f"second opinion agreed: {first.verdict.value}")
        return first
    third = judge(llm, claim, key, source, text_kind, passages, source_text, review=3)
    opinions = [o for o in (first, second, third) if _rank(o) is not None]
    names = ", ".join(o.verdict.value for o in (first, second, third))
    if len(opinions) < 3:
        first.flags.append(f"opinions differed ({names}) and one could not quote the source: "
                           "first verdict kept, check by hand")
        return first
    middle = sorted(opinions, key=_rank)[1]
    chosen = next(o for o in opinions if _rank(o) == _rank(middle))     # first opinion if it matches
    agree = sum(_rank(o) == _rank(chosen) for o in opinions)
    if chosen.verdict == Verdict.CONTRADICTED and _rank(chosen) != SCALE.index(Verdict.CONTRADICTED):
        chosen = Judgment(Verdict.UNSUPPORTED, chosen.reason, "",
                          [f for f in chosen.flags if not f.startswith(UNCONFIRMED)] +
                          ["CONTRADICTED by the reviews without differing figures: counted as UNSUPPORTED"])
        names += " (contradictions without differing figures count as UNSUPPORTED)"
    chosen.flags.append(f"opinions differed ({names}): {chosen.verdict.value} by 2 of 3" if agree >= 2 else
                        f"opinions differed ({names}): all three differ, kept the middle one, "
                        f"{chosen.verdict.value}; check by hand")
    return chosen
