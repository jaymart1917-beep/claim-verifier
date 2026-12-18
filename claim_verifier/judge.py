"""Step 6: ask the LLM whether the source passages support the claim.

The LLM only chooses between SUPPORTED, PARTIAL, UNSUPPORTED and
CONTRADICTED. FABRICATED and UNVERIFIABLE are decided by code beforehand.
Every verdict that leans on the source must come with a quote that is found
verbatim in the source text; otherwise the judge gets one retry, then the
verdict is downgraded to UNVERIFIABLE.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .evidence import figures, tokenize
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

The input has two parts. WHAT THE REPORT SAYS gives the atomic claim and the report's original sentence it came from: judge what the report actually said, so if the atomic claim dropped a hedge or qualifier that is in the sentence, judge the sentence's meaning, and only the part attributed to this source's citation id. "The cited work" in a claim means this source. WHAT THE SOURCE SAYS gives numbered passages from the cited source.

"quote": copy, character for character, the sentence or sentences from the SOURCE passages that best support or refute the claim (at least 4 words). Never quote the report's claim or sentence. Never paraphrase, never combine words from different places, never fix typos. Use "" only for UNSUPPORTED.
"reason": one or two plain sentences explaining the verdict, naming any number or scope difference."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": LLM_VERDICTS},
        "reason": {"type": "string"},
        "quote": {"type": "string"},
    },
    "required": ["verdict", "reason", "quote"],
}


CONFIRM_SYSTEM = """You check one narrow question about a claim and a quote from its cited source.
same_subject: is the quote about the SAME specific quantity, measurement or finding the claim is about? Being on the same general topic is not enough.
conflicts: does the quote state a value or finding that is incompatible with the claim?
Answer from the two texts only."""

CONFIRM_SCHEMA = {
    "type": "object",
    "properties": {
        "same_subject": {"type": "boolean"},
        "conflicts": {"type": "boolean"},
        "why": {"type": "string"},
    },
    "required": ["same_subject", "conflicts", "why"],
}


def number_conflict(claim_text: str, quote: str, min_overlap: float = 0.5) -> bool:
    """Deterministic check for the commonest contradiction: same statement,
    different figure ('20x deeper' vs '8x deeper'). True when the quote shares
    most of the claim's words and each side has a figure the other lacks."""
    claim_figs, quote_figs = figures(claim_text), figures(quote)
    if not (claim_figs - quote_figs and quote_figs - claim_figs):
        return False
    words = {t for t in tokenize(claim_text) if not t[0].isdigit()}
    if not words:
        return False
    quote_words = set(tokenize(quote))
    return len(words & quote_words) / len(words) >= min_overlap


def confirm_contradiction(llm, claim_text: str, quote: str) -> tuple[bool, str]:
    """Second, narrower look at a CONTRADICTED verdict: small models often say
    'contradicted' when the source is merely silent on the claim."""
    data = llm.chat_json(CONFIRM_SYSTEM, f"Claim: {claim_text}\nQuote from the source: {quote}\n"
                         "Return JSON: {\"same_subject\": ..., \"conflicts\": ..., \"why\": ...}",
                         CONFIRM_SCHEMA, name="confirm", max_tokens=300)
    return bool(data.get("same_subject")) and bool(data.get("conflicts")), str(data.get("why", "")).strip()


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
            "Return JSON: {\"verdict\": ..., \"reason\": ..., \"quote\": ...}")


def judge(llm, claim: Claim, key: str, source: Source, text_kind: str, passages: list[Passage],
          source_text: str) -> Judgment:
    """LLM verdict with the verbatim-quote check enforced (one retry)."""
    if not passages:
        return Judgment(Verdict.UNVERIFIABLE, "No passages could be extracted from the source text.")
    user = build_prompt(claim, key, source, text_kind, passages)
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
    if verdict == Verdict.CONTRADICTED and number_conflict(claim.text, quote):
        flags.append("contradiction confirmed: figures differ for the same statement")
    elif verdict == Verdict.CONTRADICTED:
        confirmed, why = confirm_contradiction(llm, claim.text, quote)
        if not confirmed:
            verdict, quote = Verdict.UNSUPPORTED, ""
            reason = f"The source does not address this claim; the passage first cited is about something else. {why}".strip()
            flags.append("contradiction not confirmed: downgraded to UNSUPPORTED")
    if text_kind == "abstract_only":
        if verdict == Verdict.UNSUPPORTED:
            # Silence in an abstract is not evidence the paper doesn't say it.
            return Judgment(Verdict.UNVERIFIABLE, f"Only the abstract was available and it does not address "
                            f"the claim. {reason}".strip(), "", flags + ["abstract only"])
        flags.append("abstract only")
    return Judgment(verdict, reason, quote, flags)
