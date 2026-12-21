"""Judge tests with a scripted LLM (no server needed)."""

from pathlib import Path

import pytest

from claim_verifier.extract import Extraction
from claim_verifier.judge import judge, number_conflict, precheck
from claim_verifier.models import Claim, ClaimResult, Passage, ResolveStatus, Source, Verdict
from claim_verifier.pipeline import VerificationResult

SOURCE_TEXT = ("Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, "
               "improving over the existing best results by over 2 BLEU. The method is straightforward "
               "to implement and has little memory requirements.")
PASSAGES = [Passage(text=SOURCE_TEXT, score=10.0)]
SRC = Source(citation_key="1", status=ResolveStatus.FOUND, title="Attention Is All You Need",
             authors=["Ashish Vaswani"], year=2017)


class ScriptedLLM:
    """Returns the queued replies in order and records every prompt."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def chat_json(self, system, user, schema, name="", max_tokens=0):
        self.prompts.append((name, user))
        return self.replies.pop(0)


def claim(text="The Transformer reached 28.4 BLEU on WMT 2014 English-to-German.", sentence=None):
    return Claim(id=1, text=text, sentence=sentence or f"{text} [1]", citation_keys=["1"])


def run(llm, c=None, kind="full_text", passages=PASSAGES):
    return judge(llm, c or claim(), "1", SRC, kind, passages, SOURCE_TEXT)


GOOD_QUOTE = "Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task"


# --- verdicts decided by code ---------------------------------------------------------
@pytest.mark.parametrize("status,kind,expected", [
    (ResolveStatus.NOT_FOUND, "none", Verdict.FABRICATED),
    (ResolveStatus.LOOKUP_FAILED, "none", Verdict.UNVERIFIABLE),
    (ResolveStatus.AMBIGUOUS, "none", Verdict.UNVERIFIABLE),
    (ResolveStatus.FOUND, "none", Verdict.UNVERIFIABLE),
])
def test_precheck_decides_without_llm(status, kind, expected):
    assert precheck(Source(citation_key="1", status=status), kind).verdict == expected


def test_precheck_passes_found_sources_with_text():
    assert precheck(SRC, "full_text") is None


# --- verbatim enforcement ----------------------------------------------------------------
def test_supported_with_verbatim_quote():
    j = run(ScriptedLLM({"verdict": "SUPPORTED", "reason": "Matches.", "quote": GOOD_QUOTE}))
    assert j.verdict == Verdict.SUPPORTED and j.quote == GOOD_QUOTE and j.flags == []


def test_hallucinated_quote_twice_becomes_unverifiable():
    fake = {"verdict": "SUPPORTED", "reason": "x", "quote": "The Transformer set a record of 28.4 BLEU points"}
    llm = ScriptedLLM(fake, fake, {"sentence": 0})      # and no sentence picked by number either
    j = run(llm)
    assert j.verdict == Verdict.UNVERIFIABLE
    assert any("quote not found verbatim" in f for f in j.flags)
    assert len(llm.prompts) == 3 and "failed the check" in llm.prompts[1][1] and llm.prompts[2][0] == "pick_sentence"


def test_retry_with_good_quote_keeps_verdict():
    llm = ScriptedLLM({"verdict": "SUPPORTED", "reason": "x", "quote": "an invented sentence that is not there"},
                      {"verdict": "SUPPORTED", "reason": "x", "quote": GOOD_QUOTE})
    j = run(llm)
    assert j.verdict == Verdict.SUPPORTED and any("retried" in f for f in j.flags)


def test_near_copy_quote_is_snapped_to_source_text():
    llm = ScriptedLLM({"verdict": "SUPPORTED", "reason": "x",
                       "quote": "Adam is straightforward to implement and has little memory requirements."})
    j = run(llm, claim("Adam has little memory requirements."))
    assert j.verdict == Verdict.SUPPORTED
    assert j.quote in SOURCE_TEXT and "has little memory requirements" in j.quote
    assert "quote corrected to the exact source text" in j.flags and len(llm.prompts) == 1


def test_quoting_the_report_gets_specific_retry_feedback():
    c = claim("Self-attention replaced recurrence.", "Self-attention replaced recurrence in sequence models [1].")
    llm = ScriptedLLM({"verdict": "SUPPORTED", "reason": "x", "quote": "Self-attention replaced recurrence in sequence models"},
                      {"verdict": "UNSUPPORTED", "reason": "Not addressed.", "quote": ""})
    run(llm, c)
    assert "quoted the REPORT" in llm.prompts[1][1]


def test_prompt_contains_claim_sentence_and_passages_in_separate_sections():
    llm = ScriptedLLM({"verdict": "UNSUPPORTED", "reason": "x", "quote": ""})
    run(llm, claim("A claim.", "The full report sentence, with a hedge [1]."))
    prompt = llm.prompts[0][1]
    assert prompt.index("WHAT THE REPORT SAYS") < prompt.index("The full report sentence") \
        < prompt.index("WHAT THE SOURCE SAYS") < prompt.index("[P1] Our model achieves")


def test_unsupported_needs_no_quote_and_drops_one():
    j = run(ScriptedLLM({"verdict": "UNSUPPORTED", "reason": "Not addressed.", "quote": "stray"}))
    assert j.verdict == Verdict.UNSUPPORTED and j.quote == ""


def test_invalid_verdict_is_treated_as_unsupported():
    j = run(ScriptedLLM({"verdict": "MAYBE", "reason": "x", "quote": ""}))
    assert j.verdict == Verdict.UNSUPPORTED and any("invalid verdict" in f for f in j.flags)


def test_no_passages_is_unverifiable_without_llm_call():
    llm = ScriptedLLM()
    assert run(llm, passages=[]).verdict == Verdict.UNVERIFIABLE and llm.prompts == []


# --- contradiction confirmation -----------------------------------------------------------
def test_number_conflict_confirms_without_extra_call():
    llm = ScriptedLLM({"verdict": "CONTRADICTED", "reason": "28.4 not 35.4", "quote": GOOD_QUOTE})
    j = run(llm, claim("Our model achieves 35.4 BLEU on the WMT 2014 English-to-German translation task."))
    assert j.verdict == Verdict.CONTRADICTED and len(llm.prompts) == 1


def test_contradiction_without_figure_mismatch_is_kept_but_flagged():
    llm = ScriptedLLM({"verdict": "CONTRADICTED", "reason": "x", "quote": GOOD_QUOTE})
    j = run(llm, claim("The model performs poorly on English-to-German translation."))
    assert j.verdict == Verdict.CONTRADICTED and len(llm.prompts) == 1
    assert any("check by hand" in f for f in j.flags)


def test_supported_without_the_claims_figure_is_downgraded():
    j = run(ScriptedLLM({"verdict": "SUPPORTED", "reason": "x",
                         "quote": "The method is straightforward to implement and has little memory requirements."}),
            claim("The method has little memory requirements and needs 4 GB of RAM."))
    assert j.verdict == Verdict.PARTIAL and any("not in the quoted evidence" in f for f in j.flags)


def test_supported_with_a_different_figure_is_overruled():
    j = run(ScriptedLLM({"verdict": "SUPPORTED", "reason": "x", "quote": GOOD_QUOTE}),
            claim("Our model achieves 31.2 BLEU on the WMT 2014 English-to-German translation task."))
    assert j.verdict == Verdict.CONTRADICTED and any("overruled" in f for f in j.flags)


@pytest.mark.parametrize("claim_text,quote,expected", [
    ("Residual nets were up to 152 layers, 20 times deeper than VGG nets.",
     "residual nets with a depth of up to 152 layers 8x deeper than VGG nets", True),
    ("Only 36% of replications were statistically significant.",
     "the poststudy probability that a research finding is true is only 4.4", False),
    ("The model reached 28.4 BLEU.", "Our model achieves 28.4 BLEU on WMT.", False),  # same figure
    # few shared words, but a different number for the same counted thing
    ("Every GPT-3 model size saw roughly 50 billion training tokens.",
     "All models were trained for a total of 300 billion tokens.", True),
    # the claim's own figure appears, attached to another model
    ("BERT-Large has about 110 million parameters.",
     "BERTBASE contains 110M parameters and BERTLARGE contains 340M parameters", True),
])
def test_number_conflict(claim_text, quote, expected):
    assert number_conflict(claim_text, quote) is expected


# --- abstract-only handling ------------------------------------------------------------------
def test_unsupported_from_abstract_only_is_unverifiable():
    j = run(ScriptedLLM({"verdict": "UNSUPPORTED", "reason": "Not in abstract.", "quote": ""}), kind="abstract_only")
    assert j.verdict == Verdict.UNVERIFIABLE and "abstract only" in j.flags


def test_supported_from_abstract_only_is_flagged():
    j = run(ScriptedLLM({"verdict": "SUPPORTED", "reason": "x", "quote": GOOD_QUOTE}), kind="abstract_only")
    assert j.verdict == Verdict.SUPPORTED and "abstract only" in j.flags


# --- claim-level aggregation and score ---------------------------------------------------------
def test_claim_verdict_takes_best_source_and_score_counts_claims():
    c1 = Claim(id=1, text="a", sentence="a [1, 2]", citation_keys=["1", "2"])
    c2 = Claim(id=2, text="b", sentence="b [3]", citation_keys=["3"])
    results = [ClaimResult(c1, "1", SRC, Verdict.UNSUPPORTED), ClaimResult(c1, "2", SRC, Verdict.SUPPORTED),
               ClaimResult(c2, "3", None, Verdict.FABRICATED)]
    res = VerificationResult(Path("r.md"), Extraction({}, [c1, c2]), results, {}, {})
    assert res.claim_verdict(c1) == Verdict.SUPPORTED
    assert res.claim_verdict(c2) == Verdict.FABRICATED
    assert res.score == 50.0


# --- a figure one digit away -------------------------------------------------------------
from claim_verifier.judge import near_miss  # noqa: E402

ADAM = "Good default settings for the tested machine learning problems are α = 0.001, β1 = 0.9, β2 = 0.999 and ϵ = 10−8."


def test_a_figure_one_digit_away_is_a_near_miss_even_when_the_words_differ():
    """HN3: the paper names the decay rate 'beta2', so the quote shares too few words for number_conflict()."""
    claim = "The Adam paper recommends 0.99 as the default decay rate for the second-moment estimate."
    assert not number_conflict(claim, ADAM)
    assert near_miss(claim, ADAM) == "0.99 vs 0.999"       # the closest value, not beta1's 0.9


@pytest.mark.parametrize("claim, quote", [
    ("error fell to 3.6%", "reached 3.57% error"),          # a rounding, not a different figure
    ("scored 28.4 BLEU", "achieves 28.41 BLEU"),
    ("in 2015 it won", "the 2016 results"),                 # years: a nearby one is another event
    ("trained on 8 GPUs", "beta2 = 0.999"),                 # single digits are all one edit apart
    ("340M parameters", "it has 340M parameters"),          # the claim's figure is there
    ("36% of runs", "47% of runs"),                         # more than one digit away
])
def test_no_near_miss(claim, quote):
    assert near_miss(claim, quote) is None


def test_supported_with_a_near_miss_figure_becomes_contradicted():
    c = claim("The Adam paper recommends 0.99 as the default decay rate for the second-moment estimate.")
    llm = ScriptedLLM({"verdict": "SUPPORTED", "reason": "x", "quote": ADAM})
    j = judge(llm, c, "1", SRC, "full_text", [Passage(text=ADAM, score=1.0)], ADAM)
    assert j.verdict == Verdict.CONTRADICTED and "0.99 vs 0.999" in j.flags[-1]


# --- found by the fresh test set ------------------------------------------------------------
from claim_verifier.judge import _rounds_to, missing_figures, quote_sentences, unit_conflict  # noqa: E402

LORA = ("Compared to GPT-3 175B fine-tuned with Adam, LoRA can reduce the number of trainable parameters "
        "by 10,000 times and the GPU memory requirement by 3 times. LoRA performs on-par or better.")
FANELLI = ("A pooled weighted average of 1.97% (N = 7, 95%CI: 0.86–4.45) of scientists admitted to have "
           "fabricated, falsified or modified data or results at least once.")


def _judge_on(text, claim_text, reply_quote, *more_replies):
    llm = ScriptedLLM({"verdict": "SUPPORTED", "reason": "x", "quote": reply_quote}, *more_replies)
    return judge(llm, claim(claim_text), "1", SRC, "full_text", [Passage(text=text, score=1.0)], text), llm


def test_a_rounded_figure_is_not_a_different_one():
    assert _rounds_to("1.97", "2") and _rounds_to("2.5", "3") and not _rounds_to("2.4", "3")
    assert missing_figures("roughly 2% of scientists", FANELLI) == set()
    j, _ = _judge_on(FANELLI, "Across surveys, roughly 2% of scientists admitted fabricating or falsifying data at least once.", FANELLI)
    assert j.verdict == Verdict.SUPPORTED


def test_a_figure_in_the_quoted_sentence_but_outside_the_quote_counts():
    quote = "LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times."
    assert "GPT-3 175B" in quote_sentences(LORA, quote)
    j, _ = _judge_on(LORA, "Compared with fully fine-tuning GPT-3 175B, LoRA trains 10,000 times fewer parameters.", quote)
    assert j.verdict == Verdict.SUPPORTED and "outside the quote" in j.flags[-1]


def test_a_different_number_for_the_same_thing_still_contradicts():
    text = "BERTBASE contains 110M parameters and BERTLARGE contains 340M parameters."
    assert unit_conflict("BERT-Large has about 110 million parameters.", "BERTLARGE contains 340M parameters", {"110"})
    j, _ = _judge_on(text, "BERT-Large has about 110 million parameters.", "BERTLARGE contains 340M parameters")
    assert j.verdict == Verdict.CONTRADICTED


def test_after_two_miscopied_quotes_the_judge_picks_a_sentence_by_number():
    bad = {"verdict": "SUPPORTED", "reason": "x", "quote": "LoRA cuts trainable parameters ten thousand fold."}
    j, llm = _judge_on(LORA, "LoRA performs on par with fine-tuning.", bad["quote"], bad, {"sentence": 2})
    assert j.verdict == Verdict.SUPPORTED and j.quote == "LoRA performs on-par or better."
    assert [name for name, _ in llm.prompts] == ["verdict", "verdict", "pick_sentence"]
    assert "picked the sentence by number" in " ".join(j.flags)


def test_no_sentence_picked_still_means_unverifiable():
    bad = {"verdict": "SUPPORTED", "reason": "x", "quote": "LoRA cuts trainable parameters ten thousand fold."}
    j, _ = _judge_on(LORA, "LoRA performs on par with fine-tuning.", bad["quote"], bad, {"sentence": 0})
    assert j.verdict == Verdict.UNVERIFIABLE
