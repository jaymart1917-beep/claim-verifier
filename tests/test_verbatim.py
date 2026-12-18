"""Basic checks for the quote matcher (extended with the judge in step 7)."""
from claim_verifier.verbatim import canonical, contains

PDF_TEXT = ("On the ImageNet dataset we evaluate residual nets with a depth of up to 152 layers\u20148\u00d7\n"
            "deeper than VGG nets. A research \ufb01nding is less likely to be true when the studies conducted "
            "in a fi eld are smaller. Our model achieves 28.4 BLEU on the WMT 2014 English-\nto-German task.")


def test_formatting_differences_still_match():
    assert contains(PDF_TEXT, "a depth of up to 152 layers---8x deeper than VGG nets")
    assert contains(PDF_TEXT, "A research finding is less likely to be true")
    assert contains(PDF_TEXT, "in a field are smaller")
    assert contains(PDF_TEXT, "achieves 28.4 BLEU on the WMT 2014 English-to-German task")


def test_paraphrase_or_changed_number_does_not_match():
    assert not contains(PDF_TEXT, "achieves 28.5 BLEU on the WMT 2014 English-to-German task")
    assert not contains(PDF_TEXT, "residual networks with up to 152 layers")
    assert not contains(PDF_TEXT, "")


def test_canonical_keeps_decimals_and_percent():
    assert canonical("3.57% error") == "3.57%error"


# --- check_quote --------------------------------------------------------------------------
from claim_verifier.verbatim import check_quote, snap_quote  # noqa: E402

SRC = ("The method is straightforward to implement, is computationally efficient, has little memory "
       "requirements, and is well suited for problems that are large in terms of data and/or parameters.")


def test_check_quote_accepts_exact_and_elided_quotes():
    assert check_quote(SRC, "has little memory requirements")[0]
    assert check_quote(SRC, "is straightforward to implement ... is well suited for problems")[0]
    assert check_quote(SRC, "is straightforward to implement \u2026 has little memory requirements")[0]


def test_check_quote_rejects_bad_quotes():
    assert check_quote(SRC, "")[1] == "no quote given"
    assert "shorter than" in check_quote(SRC, "memory requirements")[1]
    assert "anywhere" in check_quote(SRC, "has almost no memory requirements")[1]
    # elided pieces must appear in order
    assert "in order" in check_quote(SRC, "is well suited for problems ... is straightforward to implement")[1]
    # every elided piece must be substantial
    assert "shorter than 3 words" in check_quote(SRC, "The method ... is well suited for problems")[1]


# --- snap_quote -----------------------------------------------------------------------------
PASSAGE = ["Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, "
           "improving over the existing best results. The method is straightforward to implement."]


def test_snap_quote_fixes_a_swapped_word():
    snapped = snap_quote(PASSAGE, "The Transformer achieves 28.4 BLEU on the WMT 2014 English-to-German translation task")
    assert snapped and snapped in PASSAGE[0]             # always real source text
    assert "achieves 28.4 BLEU on the WMT 2014 English-to-German translation task" in snapped


def test_snap_quote_never_fixes_a_changed_number_or_a_paraphrase():
    assert snap_quote(PASSAGE, "Our model achieves 35.4 BLEU on the WMT 2014 English-to-German translation task") is None
    assert snap_quote(PASSAGE, "The Transformer gets a BLEU of 28.4 for English to German on WMT 2014") is None
    assert snap_quote(PASSAGE, "too short") is None
