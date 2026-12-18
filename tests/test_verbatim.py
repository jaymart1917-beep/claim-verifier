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
