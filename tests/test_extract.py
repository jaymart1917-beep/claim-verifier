from pathlib import Path

import pytest

from claim_verifier.extract import (
    _expand_numbers, extract, llm_atomize, parse_reference, parse_references, split_sentences,
)
from claim_verifier.ingest import Document, read_report

ROOT = Path(__file__).resolve().parent.parent


def doc_from(body: str, refs: str = "") -> Document:
    return Document(path=Path("x.md"), kind="md", text=body + refs, body=body, references=refs)


# --- reference parsing -----------------------------------------------------------
def test_research_agent_reference_format():
    c = parse_reference("3", "Kaiming He, Xiangyu Zhang, Shaoqing Ren et al. (2016). *Deep Residual "
                             "Learning for Image Recognition*. 2016 IEEE Conference on Computer Vision "
                             "and Pattern Recognition (CVPR). Citations: 200000. "
                             "[OpenAlex](https://doi.org/10.1109/cvpr.2016.90)")
    assert c.title == "Deep Residual Learning for Image Recognition"
    assert c.authors == ["He", "Zhang", "Ren"]
    assert c.year == 2016
    assert c.doi == "10.1109/cvpr.2016.90"
    assert c.venue.startswith("2016 IEEE Conference")


def test_apa_style_reference_with_initials_and_quotes():
    c = parse_reference("1", 'Ioannidis, J. P. A. (2005). "Why Most Published Research Findings Are '
                             'False." PLoS Medicine 2(8): e124. doi:10.1371/journal.pmed.0020124')
    assert c.authors == ["Ioannidis"]
    assert c.title == "Why Most Published Research Findings Are False"
    assert c.doi == "10.1371/journal.pmed.0020124"


def test_arxiv_ids_and_organisation_author():
    c = parse_reference("5", "Diederik P. Kingma, Jimmy Ba (2014). *Adam*. arXiv. "
                             "[arXiv](http://arxiv.org/abs/1412.6980v9)")
    assert c.arxiv_id == "1412.6980" and c.authors == ["Kingma", "Ba"]
    org = parse_reference("8", "Open Science Collaboration (2015). *Estimating the reproducibility "
                               "of psychological science*. Science.")
    assert org.authors == ["Open Science Collaboration"]


def test_reference_entries_wrapped_across_lines_are_joined():
    refs = parse_references("[1] He, K. (2016). \"Deep Residual Learning.\" CVPR.\n"
                            "https://doi.org/10.1109/cvpr.2016.90\n[2] Other, A. (2020). \"T.\" X.")
    assert refs["1"].doi == "10.1109/cvpr.2016.90"
    assert set(refs) == {"1", "2"}


def test_unnumbered_bibliography():
    refs = parse_references("Smith, J. (2019). A study of things. Journal A.\n"
                            "Jones, K., & Lee, M. (2020). Another study. Journal B.")
    assert [c.authors[0] for c in refs.values()] == ["Smith", "Jones"]


# --- markers and sentences -------------------------------------------------------
@pytest.mark.parametrize("spec,expected", [
    ("1", ["1"]), ("2, 5", ["2", "5"]), ("3-5", ["3", "4", "5"]), ("1–2, 7", ["1", "2", "7"]),
])
def test_expand_numbers(spec, expected):
    assert _expand_numbers(spec) == expected


def test_sentence_split_keeps_abbreviations_and_decimals():
    s = split_sentences("He et al. reached 3.57% error [3]. BERT scored 80.5 [2]. E.g. this stays.")
    assert s == ["He et al. reached 3.57% error [3].", "BERT scored 80.5 [2].", "E.g. this stays."]


def test_trailing_marker_after_period_attaches_to_previous_sentence():
    assert split_sentences("A fact. [4] Next one.") == ["A fact. [4]", "Next one."]


# --- end-to-end extraction -------------------------------------------------------
def test_sample_report_deterministic():
    ex = extract(read_report(ROOT / "examples" / "sample_report.md"))
    assert len(ex.citations) == 8 and not ex.warnings
    by_text = {c.text: c.citation_keys for c in ex.claims}
    assert by_text["The Transformer reached 28.4 BLEU on the WMT 2014 English-to-German translation task."] == ["1"]
    assert by_text["GPT-3 has 175 billion parameters and was evaluated in the few-shot setting."] == ["7"]
    assert by_text["Pre-training on large amounts of text then made these models broadly useful."] == ["2", "7"]
    assert "The cited work introduced the Transformer architecture that later language models build on." in by_text


def test_clauses_with_different_citations_are_split():
    ex = extract(doc_from("Residuals made deep nets trainable [1], and attention replaced recurrence [2].\n",
                          "1. A (2016). *X*. V.\n2. B (2017). *Y*. V."))
    assert [(c.text, c.citation_keys) for c in ex.claims] == [
        ("Residuals made deep nets trainable.", ["1"]),
        ("Attention replaced recurrence.", ["2"]),
    ]


def test_author_year_and_inline_doi_and_missing_reference():
    ex = extract(doc_from("Ioannidis (2005) argues most findings are false. "
                          "Replication rates were low (doi:10.1126/science.aac4716). "
                          "Something else [9].\n",
                          "1. John P. A. Ioannidis (2005). *Why Most Published Research Findings Are False*. PLoS."))
    keys = [c.citation_keys for c in ex.claims]
    assert keys == [["1"], ["doi:10.1126/science.aac4716"], ["9"]]
    assert ex.claims[0].text == "Ioannidis argues most findings are false."
    assert any("[9] is cited" in w for w in ex.warnings)


# --- LLM atomiser contract (no server needed) -------------------------------------
class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def chat_json(self, *a, **k):
        return self.reply


def test_llm_atomize_accepts_valid_split():
    out = llm_atomize(FakeLLM({"claims": [{"text": "A is true", "citations": ["1"]},
                                          {"text": "B is true", "citations": ["[2]"]}]}),
                      "A is true [1] and B is true [2].", ["1", "2"])
    assert out == [("A is true.", ["1"]), ("B is true.", ["2"])]


def test_llm_atomize_rejects_invented_or_dropped_citations():
    # citation 3 is invented and citation 2 is dropped -> fall back to deterministic
    assert llm_atomize(FakeLLM({"claims": [{"text": "A", "citations": ["1", "3"]}]}),
                       "A [1] B [2].", ["1", "2"]) is None


def test_llm_markers_left_in_claim_text_are_cleaned():
    out = llm_atomize(FakeLLM({"claims": [{"text": "[1] introduced the Transformer", "citations": ["1"]},
                                          {"text": "BERT scored 80.5 [2].", "citations": ["2"]}]}),
                      "[1] introduced the Transformer and BERT scored 80.5 [2].", ["1", "2"])
    assert out == [("The cited work introduced the Transformer.", ["1"]), ("BERT scored 80.5.", ["2"])]


def test_llm_atomize_rejects_changed_numbers():
    sentence = "The Transformer reached 28.4 BLEU on WMT 2014 [1]."
    bad = FakeLLM({"claims": [{"text": "The Transformer reached 28.5 BLEU on WMT 2014", "citations": ["1"]}]})
    good = FakeLLM({"claims": [{"text": "The Transformer reached 28.4 BLEU on WMT 2014", "citations": ["1"]}]})
    assert llm_atomize(bad, sentence, ["1"]) is None
    assert llm_atomize(good, sentence, ["1"]) == [("The Transformer reached 28.4 BLEU on WMT 2014.", ["1"])]


def test_claims_keep_original_sentence_with_normalised_markers():
    ex = extract(read_report(ROOT / "examples" / "sample_report.md"))
    gpt3 = next(c for c in ex.claims if c.citation_keys == ["7"] and "175 billion" in c.text)
    assert gpt3.sentence == "GPT-3 has 175 billion parameters and was evaluated in the few-shot setting [7]."
    first = next(c for c in ex.claims if c.citation_keys == ["3"])
    assert first.sentence.startswith("Two architectural ideas did most of the work") and "[3]" in first.sentence
