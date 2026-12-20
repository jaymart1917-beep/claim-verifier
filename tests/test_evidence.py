import pytest

from claim_verifier.evidence import chunk, figures, flatten, rank, tokenize, words_to_digits

PAPER = """Deeper neural networks are more difficult to train. We present a residual learning
framework to ease the training of networks. On the ImageNet dataset we evaluate residual nets
with a depth of up to 152 layers, 8x deeper than VGG nets. An ensemble of these residual nets
achieves 3.57% error on the ImageNet test set. This result won the 1st place on the ILSVRC 2015
classification task. We also present analysis on CIFAR-10 with 100 and 1000 layers. The depth of
representations is of central importance for many visual recognition tasks. Solely due to our
extremely deep representations, we obtain a 28% relative improvement on the COCO object detection
dataset. Thirty-six percent of the runs diverged without normalization (Fig. 3 shows e.g. the curves)."""


# --- tokenizer --------------------------------------------------------------------------
def test_tokenize_keeps_numbers_drops_stopwords_and_stems():
    assert tokenize("The model reached 28.4 BLEU on 80.5% of the layers") == \
        ["model", "reach", "28.4", "bleu", "80.5", "layer"]


def test_tokenize_splits_hyphenated_words():
    assert tokenize("English-to-German") == ["english", "german"]


@pytest.mark.parametrize("text,expected", [
    ("Thirty-six percent", "36 percent"),
    ("ninety seven studies", "97 studies"),
    ("one of twelve", "1 of 12"),
])
def test_words_to_digits(text, expected):
    assert words_to_digits(text) == expected


def test_figures_ignore_numbers_inside_names():
    assert figures("GPT-3 on CIFAR-10 reached 36% and 3.57 error") == {"36", "3.57"}
    assert figures("Thirty-six percent") == {"36"}


# --- chunking ---------------------------------------------------------------------------
def test_chunk_offsets_point_into_flattened_text():
    flat = flatten(PAPER)
    passages = chunk(PAPER)
    assert len(passages) >= 3
    for p in passages:
        assert flat[p.start:p.start + len(p.text)] == p.text


def test_chunks_overlap_and_keep_abbreviations_intact():
    passages = chunk(PAPER, window=3, stride=2)
    # consecutive windows share one sentence
    assert passages[0].text.split(". ")[-1] in passages[1].text
    assert any("(Fig. 3 shows e.g. the curves)" in p.text for p in passages)


def test_very_long_sentence_is_cut():
    text = "word " * 400 + "end."
    assert all(len(p.text) <= 4 * 600 + 10 for p in chunk(text))
    assert len(chunk(text, window=1, stride=1)) >= 3


def test_chunk_empty():
    assert chunk("") == [] and rank("anything", "") == []


# --- ranking ----------------------------------------------------------------------------
def test_rank_finds_passage_with_matching_figure():
    top = rank("Residual nets were evaluated with a depth of 152 layers on ImageNet.", PAPER, k=1)[0]
    assert "152 layers" in top.text


def test_rank_distorted_number_still_finds_the_right_passage():
    top = rank("An ensemble achieved 9.99% error on the ImageNet test set.", PAPER, k=1)[0]
    assert "3.57% error" in top.text


def test_rank_number_words_match_digits():
    top = rank("36% of runs diverged without normalization.", PAPER, k=1)[0]
    assert "Thirty-six percent" in top.text


def test_top_passages_do_not_heavily_overlap():
    top = rank("deep residual networks ImageNet layers", PAPER, k=3)
    for i, a in enumerate(top):
        for b in top[i + 1:]:
            shared = min(a.start + len(a.text), b.start + len(b.text)) - max(a.start, b.start)
            assert shared <= 0.5 * min(len(a.text), len(b.text))


# --- quantity-aware ranking --------------------------------------------------------------
from claim_verifier.evidence import quantities  # noqa: E402


def test_quantities_are_the_words_that_follow_a_number():
    assert quantities("roughly 50 billion training tokens") == {"billion", "train", "token"}
    assert quantities("BERTLARGE contains 340M parameters") == {"million", "parameter"}
    assert quantities("trained for 3 epochs on the data") == {"epoch"}
    assert quantities("no numbers here") == set()


def test_passage_with_a_different_number_for_the_same_quantity_ranks_first():
    filler = " ".join(f"Sentence {w} discusses model size and training in general terms." for w in
                      ("one", "two", "three", "four", "five", "six", "seven", "eight"))
    text = (filler + " All models were trained for a total of 300 billion tokens. " + filler)
    top = rank("Every model saw roughly 50 billion training tokens.", text, k=1)[0]
    assert "300 billion tokens" in top.text


# --- similar numbers, extension, repeated sentences ----------------------------------------
from claim_verifier.evidence import numbered  # noqa: E402


def test_numbered_pairs_each_number_with_what_it_counts():
    assert numbered("networks with more than 1000 layers") == {(1000.0, "layer")}
    assert numbered("this 1202-layer network is worse") == {(1202.0, "layer"), (1202.0, "network")}
    assert numbered("no numbers here") == set()


def _filler(n, topic="layers"):
    return " ".join(f"Sentence {i} talks about {topic} of 20 layers in general terms." for i in range(n))


def test_a_similar_number_of_the_same_thing_outranks_a_different_one():
    text = (_filler(8) + " We trained a 1202-layer network on the data. " + _filler(8, "depth")
            + " We trained a 34-layer network on the data. " + _filler(8, "depth"))
    top = rank("A network with 1000 layers was trained.", text, k=1)[0]
    assert "1202-layer" in top.text


def test_each_passage_runs_two_sentences_past_its_window():
    """The deciding sentence often comes right after the ones that match the claim's words."""
    text = (_filler(10, "speed") + " We explore a model of over 1000 layers. We set n to 200."
            " It trains without difficulty. Its training error is low. There are open problems."
            " The test result of this model is worse than the shallower one. " + _filler(10, "speed"))
    top = rank("Models with over 1000 layers were explored.", text, k=1)[0]
    assert "worse than the shallower one" in top.text


def test_a_passage_whose_sentences_are_already_shown_is_skipped():
    """Abstracts often appear twice in a paper's extracted text."""
    abstract = ("Residual networks ease training. They reach 3.57% error on ImageNet. "
                "We also analyse CIFAR-10 with 100 and 1000 layers. Depth matters for vision.")
    text = abstract + " " + _filler(12, "speed") + " " + abstract + " " + _filler(12, "speed")
    top = rank("Residual networks analysed CIFAR-10 with 1000 layers.", text, k=3)
    assert sum("We also analyse CIFAR-10" in p.text for p in top) == 1   # the copy is not shown again
