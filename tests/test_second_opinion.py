"""The second opinion for borderline verdicts: when it runs and how opinions combine."""

import pytest

import claim_verifier.judge as J
from claim_verifier.judge import Judgment
from claim_verifier.models import Verdict

V = Verdict


def run(monkeypatch, opinions, passages=3):
    """opinions: the Judgment returned for review 1, 2, 3."""
    asked = []

    def fake_judge(llm, claim, key, source, text_kind, passages, source_text, review=1):
        asked.append(review)
        return opinions[review - 1]

    monkeypatch.setattr(J, "judge", fake_judge)
    result = J.second_opinion(None, None, "1", None, "full_text", ["p"] * passages, "text")
    return result, asked


def j(v, *flags):
    return Judgment(v, f"reason {v.value}", "quote", list(flags))


@pytest.mark.parametrize("v", [V.SUPPORTED, V.CONTRADICTED, V.FABRICATED, V.UNVERIFIABLE])
def test_confident_verdicts_get_no_second_opinion(monkeypatch, v):
    result, asked = run(monkeypatch, [j(v)])
    assert asked == [1] and result.verdict == v


def test_agreement_keeps_the_first_and_says_so(monkeypatch):
    result, asked = run(monkeypatch, [j(V.PARTIAL), j(V.PARTIAL)])
    assert asked == [1, 2] and result.verdict == V.PARTIAL
    assert result.flags == ["second opinion agreed: PARTIAL"]


def test_two_of_three_wins(monkeypatch):
    first, second, third = j(V.PARTIAL), j(V.SUPPORTED, "s"), j(V.SUPPORTED, "t")
    result, asked = run(monkeypatch, [first, second, third])
    assert asked == [1, 2, 3] and result is second
    assert result.flags[-1] == "opinions differed (PARTIAL, SUPPORTED, SUPPORTED): SUPPORTED by 2 of 3"


def test_the_first_opinion_is_kept_when_the_tie_break_sides_with_it(monkeypatch):
    first = j(V.UNSUPPORTED)
    result, _ = run(monkeypatch, [first, j(V.PARTIAL), j(V.UNSUPPORTED)])
    assert result is first and "UNSUPPORTED by 2 of 3" in result.flags[-1]


def test_three_different_opinions_take_the_middle_and_ask_for_a_look(monkeypatch):
    result, _ = run(monkeypatch, [j(V.UNSUPPORTED), j(V.SUPPORTED), j(V.PARTIAL)])
    assert result.verdict == V.PARTIAL and "check by hand" in result.flags[-1]


def test_abstract_only_unverifiable_counts_as_unsupported(monkeypatch):
    """On abstracts judge() reports UNSUPPORTED as UNVERIFIABLE; it must vote as UNSUPPORTED."""
    first = j(V.PARTIAL, "abstract only")
    second, third = j(V.UNVERIFIABLE, "abstract only"), j(V.UNVERIFIABLE, "abstract only")
    result, asked = run(monkeypatch, [first, second, third])
    assert asked == [1, 2, 3] and result is second and "by 2 of 3" in result.flags[-1]


def test_an_opinion_without_a_verbatim_quote_does_not_vote(monkeypatch):
    first = j(V.PARTIAL)
    result, asked = run(monkeypatch, [first, j(V.UNVERIFIABLE, "quote not found verbatim (x)")])
    assert asked == [1, 2] and result is first and "first verdict kept" in result.flags[-1]


def test_a_single_passage_gets_no_second_opinion(monkeypatch):
    result, asked = run(monkeypatch, [j(V.PARTIAL)], passages=1)
    assert asked == [1]


UNCONF = "contradiction rests on the judge's reading alone: check by hand"
CONF = "contradiction confirmed: figures differ for the same statement"


def test_a_contradiction_without_differing_figures_votes_as_unsupported(monkeypatch):
    """Seen on the sample report: two reviews outvoted UNSUPPORTED with an unbacked CONTRADICTED."""
    first = j(V.UNSUPPORTED)
    result, asked = run(monkeypatch, [first, j(V.CONTRADICTED, UNCONF)])
    assert asked == [1, 2] and result is first and result.verdict == V.UNSUPPORTED


def test_unbacked_contradictions_that_win_the_vote_become_unsupported(monkeypatch):
    result, _ = run(monkeypatch, [j(V.PARTIAL), j(V.CONTRADICTED, UNCONF), j(V.CONTRADICTED, UNCONF)])
    assert result.verdict == V.UNSUPPORTED and result.quote == ""
    assert UNCONF not in result.flags and "counted as UNSUPPORTED" in " ".join(result.flags)


def test_a_contradiction_with_differing_figures_still_counts(monkeypatch):
    result, _ = run(monkeypatch, [j(V.PARTIAL), j(V.CONTRADICTED, CONF), j(V.CONTRADICTED, CONF)])
    assert result.verdict == V.CONTRADICTED and "by 2 of 3" in result.flags[-1]
