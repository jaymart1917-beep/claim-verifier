"""Report writer tests: content, escaping, links, quote highlighting."""

from pathlib import Path

from claim_verifier.extract import Extraction
from claim_verifier.models import (Citation, Claim, ClaimResult, Mismatch, Passage, ResolveStatus,
                                   Source, Verdict)
from claim_verifier.pipeline import VerificationResult
from claim_verifier.report import quote_spans, render_html, render_markdown, source_url, write_reports
from claim_verifier.retrieve import SourceText

PASSAGE = "Some context first. Our model achieves 28.4 BLEU on the WMT 2014 English-to-German task. More text."
QUOTE = "Our model achieves 28.4 BLEU on the WMT 2014 English-to-German task."


def make_result() -> VerificationResult:
    found = Source("1", ResolveStatus.FOUND, title="Attention Is All You Need", year=2017,
                   arxiv_id="1706.03762", mismatches=[Mismatch("year", "2018", "2017")])
    missing = Source("2", ResolveStatus.NOT_FOUND)
    evil = Source("3", ResolveStatus.FOUND, title="<script>alert(1)</script> | Paper",
                  url="javascript:alert(1)")
    c1 = Claim(1, "The Transformer got 28.4 BLEU.", "It got 28.4 BLEU [1].", ["1"])
    c2 = Claim(2, "Sleep loss cuts memory by 40%.", "Sleep loss cuts memory by 40% [2].", ["2"])
    c3 = Claim(3, "A | pipe and <b>tag</b> claim.", "A | pipe and <b>tag</b> claim [3].", ["3"])
    results = [
        ClaimResult(c1, "1", found, Verdict.SUPPORTED, "Matches.", QUOTE, "full_text",
                    [Passage(PASSAGE, 9.0)], ["minor year mismatch: cited 2018, found 2017"]),
        ClaimResult(c2, "2", missing, Verdict.FABRICATED, "The cited source could not be found."),
        ClaimResult(c3, "3", evil, None, "", "", "full_text", [], ["not judged: LM Studio not reachable"]),
    ]
    citations = {"1": Citation("1", title="Attention Is All You Need", authors=["Vaswani"], year=2018),
                 "2": Citation("2", title="Sleep and Memory", authors=["Hartmann"], year=2021),
                 "3": Citation("3", title="Evil")}
    texts = {"1": SourceText("full_text", PASSAGE, "https://arxiv.org/pdf/1706.03762"),
             "2": SourceText("none"), "3": SourceText("full_text", "x", "javascript:alert(2)")}
    return VerificationResult(Path("my_report.md"), Extraction(citations, [c1, c2, c3]), results,
                              {"1": found, "2": missing, "3": evil}, texts, model="qwen/qwen3-8b")


def test_markdown_has_score_table_details_and_sources():
    md = render_markdown(make_result())
    assert "**50.0% of judged claims supported** (1 of 2 judged; 3 claims in total)" in md
    assert "| [1](#claim-1) | ✓ **SUPPORTED** | The Transformer got 28.4 BLEU. | [1] supported |" in md
    assert "| [3](#claim-3) | – **NOT JUDGED** |" in md
    assert f"Quote from the source: “{QUOTE}”" in md
    assert "[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)" in md
    assert "year: cited 2018, found 2017" in md
    assert "judge model: qwen/qwen3-8b" in md


def test_markdown_escapes_pipes_and_html():
    md = render_markdown(make_result())
    assert "A \\| pipe and &lt;b>tag&lt;/b> claim." in md
    assert "<script>" not in md


def test_html_escapes_everything_from_reports_and_papers():
    page = render_html(make_result())
    assert "<script>alert" not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<b>tag</b>" not in page and "&lt;b&gt;tag&lt;/b&gt;" in page
    assert "javascript:" not in page          # unsafe links are dropped, not rendered


def test_html_score_chips_filter_and_highlight():
    page = render_html(make_result())
    assert '<div class="score">50.0%' in page
    assert 'data-v="SUPPORTED"' in page and 'data-v="FABRICATED"' in page and 'data-v="NOT JUDGED"' in page
    assert f"<mark>{QUOTE}</mark>" in page
    assert 'href="https://arxiv.org/abs/1706.03762"' in page
    assert page.count('class="claim ') == 3


def test_quote_spans_handle_whitespace_case_and_ellipsis():
    text = "Alpha beta gamma delta.  Epsilon\nzeta eta theta iota."
    assert quote_spans(text, "alpha beta gamma delta") == [(0, 22)]
    assert len(quote_spans(text, "Alpha beta gamma ... zeta eta theta")) == 2
    assert quote_spans(text, "zeta eta theta ... alpha beta gamma") == []   # wrong order
    assert quote_spans(text, "") == []


def test_source_url_prefers_doi_then_arxiv():
    assert source_url(Source("1", ResolveStatus.FOUND, doi="10.1/x", arxiv_id="1")) == "https://doi.org/10.1/x"
    assert source_url(Source("1", ResolveStatus.FOUND, arxiv_id="1706.03762")) == "https://arxiv.org/abs/1706.03762"
    assert source_url(None, "https://example.org") == "https://example.org"


def test_write_reports_creates_both_files(tmp_path):
    md_path, html_path = write_reports(make_result(), tmp_path / "out")
    assert md_path.name == "my_report-verification.md" and html_path.name == "my_report-verification.html"
    assert md_path.read_text(encoding="utf-8").startswith("# Claim verification: my_report.md")
    assert html_path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_claim_number_column_never_wraps():
    page = render_html(make_result())
    assert '<th class="num">#</th>' in page
    css = page[page.index("td.num,th.num{"):].split("}", 1)[0]
    assert "white-space:nowrap" in css and "min-width:3.5em" in css


def test_second_opinions_are_summed_up_under_the_score():
    result = make_result()
    assert "second opinion" not in render_markdown(result)
    result.results[0].flags.append("second opinion agreed: PARTIAL")
    result.results[1].flags.append("opinions differed (PARTIAL, SUPPORTED, SUPPORTED): SUPPORTED by 2 of 3")
    result.results[2].flags.append("opinions differed (A, B, C): all three differ, kept the middle one, B; check by hand")
    line = "3 borderline verdicts got a second opinion: 1 agreed, 1 settled 2 of 3, 1 unsettled: check by hand."
    assert line in render_markdown(result)
    assert f'<div class="meta">{line}</div>' in render_html(result)


# --- the plain-language layer ---------------------------------------------------------------
from claim_verifier.report import heads_up  # noqa: E402


def test_html_leads_with_a_plain_answer_and_groups():
    page = render_html(make_result())
    assert "<h2>Some facts are wrong</h2>" in page
    assert "1 of 3 facts match their sources. 1 needs a look. 1 is wrong." in page
    assert page.index('id="wrong"') < page.index('id="look"') < page.index('id="good"')
    assert '<details class="group" id="good">' in page            # matches are folded away
    assert "Made-up source" in page and "This source doesn&#x27;t seem to exist." in page
    assert page.count('<details class="why">') == 3              # every fact keeps its details
    assert '<details class="more">' in page and "All claims" in page


def test_heads_up_puts_mismatches_and_doubts_in_plain_words():
    notes = heads_up(["minor year mismatch: cited 2018, found 2017",
                      "opinions differed (A, B, C): all three differ, kept the middle one, B; check by hand",
                      "abstract only", "quote corrected to the exact source text"])
    assert notes == ["The report got this source's year wrong: it says 2018, the source says 2017.",
                     "The checker wasn't sure about this one. Have a look yourself.",
                     "Only the paper's summary could be read, not the whole paper."]
    assert "📝 The report got this source&#x27;s year wrong" in render_html(make_result())


def test_every_fact_checks_out():
    result = make_result()
    result.results, result.extraction.claims = result.results[:1], result.extraction.claims[:1]
    assert "<h2>Every fact checks out</h2>" in render_html(result)
