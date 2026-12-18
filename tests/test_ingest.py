from pathlib import Path

import pytest

from claim_verifier.ingest import clean_pdf_text, read_report, split_references

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"


def test_markdown_report_splits_at_references_heading():
    doc = read_report(ROOT / "examples" / "sample_report.md")
    assert doc.kind == "md"
    assert "## Short answer" in doc.body
    assert "## References" not in doc.body
    assert doc.references.startswith("1. Ashish Vaswani")
    assert doc.references.count("\n") == 7  # 8 entries


@pytest.mark.parametrize("name", ["sample.txt", "sample.pdf"])
def test_txt_and_pdf_find_sources_section(name):
    doc = read_report(FIX / name)
    assert "28.4 BLEU" in doc.body
    assert "Sources" not in doc.body
    assert "Deep Residual Learning" in doc.references
    assert "10.1371/journal.pmed.0020124" in doc.references


def test_uses_last_reference_heading_and_keeps_later_sections():
    text = "# T\nSee Sources below.\n## Sources\n1. A\n## Appendix\nmore text"
    body, refs = split_references(text)
    assert refs == "1. A"
    assert "Appendix" in body and "more text" in body


def test_no_reference_section():
    body, refs = split_references("just text [1]")
    assert refs == "" and body == "just text [1]"


def test_pdf_dehyphenation():
    assert clean_pdf_text("memory consoli-\ndation") == "memory consolidation"


def test_unsupported_extension(tmp_path):
    f = tmp_path / "r.docx"
    f.write_text("x")
    with pytest.raises(ValueError):
        read_report(f)
