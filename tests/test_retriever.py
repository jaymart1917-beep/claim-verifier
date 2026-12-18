"""Retriever tests with canned documents (no network)."""

import io

import pytest

from claim_verifier.cache import Cache
from claim_verifier.http import Response
from claim_verifier.models import ResolveStatus, Source
from claim_verifier.retrieve import Retriever, candidate_urls, matches_title, strip_bibliography

TITLE = "Deep Residual Learning for Image Recognition"
BODY = ("Deeper neural networks are more difficult to train. We present a residual learning framework. "
        "On the ImageNet dataset we evaluate residual nets with a depth of up to 152 layers. ") * 40


def make_pdf(text: str) -> bytes:
    fpdf = pytest.importorskip("fpdf")
    pdf = fpdf.FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 5, text)
    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()


class FakeHttp:
    def __init__(self, pages):
        self.pages = pages            # url -> (status, body, content_type)
        self.cache = Cache(":memory:")
        self.calls = []

    def get(self, url, params=None, headers=None):
        self.calls.append(url)
        status, body, ctype = self.pages.get(url, (404, b"", ""))
        return Response(url, status, body, ctype, url)


def source(**kw):
    base = dict(citation_key="1", status=ResolveStatus.FOUND, title=TITLE,
                abstract="Deeper neural networks are more difficult to train.")
    base.update(kw)
    return Source(**base)


def test_candidate_order_prefers_arxiv_then_pdfs():
    src = source(arxiv_id="1512.03385",
                 oa_urls=["https://example.org/landing", "https://example.org/paper.pdf",
                          "http://arxiv.org/pdf/1512.03385"])
    assert candidate_urls(src) == ["https://arxiv.org/pdf/1512.03385", "https://example.org/paper.pdf",
                                   "https://example.org/landing"]


def test_full_text_from_pdf_with_bibliography_stripped():
    pdf = make_pdf(f"{TITLE}\n\n{BODY}\n\nReferences\n[1] Some cited paper about ImageNet layers.")
    http = FakeHttp({"https://arxiv.org/pdf/1512.03385": (200, pdf, "application/pdf")})
    t = Retriever(http).retrieve(source(arxiv_id="1512.03385"))
    assert t.kind == "full_text"
    assert "152 layers" in t.text
    assert "Some cited paper" not in t.text


def test_landing_page_is_skipped_for_next_candidate():
    landing = b"<html><body><h1>Deep Residual Learning</h1><p>Buy this article.</p></body></html>"
    html = f"<html><body><h1>{TITLE}</h1><article><p>{BODY}</p></article></body></html>".encode()
    http = FakeHttp({"https://pub.example/landing": (200, landing, "text/html"),
                     "https://repo.example/full": (200, html, "text/html")})
    t = Retriever(http).retrieve(source(oa_urls=["https://pub.example/landing", "https://repo.example/full"]))
    assert t.kind == "full_text" and t.origin == "https://repo.example/full"
    assert any("landing page" in n for n in t.notes)


def test_document_for_a_different_paper_is_rejected():
    other = make_pdf("A Survey of Protein Folding Methods\n\n" + "Proteins fold into shapes. " * 300)
    http = FakeHttp({"https://x.example/a.pdf": (200, other, "application/pdf")})
    t = Retriever(http).retrieve(source(oa_urls=["https://x.example/a.pdf"]))
    assert t.kind == "abstract_only"
    assert any("doesn't match the title" in n for n in t.notes)


def test_paywall_falls_back_to_abstract_then_none():
    http = FakeHttp({"https://pub.example/a.pdf": (403, b"", "text/html")})
    t = Retriever(http).retrieve(source(oa_urls=["https://pub.example/a.pdf"]))
    assert t.kind == "abstract_only" and t.text.startswith("Deeper neural networks")
    assert any("HTTP 403" in n for n in t.notes)
    t2 = Retriever(http).retrieve(source(oa_urls=["https://pub.example/a.pdf"], abstract=""))
    assert t2.kind == "none"


def test_not_found_source_makes_no_requests():
    http = FakeHttp({})
    t = Retriever(http).retrieve(source(status=ResolveStatus.NOT_FOUND))
    assert t.kind == "none" and http.calls == []


def test_cited_web_page_uses_lower_length_bar():
    page = b"<html><body><article><p>" + b"The city council approved the budget on Tuesday. " * 10 + b"</p></article></body></html>"
    http = FakeHttp({"https://news.example/story": (200, page, "text/html")})
    src = source(matched_via="web", url="https://news.example/story", title="Budget story", abstract="")
    t = Retriever(http).retrieve(src)
    assert t.kind == "full_text" and "budget" in t.text


def test_extracted_text_is_cached():
    pdf = make_pdf(f"{TITLE}\n\n{BODY}")
    http = FakeHttp({"https://arxiv.org/pdf/1": (200, pdf, "application/pdf")})
    r = Retriever(http)
    r.retrieve(source(arxiv_id="1"))
    assert http.cache.conn.execute("SELECT COUNT(*) FROM kv WHERE ns = 'doc_text'").fetchone()[0] == 1


def test_helpers():
    assert matches_title("Deep Residual Learning for Image\nRecognition\nKaiming He ...", TITLE)
    assert not matches_title("Something else entirely", TITLE)
    text = "Intro text. " * 50 + "\nReferences\n[1] A cited work."
    assert "A cited work" not in strip_bibliography(text)


def test_abstract_is_prepended_when_manuscript_lacks_it():
    pdf = make_pdf(f"{TITLE}\n\n{BODY}")
    http = FakeHttp({"https://repo.example/m.pdf": (200, pdf, "application/pdf")})
    abstract = "Thirty-six percent of replications had statistically significant results."
    t = Retriever(http).retrieve(source(oa_urls=["https://repo.example/m.pdf"], abstract=abstract))
    assert t.kind == "full_text" and t.text.startswith("Abstract: Thirty-six percent")
