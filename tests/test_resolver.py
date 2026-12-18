"""Resolver tests against canned API responses (no network)."""

import json

import pytest

from claim_verifier.config import Config
from claim_verifier.http import Response
from claim_verifier.models import Citation, ResolveStatus
from claim_verifier.resolve import Resolver, title_similarity


class FakeHttp:
    """Routes GETs to canned responses; anything unrouted is a 404."""

    def __init__(self, routes):
        self.routes = routes          # list of (url_substring, params_substring_or_None, status, body)
        self.failures = []
        self.host_headers = {}
        self.calls = []

    def get(self, url, params=None, headers=None):
        self.calls.append((url, params))
        blob = json.dumps(params or {})
        for sub, psub, status, body in self.routes:
            if sub in url and (psub is None or psub in blob):
                raw = body if isinstance(body, (bytes, str)) else json.dumps(body)
                raw = raw.encode() if isinstance(raw, str) else raw
                if status >= 429 or status == 0:
                    self.failures.append((url, status))
                return Response(url, status, raw)
        return Response(url, 404, b"")

    def get_json(self, url, params=None, **kw):
        r = self.get(url, params)
        return r.json() if r.ok else None


def crossref_msg(doi, title, authors, year, venue="Venue"):
    return {"status": "ok", "message": {
        "DOI": doi, "title": [title], "issued": {"date-parts": [[year]]},
        "container-title": [venue],
        "author": [{"given": g, "family": f} for g, f in authors]}}


IOANNIDIS = crossref_msg("10.1371/journal.pmed.0020124", "Why Most Published Research Findings Are False",
                         [("John P. A.", "Ioannidis")], 2005, "PLoS Medicine")


def cite(**kw):
    base = dict(key="1", title="Why Most Published Research Findings Are False",
                authors=["Ioannidis"], year=2005, doi="10.1371/journal.pmed.0020124")
    base.update(kw)
    return Citation(**base)


def resolver(routes):
    return Resolver(FakeHttp(routes), Config(contact_email=""))


# --- title similarity ---------------------------------------------------------------
@pytest.mark.parametrize("a,b,minimum", [
    ("Attention Is All You Need", "Attention is all you need.", 100),
    ("BERT", "BERT: Pre-training of Deep Bidirectional Transformers", 90),
    ("Deep Residual Learning for Image Recognition", "Deep residual learning for image-recognition", 95),
])
def test_title_similarity_tolerant(a, b, minimum):
    assert title_similarity(a, b) >= minimum


def test_title_similarity_rejects_different_papers():
    assert title_similarity("Attention Is All You Need", "Sleep and memory consolidation in adults") < 50


# --- DOI path -------------------------------------------------------------------------
def test_doi_found_with_clean_metadata():
    src = resolver([("api.crossref.org/works/10.1371", None, 200, IOANNIDIS)]).resolve(cite())
    assert src.status == ResolveStatus.FOUND
    assert src.matched_via == "crossref:doi"
    assert src.mismatches == []


def test_fabricated_doi_and_title_is_not_found():
    unrelated = {"status": "ok", "message": {"items": [crossref_msg("10.1/x", "Quantum dots in agriculture",
                                                                    [("A", "Lee")], 2020)["message"]]}}
    r = resolver([("api.crossref.org/works", "query.bibliographic", 200, unrelated)])
    src = r.resolve(cite(doi="10.1162/jocn.2021.99871", title="Sleep Deprivation Impairs Episodic Memory",
                         authors=["Hartmann"], year=2021))
    assert src.status == ResolveStatus.NOT_FOUND
    assert "DOI not found" in src.notes


def test_api_errors_give_lookup_failed_not_fabricated():
    r = resolver([("api.crossref.org", None, 503, "down"), ("api.openalex.org", None, 503, "down")])
    src = r.resolve(cite(doi="10.9999/real.paper"))
    assert src.status == ResolveStatus.LOOKUP_FAILED
    assert any("failed" in n for n in src.notes)


def test_doi_pointing_to_other_paper_is_flagged_and_title_search_recovers():
    wrong = crossref_msg("10.1371/journal.pmed.0020124", "Something Entirely Different About Fish",
                         [("B", "Other")], 2005)
    search = {"status": "ok", "message": {"items": [crossref_msg(
        "10.1371/journal.pmed.0020124x", "Why Most Published Research Findings Are False",
        [("John P. A.", "Ioannidis")], 2005)["message"]]}}
    r = resolver([("api.crossref.org/works/10.1371", None, 200, wrong),
                  ("api.crossref.org/works", "query.bibliographic", 200, search)])
    src = r.resolve(cite())
    assert src.status == ResolveStatus.FOUND
    assert src.matched_via == "crossref:title"
    assert any(m.field == "doi" for m in src.mismatches)


# --- metadata mismatches -----------------------------------------------------------------
def test_year_off_by_two_is_major_and_off_by_one_is_minor():
    r = resolver([("api.crossref.org/works/10.1371", None, 200, IOANNIDIS)])
    major = r.resolve(cite(year=2018)).mismatches
    assert [(m.field, m.severity) for m in major] == [("year", "major")]
    minor = r.resolve(cite(year=2006)).mismatches
    assert [(m.field, m.severity) for m in minor] == [("year", "minor")]


def test_wrong_authors_flagged():
    r = resolver([("api.crossref.org/works/10.1371", None, 200, IOANNIDIS)])
    src = r.resolve(cite(authors=["Smith", "Jones"]))
    assert [m.field for m in src.mismatches] == ["authors"]


# --- title-only path -------------------------------------------------------------------------
def test_title_only_prefers_record_closest_in_year():
    reupload = crossref_msg("10.65215/x", "Attention Is All You Need", [("Ashish", "Vaswani")], 2025)["message"]
    original = crossref_msg("10.48550/arxiv.1706.03762", "Attention Is All You Need",
                            [("Ashish", "Vaswani")], 2017)["message"]
    r = resolver([("api.crossref.org/works", "query.bibliographic", 200,
                   {"status": "ok", "message": {"items": [reupload, original]}})])
    src = r.resolve(Citation(key="1", title="Attention Is All You Need", authors=["Vaswani"], year=2017))
    assert src.status == ResolveStatus.FOUND and src.year == 2017


def test_near_miss_title_is_ambiguous():
    near = crossref_msg("10.1/y", "Why Most Published Research Findings Are Probably False", [("C", "Nobody")], 2011)["message"]
    r = resolver([("api.crossref.org/works", "query.bibliographic", 200,
                   {"status": "ok", "message": {"items": [near]}})])
    src = r.resolve(cite(doi=""))
    assert src.status == ResolveStatus.AMBIGUOUS


def test_citation_without_title_or_ids():
    src = resolver([]).resolve(Citation(key="ay:Smith2019", authors=["Smith"], year=2019))
    assert src.status == ResolveStatus.NOT_FOUND
    assert "no title or identifier to look up" in src.notes


def test_web_page_citation():
    r = resolver([("example.org/page", None, 200, "<html><title>A Page</title></html>")])
    src = r.resolve(Citation(key="url:https://example.org/page", url="https://example.org/page"))
    assert src.status == ResolveStatus.FOUND and src.title == "A Page"
    gone = resolver([]).resolve(Citation(key="url:https://example.org/gone", url="https://example.org/gone"))
    assert gone.status == ResolveStatus.NOT_FOUND


@pytest.mark.parametrize("cited,found,ok", [
    ("NeurIPS", "Advances in Neural Information Processing Systems 30", True),
    ("NAACL", "Proceedings of the 2019 Conference of the North American Chapter of the "
              "Association for Computational Linguistics", True),
    ("PLoS Medicine", "PLOS Medicine", True),
    ("Nature", "Journal of Cognitive Neuroscience", False),
])
def test_venue_matching_handles_acronyms(cited, found, ok):
    from claim_verifier.resolve import venue_matches
    assert venue_matches(cited, found) is ok


def test_preprint_only_record_does_not_flag_venue():
    feed = ("<feed xmlns='http://www.w3.org/2005/Atom'><entry><id>http://arxiv.org/abs/2005.14165v4</id>"
            "<title>Language Models are Few-Shot Learners</title><published>2020-05-28T00:00:00Z</published>"
            "<author><name>Tom B. Brown</name></author><summary>GPT-3.</summary></entry></feed>")
    r = resolver([("export.arxiv.org", None, 200, feed)])
    src = r.resolve(Citation(key="7", title="Language Models are Few-Shot Learners", authors=["Brown"],
                             year=2020, venue="Neural Information Processing Systems", arxiv_id="2005.14165"))
    assert src.status == ResolveStatus.FOUND and src.mismatches == []
