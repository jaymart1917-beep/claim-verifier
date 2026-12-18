"""Semantic Scholar Graph API (free, no key; shared rate limit, so expect 429s)."""

from __future__ import annotations

from urllib.parse import quote

from . import Record, clean_doi

BASE = "https://api.semanticscholar.org/graph/v1/paper"
FIELDS = "title,authors,year,venue,externalIds,abstract,openAccessPdf,url"


def to_record(p: dict) -> Record:
    ext = p.get("externalIds") or {}
    pdf = (p.get("openAccessPdf") or {}).get("url")
    return Record(
        source="semantic_scholar",
        title=p.get("title") or "",
        authors=[a.get("name", "") for a in p.get("authors") or [] if a.get("name")],
        year=p.get("year"),
        venue=p.get("venue") or "",
        doi=clean_doi(ext.get("DOI")),
        arxiv_id=ext.get("ArXiv") or "",
        s2_id=p.get("paperId") or "",
        url=p.get("url") or "",
        abstract=p.get("abstract") or "",
        oa_urls=[pdf] if pdf else [],
    )


def by_id(http, paper_id: str) -> Record | None:
    """paper_id: a 40-hex S2 id, or 'DOI:...', 'ARXIV:...'."""
    data = http.get_json(f"{BASE}/{quote(paper_id, safe=':/')}", params={"fields": FIELDS})
    return to_record(data) if data and data.get("paperId") else None


def match(http, title: str) -> Record | None:
    """Best title match (S2 returns 404 when nothing is close)."""
    data = http.get_json(f"{BASE}/search/match", params={"query": title, "fields": FIELDS})
    items = (data or {}).get("data") or []
    return to_record(items[0]) if items else None
