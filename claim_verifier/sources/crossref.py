"""Crossref REST API: https://api.crossref.org (free, no key; mailto = polite pool)."""

from __future__ import annotations

from urllib.parse import quote

from . import Record, clean_doi, strip_tags

BASE = "https://api.crossref.org/works"
SELECT = "DOI,title,author,issued,published,container-title,abstract,type,link,URL"


def _year(msg: dict) -> int | None:
    for k in ("issued", "published", "published-print", "published-online", "created"):
        parts = (msg.get(k) or {}).get("date-parts") or [[None]]
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


def _authors(msg: dict) -> list[str]:
    out = []
    for a in msg.get("author") or []:
        name = " ".join(x for x in (a.get("given"), a.get("family")) if x) or a.get("name", "")
        if name:
            out.append(name)
    return out


def to_record(msg: dict) -> Record:
    doi = clean_doi(msg.get("DOI"))
    return Record(
        source="crossref",
        title=strip_tags(" ".join(msg.get("title") or [])),
        authors=_authors(msg),
        year=_year(msg),
        venue=" ".join(msg.get("container-title") or []),
        doi=doi,
        url=msg.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
        abstract=strip_tags(msg.get("abstract", "")),
    )


def by_doi(http, doi: str, mailto: str = "") -> Record | None:
    data = http.get_json(f"{BASE}/{quote(clean_doi(doi), safe='/:();')}", params={"mailto": mailto})
    if not data or data.get("status") != "ok":
        return None
    return to_record(data["message"])


def search(http, title: str, author: str = "", rows: int = 5, mailto: str = "") -> list[Record]:
    params = {"query.bibliographic": title, "rows": rows, "select": SELECT, "mailto": mailto}
    if author:
        params["query.author"] = author
    data = http.get_json(BASE, params=params)
    return [to_record(m) for m in ((data or {}).get("message") or {}).get("items", [])]
