"""OpenAlex API: https://api.openalex.org (free, no key; mailto = polite pool)."""

from __future__ import annotations

import re
from urllib.parse import quote

from . import Record, clean_doi

BASE = "https://api.openalex.org/works"


def rebuild_abstract(inv: dict | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]}."""
    if not inv:
        return ""
    words = {pos: word for word, positions in inv.items() for pos in positions}
    return " ".join(words[i] for i in sorted(words))


def _oa_urls(w: dict) -> list[str]:
    urls: list[str] = []
    best = w.get("best_oa_location") or {}
    for u in (best.get("pdf_url"), (w.get("open_access") or {}).get("oa_url"), best.get("landing_page_url")):
        if u:
            urls.append(u)
    for loc in w.get("locations") or []:
        if loc.get("is_oa"):
            urls += [u for u in (loc.get("pdf_url"), loc.get("landing_page_url")) if u]
    return list(dict.fromkeys(urls))


def to_record(w: dict) -> Record:
    ids = w.get("ids") or {}
    arxiv = ""
    for loc in w.get("locations") or []:
        m = re.search(r"arxiv\.org/abs/(.+?)(?:v\d+)?$", loc.get("landing_page_url") or "")
        if m:
            arxiv = m.group(1)
            break
    return Record(
        source="openalex",
        title=w.get("display_name") or w.get("title") or "",
        authors=[a["author"]["display_name"] for a in w.get("authorships") or []
                 if (a.get("author") or {}).get("display_name")],
        year=w.get("publication_year"),
        venue=((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "",
        doi=clean_doi(w.get("doi") or ids.get("doi")),
        arxiv_id=arxiv,
        openalex_id=(w.get("id") or "").rsplit("/", 1)[-1],
        url=w.get("doi") or w.get("id") or "",
        abstract=rebuild_abstract(w.get("abstract_inverted_index")),
        oa_urls=_oa_urls(w),
    )


def by_doi(http, doi: str, mailto: str = "") -> Record | None:
    data = http.get_json(f"{BASE}/doi:{quote(clean_doi(doi), safe='/:();')}", params={"mailto": mailto})
    return to_record(data) if data and data.get("id") else None


def search(http, title: str, rows: int = 5, mailto: str = "") -> list[Record]:
    # Commas break OpenAlex filter syntax, so use the general `search` param.
    data = http.get_json(BASE, params={"search": title.replace(",", " "), "per-page": rows, "mailto": mailto})
    return [to_record(w) for w in (data or {}).get("results", [])]
