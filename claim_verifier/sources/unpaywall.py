"""Unpaywall API: https://api.unpaywall.org/v2/{doi}?email=... (free; email required)."""

from __future__ import annotations

from urllib.parse import quote

from . import clean_doi

BASE = "https://api.unpaywall.org/v2"


def oa_urls(http, doi: str, email: str) -> list[str]:
    if not email or not doi:
        return []
    data = http.get_json(f"{BASE}/{quote(clean_doi(doi), safe='/:();')}", params={"email": email})
    if not data:
        return []
    urls = []
    locs = [data.get("best_oa_location") or {}] + list(data.get("oa_locations") or [])
    for loc in locs:
        urls += [u for u in (loc.get("url_for_pdf"), loc.get("url_for_landing_page"), loc.get("url")) if u]
    return list(dict.fromkeys(urls))
