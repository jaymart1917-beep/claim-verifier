"""arXiv API: https://export.arxiv.org/api/query (free; asks for 3 s between calls)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from . import Record, clean_doi

BASE = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _text(el, tag: str) -> str:
    node = el.find(tag, NS)
    return " ".join(node.text.split()) if node is not None and node.text else ""


def parse_feed(xml_text: str) -> list[Record]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    out = []
    for entry in root.findall("a:entry", NS):
        entry_id = _text(entry, "a:id")
        title = _text(entry, "a:title")
        if not title or "api/errors" in entry_id or title.lower() == "error":
            continue
        m = re.search(r"arxiv\.org/abs/(.+?)(?:v\d+)?$", entry_id)
        aid = m.group(1) if m else ""
        published = _text(entry, "a:published")
        out.append(Record(
            source="arxiv",
            title=title,
            authors=[_text(a, "a:name") for a in entry.findall("a:author", NS)],
            year=int(published[:4]) if published[:4].isdigit() else None,
            venue=_text(entry, "arxiv:journal_ref") or "arXiv",
            doi=clean_doi(_text(entry, "arxiv:doi")),
            arxiv_id=aid,
            url=f"https://arxiv.org/abs/{aid}" if aid else entry_id,
            abstract=_text(entry, "a:summary"),
            oa_urls=[f"https://arxiv.org/pdf/{aid}"] if aid else [],
        ))
    return out


def search_title(http, title: str, rows: int = 3) -> list[Record]:
    words = re.sub(r"[^\w\s-]", " ", title).split()
    if not words:
        return []
    query = "ti:\"" + " ".join(words) + "\""
    resp = http.get(BASE, params={"search_query": query, "max_results": rows})
    return parse_feed(resp.text) if resp.ok else []


def by_id(http, arxiv_id: str) -> Record | None:
    resp = http.get(BASE, params={"id_list": arxiv_id, "max_results": 1})
    if not resp.ok:
        return None
    recs = parse_feed(resp.text)
    return recs[0] if recs else None
