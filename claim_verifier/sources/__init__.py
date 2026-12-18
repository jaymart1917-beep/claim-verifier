"""Clients for free scholarly APIs. Each returns `Record`s with one common shape."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Record:
    source: str                   # crossref | openalex | semantic_scholar | arxiv
    title: str = ""
    authors: list[str] = field(default_factory=list)  # full display names
    year: int | None = None
    venue: str = ""
    doi: str = ""
    arxiv_id: str = ""
    openalex_id: str = ""
    s2_id: str = ""
    url: str = ""
    abstract: str = ""
    oa_urls: list[str] = field(default_factory=list)


def strip_tags(text: str) -> str:
    """Crossref abstracts are JATS XML: drop tags, collapse whitespace."""
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def clean_doi(doi: str | None) -> str:
    doi = (doi or "").strip()
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", doi, flags=re.IGNORECASE)
    return doi.lower()
