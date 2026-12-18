"""Plain dataclasses passed between pipeline stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIAL = "PARTIAL"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    FABRICATED = "FABRICATED"      # source not found
    UNVERIFIABLE = "UNVERIFIABLE"  # source exists, no accessible text


class ResolveStatus(str, Enum):
    FOUND = "FOUND"
    NOT_FOUND = "NOT_FOUND"
    AMBIGUOUS = "AMBIGUOUS"
    LOOKUP_FAILED = "LOOKUP_FAILED"  # APIs errored (429/5xx/network): we can't say it's fake


@dataclass
class Citation:
    """A source as the report cites it (before any lookup)."""
    key: str                      # "3" for [3], or "doi:..."/"url:..." for inline ones
    raw: str = ""                 # the original reference-list line
    title: str = ""
    authors: list[str] = field(default_factory=list)  # surnames, lowercase-insensitive
    year: int | None = None
    venue: str = ""
    doi: str = ""
    arxiv_id: str = ""
    url: str = ""


@dataclass
class Claim:
    id: int
    text: str                     # the atomic claim
    sentence: str                 # the report's original sentence, markers as [key];
                                  # the judge sees it so it rules on what was actually said
    citation_keys: list[str]
    section: str = ""


@dataclass
class Mismatch:
    field: str                    # year | authors | venue | title | doi
    cited: str
    found: str
    severity: str = "major"       # major | minor


@dataclass
class Source:
    """A citation after resolution against the scholarly APIs."""
    citation_key: str
    status: ResolveStatus
    title: str = ""
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    venue: str = ""
    doi: str = ""
    arxiv_id: str = ""
    openalex_id: str = ""
    s2_id: str = ""
    url: str = ""
    abstract: str = ""
    oa_urls: list[str] = field(default_factory=list)
    match_score: float = 0.0
    matched_via: str = ""         # e.g. "crossref:doi", "openalex:title"
    mismatches: list[Mismatch] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Passage:
    text: str
    score: float
    start: int = 0                # character offset in the source text


@dataclass
class ClaimResult:
    claim: Claim
    citation_key: str
    source: Source | None
    verdict: Verdict | None = None
    reason: str = ""
    quote: str = ""
    text_kind: str = ""           # full_text | abstract_only | none
    passages: list[Passage] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
