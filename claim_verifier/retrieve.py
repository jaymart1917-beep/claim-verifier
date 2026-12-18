"""Step 4: get the text of a resolved source.

Legally open full text only: the arXiv PDF, open-access copies listed by
OpenAlex / Unpaywall / Semantic Scholar, or the cited web page. If none
yields a usable document, fall back to the abstract and say so.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from .http import Http
from .ingest import clean_pdf_text, split_references
from .models import ResolveStatus, Source
from .verbatim import contains

MIN_FULL_TEXT = 4000      # chars; shorter "papers" are landing pages or paywall stubs
MIN_WEB_TEXT = 300        # web pages cited directly can be short
MAX_CANDIDATES = 5        # URLs tried per source
MAX_PDF_BYTES = 40_000_000
EXTRACT_VERSION = 3       # bump when text cleaning changes, to invalidate cached texts


@dataclass
class SourceText:
    kind: str                         # full_text | abstract_only | none
    text: str = ""
    origin: str = ""                  # URL the text came from, or "abstract"
    notes: list[str] = field(default_factory=list)


def _fold(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _is_pdf(body: bytes, content_type: str) -> bool:
    return body[:5] == b"%PDF-" or "pdf" in (content_type or "").lower()


def _looks_like_pdf_url(url: str) -> bool:
    u = url.lower()
    return u.endswith(".pdf") or "/pdf/" in u or "arxiv.org/pdf" in u or "type=printable" in u


def candidate_urls(src: Source) -> list[str]:
    """arXiv first (stable and always open), then PDFs, then landing pages."""
    urls: list[str] = []
    if src.arxiv_id:
        urls.append(f"https://arxiv.org/pdf/{src.arxiv_id}")
    pdfs = [u for u in src.oa_urls if _looks_like_pdf_url(u)]
    pages = [u for u in src.oa_urls if not _looks_like_pdf_url(u)]
    urls += pdfs + pages
    if src.matched_via == "web" and src.url:
        urls.append(src.url)
    out: list[str] = []
    for u in urls:
        key = u.replace("http://", "https://").rstrip("/")
        if key not in {x.replace("http://", "https://").rstrip("/") for x in out}:
            out.append(u)
    return out[:MAX_CANDIDATES]


def normalise_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\u00ad", "")  # soft hyphens
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_bibliography(text: str) -> str:
    """Drop the paper's own reference list so it can't be ranked as evidence."""
    body, refs = split_references(text)
    return body if refs and len(body) >= 0.4 * len(text) else text


def matches_title(text: str, title: str) -> bool:
    """Is this document the paper we resolved? Look for the title near the top."""
    if not title:
        return True
    head = _fold(text[:6000])
    t = _fold(title)
    return bool(t) and fuzz.partial_ratio(t, head) >= 85


class Retriever:
    def __init__(self, http: Http):
        self.http = http

    def extract_text(self, url: str, body: bytes, content_type: str) -> str:
        """PDF or HTML bytes -> plain text, cached by content hash."""
        key = hashlib.sha256(f"v{EXTRACT_VERSION}|{url}".encode() + hashlib.sha256(body).digest()).hexdigest()
        hit = self.http.cache.get_kv("doc_text", key)
        if hit is not None:
            return json.loads(hit)
        if _is_pdf(body, content_type):
            from .ingest import pdf_to_text
            try:
                text = pdf_to_text(body)
            except Exception:
                text = ""
        else:
            import warnings
            with warnings.catch_warnings():  # urllib3 warns about optional SOCKS support on import
                warnings.simplefilter("ignore")
                import trafilatura
            text = trafilatura.extract(body.decode("utf-8", errors="replace"), url=url,
                                       favor_recall=True, include_comments=False) or ""
        text = normalise_text(clean_pdf_text(text))
        self.http.cache.put_kv("doc_text", key, json.dumps(text))
        return text

    @staticmethod
    def _html_title_matches(body: bytes, content_type: str, title: str) -> bool:
        """trafilatura drops an article's title from the body text, so for HTML
        also check <title>, <h1> and the citation_title meta tag."""
        if _is_pdf(body, content_type):
            return False
        html = body[:200_000].decode("utf-8", errors="replace")
        heads = re.findall(r"<title[^>]*>(.*?)</title>|<h1[^>]*>(.*?)</h1>"
                           r"|<meta[^>]+name=[\"']citation_title[\"'][^>]+content=[\"']([^\"']+)",
                           html, re.IGNORECASE | re.DOTALL)
        text = " ".join(re.sub(r"<[^>]+>", " ", part) for group in heads for part in group if part)
        return matches_title(text, title)

    def retrieve(self, src: Source) -> SourceText:
        if src.status != ResolveStatus.FOUND:
            return SourceText("none", notes=["source not found"])

        is_web = src.matched_via == "web"
        notes: list[str] = []
        for url in candidate_urls(src):
            resp = self.http.get(url)
            host = re.sub(r"^https?://(www\.)?", "", url).split("/")[0]
            if not resp.ok:
                notes.append(f"{host}: HTTP {resp.status or 'error'}")
                continue
            if len(resp.body) > MAX_PDF_BYTES:
                notes.append(f"{host}: file too large")
                continue
            text = self.extract_text(resp.final_url or url, resp.body, resp.content_type)
            minimum = MIN_WEB_TEXT if is_web else max(MIN_FULL_TEXT, int(1.5 * len(src.abstract)))
            if len(text) < minimum:
                notes.append(f"{host}: only {len(text):,} chars (landing page or paywall)")
                continue
            if not is_web and not (matches_title(text, src.title)
                                   or self._html_title_matches(resp.body, resp.content_type, src.title)):
                notes.append(f"{host}: document doesn't match the title")
                continue
            if not is_web:
                text = strip_bibliography(text)
                # Accepted manuscripts and some PDFs lack the published abstract,
                # which often states the headline numbers: put it first.
                if src.abstract and not contains(text, src.abstract):
                    text = f"Abstract: {normalise_text(src.abstract)}\n\n{text}"
            return SourceText("full_text", text, resp.final_url or url, notes)

        if src.abstract:
            return SourceText("abstract_only", normalise_text(src.abstract), "abstract",
                              notes or ["no open-access copy listed"])
        return SourceText("none", notes=notes or ["no open-access copy and no abstract"])
