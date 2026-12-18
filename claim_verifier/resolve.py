"""Step 3: confirm each cited source exists and flag metadata that doesn't match.

Order of lookups:
  1. identifiers the citation gives (DOI -> Crossref, then OpenAlex; arXiv id;
     Semantic Scholar URL), checked against the cited title when there is one;
  2. otherwise (or if the identifier is dead or points elsewhere) a title
     search on Crossref, OpenAlex and Semantic Scholar, fuzzy-matched;
  3. enrichment of the match (abstract, open-access links) from the other APIs.
Plain web links are "found" when the page loads.
"""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

from .config import Config
from .http import Http
from .models import Citation, Mismatch, ResolveStatus, Source
from .sources import Record, arxiv, crossref, openalex, semantic_scholar, unpaywall

S2_URL_RE = re.compile(r"semanticscholar\.org/paper/(?:[^/]+/)?([0-9a-f]{40})", re.IGNORECASE)
NEAR_MISS = 75  # title score that is suspicious but not a match -> AMBIGUOUS


# --- text helpers -------------------------------------------------------------
def fold(text: str) -> str:
    """Lowercase, strip accents and punctuation."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def title_similarity(cited: str, found: str) -> float:
    """0-100. Tolerates word order, punctuation and a dropped subtitle."""
    a, b = fold(cited), fold(found)
    if not a or not b:
        return 0.0
    scores = [fuzz.token_sort_ratio(a, b)]
    main_a, main_b = fold(cited.split(":")[0]), fold(found.split(":")[0])
    # Subtitle dropped on one side ("BERT" vs "BERT: Pre-training of ...")
    if ":" in found and len(main_b.split()) >= 1:
        scores.append(fuzz.token_sort_ratio(a, main_b) - (0 if len(main_b.split()) >= 3 else 5))
    if ":" in cited:
        scores.append(fuzz.token_sort_ratio(main_a, b) - (0 if len(main_a.split()) >= 3 else 5))
    return float(max(scores))


def _surname_in(surname: str, full_names: list[str]) -> bool:
    s = fold(surname)
    if not s:
        return False
    for name in full_names:
        f = fold(name)
        if f == s or f.endswith(" " + s) or f.startswith(s + " ") or (len(s) > 12 and s in f):
            return True
    return False


PREPRINT_RE = re.compile(r"arxiv|biorxiv|medrxiv|ssrn|zenodo|preprint|research square|openreview",
                         re.IGNORECASE)
VENUE_ALIASES = {
    "neurips": "neural information processing systems", "nips": "neural information processing systems",
    "icml": "international conference on machine learning",
    "iclr": "international conference on learning representations",
    "cvpr": "computer vision and pattern recognition", "iccv": "international conference on computer vision",
    "eccv": "european conference on computer vision",
    "acl": "association for computational linguistics",
    "naacl": "north american chapter of the association for computational linguistics",
    "emnlp": "empirical methods in natural language processing",
    "aaai": "aaai conference on artificial intelligence", "kdd": "knowledge discovery and data mining",
    "pnas": "proceedings of the national academy of sciences", "jmlr": "journal of machine learning research",
}


def _expand_venue(v: str) -> str:
    words = fold(v).split()
    return " ".join(VENUE_ALIASES.get(w, w) for w in words)


def venue_matches(cited: str, found: str) -> bool:
    a, b = _expand_venue(cited), _expand_venue(found)
    return bool(a and b) and (fuzz.partial_ratio(a, b) >= 60 or fuzz.token_set_ratio(a, b) >= 80)


# --- resolver -----------------------------------------------------------------
class Resolver:
    def __init__(self, http: Http, cfg: Config):
        self.http = http
        if cfg.s2_api_key:
            http.host_headers["api.semanticscholar.org"] = {"x-api-key": cfg.s2_api_key}
        self.cfg = cfg
        self.email = cfg.contact_email
        self.threshold = cfg.title_threshold

    # public -------------------------------------------------------------------
    def resolve(self, c: Citation) -> Source:
        if c.key.startswith("url:") and not c.arxiv_id:
            return self._resolve_web(c)

        notes: list[str] = []
        mismatches: list[Mismatch] = []
        primary: Record | None = None
        via = ""
        failures_before = len(self.http.failures)

        # 1. identifiers
        for kind, rec, errored in self._id_lookups(c):
            if rec is None:
                notes.append(f"{kind} lookup failed (API error)" if errored else f"{kind} not found")
                continue
            if c.title and title_similarity(c.title, rec.title) < 60:
                mismatches.append(Mismatch("doi" if "doi" in kind.lower() else "id", c.doi or c.arxiv_id or kind,
                                           f"points to a different work: \"{rec.title}\""))
                continue
            primary, via = rec, f"{rec.source}:{kind.split()[0].lower()}"
            break

        # 2. title search
        score = 0.0
        if primary is None and c.title:
            primary, score, near = self._search_title(c)
            if primary is not None:
                via = f"{primary.source}:title"
            elif near is not None:
                return self._source(c, ResolveStatus.AMBIGUOUS, near, score, "title (near miss)",
                                    mismatches, notes + [f"closest title match scored {score:.0f}"])
        elif primary is not None:
            score = title_similarity(c.title, primary.title) if c.title else 100.0

        if primary is None:
            if not c.title and not (c.doi or c.arxiv_id):
                notes.append("no title or identifier to look up")
            errors = len(self.http.failures) - failures_before
            if errors:
                # Some lookups errored: absence of evidence isn't evidence of fabrication.
                notes.append(f"{errors} API request(s) failed; rerun later to confirm")
                return self._source(c, ResolveStatus.LOOKUP_FAILED, None, score, "", mismatches, notes)
            return self._source(c, ResolveStatus.NOT_FOUND, None, score, "", mismatches, notes)

        # A dead identifier on a real paper is a metadata error, not a fabrication.
        for n in notes:
            if n == "DOI not found":
                mismatches.append(Mismatch("doi", c.doi, "DOI does not resolve", "major"))
        records = [primary] + self._enrich(primary, c)
        src = self._source(c, ResolveStatus.FOUND, primary, score, via, mismatches, [])
        self._merge(src, records)
        src.mismatches += self._metadata_mismatches(c, src, records, score)
        return src

    # identifiers ----------------------------------------------------------------
    def _id_lookups(self, c: Citation):
        """Yield (kind, record_or_None, errored) for each identifier the citation has."""
        def run(fn):
            before = len(self.http.failures)
            rec = fn()
            return rec, rec is None and len(self.http.failures) > before
        if c.doi:
            yield "DOI", *run(lambda: crossref.by_doi(self.http, c.doi, self.email)
                              or openalex.by_doi(self.http, c.doi, self.email))
        if c.arxiv_id:
            yield "arXiv id", *run(lambda: arxiv.by_id(self.http, c.arxiv_id))
        # A Semantic Scholar URL is only worth a (rate-limited) call when there is no
        # title to search Crossref/OpenAlex with.
        if c.url and not c.title and (m := S2_URL_RE.search(c.url)):
            yield "Semantic Scholar id", *run(lambda: semantic_scholar.by_id(self.http, m.group(1)))

    # title search ---------------------------------------------------------------
    def _rank(self, c: Citation, rec: Record) -> tuple[float, bool]:
        """Title score, and whether it clears the bar given authors/year."""
        t = title_similarity(c.title, rec.title)
        first_ok = bool(c.authors) and _surname_in(c.authors[0], rec.authors)
        year_ok = c.year is not None and rec.year is not None and abs(c.year - rec.year) <= 1
        accepted = t >= self.threshold or (t >= 80 and first_ok and (year_ok or c.year is None))
        if c.authors and rec.authors and not any(_surname_in(s, rec.authors) for s in c.authors):
            accepted = accepted and t >= 97  # a near-identical title with zero author overlap
        # Prefer the record closest in year: re-uploads and errata share titles.
        gap = abs(c.year - rec.year) if c.year and rec.year else 0
        penalty = min(10, 2 * gap) if gap > 1 else 0
        return t + (3 if first_ok else 0) + (2 if year_ok else 0) - penalty, accepted

    def _search_title(self, c: Citation) -> tuple[Record | None, float, Record | None]:
        best: tuple[float, Record] | None = None
        near: tuple[float, Record] | None = None
        author = c.authors[0] if c.authors else ""
        searches = (
            lambda: crossref.search(self.http, c.title, author, mailto=self.email),
            lambda: openalex.search(self.http, c.title, mailto=self.email),
            lambda: [r for r in [semantic_scholar.match(self.http, c.title)] if r],
        )
        for run in searches:
            for rec in run():
                rank, accepted = self._rank(c, rec)
                if accepted and (best is None or rank > best[0]):
                    best = (rank, rec)
                elif not accepted and title_similarity(c.title, rec.title) >= NEAR_MISS:
                    if near is None or rank > near[0]:
                        near = (rank, rec)
            if best and best[0] >= 105:
                break  # exact title plus first-author and year agreement: stop querying
        if best:
            return best[1], title_similarity(c.title, best[1].title), None
        if near:
            return None, title_similarity(c.title, near[1].title), near[1]
        return None, 0.0, None

    # enrichment -----------------------------------------------------------------
    def _enrich(self, primary: Record, c: Citation) -> list[Record]:
        extra: list[Record] = []
        doi = primary.doi or c.doi
        if primary.source != "openalex" and doi:
            if rec := openalex.by_doi(self.http, doi, self.email):
                extra.append(rec)
        arxiv_id = primary.arxiv_id or c.arxiv_id or next((r.arxiv_id for r in extra if r.arxiv_id), "")
        if primary.source != "arxiv" and arxiv_id:
            if rec := arxiv.by_id(self.http, arxiv_id):
                extra.append(rec)
        elif not arxiv_id and not primary.oa_urls and not any(r.oa_urls for r in extra) and primary.title:
            # No open copy known: many CS/physics papers have an arXiv version.
            for rec in arxiv.search_title(self.http, primary.title):
                if title_similarity(primary.title, rec.title) >= self.threshold:
                    extra.append(rec)
                    break
        if doi and (urls := unpaywall.oa_urls(self.http, doi, self.email)):
            extra.append(Record(source="unpaywall", oa_urls=urls))
        return extra

    def _merge(self, src: Source, records: list[Record]) -> None:
        for r in records:
            src.doi = src.doi or r.doi
            src.arxiv_id = src.arxiv_id or r.arxiv_id
            src.openalex_id = src.openalex_id or r.openalex_id
            src.s2_id = src.s2_id or r.s2_id
            if len(r.abstract) > len(src.abstract):
                src.abstract = r.abstract
            for u in r.oa_urls:
                if u not in src.oa_urls:
                    src.oa_urls.append(u)
        if src.arxiv_id and not any("arxiv.org" in u for u in src.oa_urls):
            src.oa_urls.append(f"https://arxiv.org/pdf/{src.arxiv_id}")

    # metadata ---------------------------------------------------------------------
    def _metadata_mismatches(self, c: Citation, src: Source, records: list[Record], score: float) -> list[Mismatch]:
        out: list[Mismatch] = []
        years = {r.year for r in records if r.year}
        if c.year and years and c.year not in years:
            gap = min(abs(c.year - y) for y in years)
            found = "/".join(str(y) for y in sorted(years))
            out.append(Mismatch("year", str(c.year), found, "minor" if gap == 1 else "major"))
        if c.authors and src.authors:
            if not any(_surname_in(s, src.authors) for s in c.authors):
                out.append(Mismatch("authors", ", ".join(c.authors), ", ".join(src.authors[:4])))
            elif not _surname_in(c.authors[0], src.authors[:1]):
                sev = "minor" if _surname_in(c.authors[0], src.authors) else "major"
                out.append(Mismatch("first author", c.authors[0], src.authors[0], sev))
        # Preprint servers say nothing about where a paper was published.
        venues = [r.venue for r in records if r.venue and not PREPRINT_RE.search(r.venue)]
        if c.venue and venues and not PREPRINT_RE.search(c.venue):
            if not any(venue_matches(c.venue, v) for v in venues):
                out.append(Mismatch("venue", c.venue, venues[0], "minor"))
        if c.title and score < self.threshold and src.matched_via.endswith(("doi", "arxiv", "semantic")):
            out.append(Mismatch("title", c.title, src.title, "minor"))
        return out

    # web pages --------------------------------------------------------------------
    def _resolve_web(self, c: Citation) -> Source:
        resp = self.http.get(c.url)
        if not resp.ok:
            note = f"page returned HTTP {resp.status}" if resp.status else "page could not be fetched"
            return self._source(c, ResolveStatus.NOT_FOUND, None, 0, "web", [], [note])
        m = re.search(r"<title[^>]*>(.*?)</title>", resp.text, re.IGNORECASE | re.DOTALL)
        src = Source(citation_key=c.key, status=ResolveStatus.FOUND, url=resp.final_url or c.url,
                     title=" ".join(m.group(1).split()) if m else c.url, matched_via="web", match_score=100)
        if "pdf" in resp.content_type.lower():
            src.oa_urls.append(c.url)
        return src

    # helpers ----------------------------------------------------------------------
    @staticmethod
    def _source(c: Citation, status: ResolveStatus, rec: Record | None, score: float, via: str,
                mismatches: list[Mismatch], notes: list[str]) -> Source:
        src = Source(citation_key=c.key, status=status, match_score=round(score, 1),
                     matched_via=via, mismatches=list(mismatches), notes=list(notes))
        if rec is not None:
            src.title, src.authors, src.year, src.venue = rec.title, rec.authors, rec.year, rec.venue
            src.doi, src.arxiv_id, src.url = rec.doi, rec.arxiv_id, rec.url
            src.openalex_id, src.s2_id = rec.openalex_id, rec.s2_id
            src.abstract, src.oa_urls = rec.abstract, list(rec.oa_urls)
        return src


def resolve_all(citations: dict[str, Citation], http: Http, cfg: Config,
                keys: list[str] | None = None, progress=None) -> dict[str, Source]:
    resolver = Resolver(http, cfg)
    out = {}
    for key in keys or list(citations):
        out[key] = resolver.resolve(citations[key])
        if progress:
            progress(key, out[key])
    return out
