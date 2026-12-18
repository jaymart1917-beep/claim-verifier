"""Step 2: turn a report into atomic claims, each linked to the citation(s) it relies on.

Deterministic first: parse the reference list, find inline citation markers,
split cited sentences into claims. If an LLM is available, it then splits
compound sentences into atomic claims (and can only keep citations the
sentence already had).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ingest import Document
from .models import Citation, Claim

# --- identifiers ---------------------------------------------------------------
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>\]\[)(]+)", re.IGNORECASE)
ARXIV_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:\s*)"
    r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?",
    re.IGNORECASE,
)
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")
URL_RE = re.compile(r"https?://[^\s<>\"\]\)]+")
YEAR_PAREN_RE = re.compile(r"\((\d{4})[a-z]?\)")
YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
INITIALS_RE = re.compile(r"^(?:[A-Z]\.?[\s-]*)+$")
ENTRY_START_RE = re.compile(r"^\s*(?:\[(\d+)\]|(\d+)[.)])\s+")

# --- inline citation markers ---------------------------------------------------
NUM_MARKER_RE = re.compile(r"\[(\d+(?:\s*[-–—,]\s*\d+)*)\](?!\()")
PAREN_AY_RE = re.compile(r"\(([^()]*?\b(?:1[89]|20)\d{2}[a-z]?)\)")
NARRATIVE_AY_RE = re.compile(
    r"\b([A-Z][A-Za-z'\-]+)(?:\s+(?:et al\.?|and [A-Z][A-Za-z'\-]+|& [A-Z][A-Za-z'\-]+))?\s+\((\d{4})[a-z]?\)"
)
AY_PART_RE = re.compile(
    r"^\s*(?:see\s+|e\.g\.,?\s+|cf\.\s+)?([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)*)"
    r"(?:\s+et al\.?|\s+(?:and|&)\s+[A-Z][A-Za-z'\-]+)?,?\s+(\d{4})[a-z]?\s*$"
)

NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
ABBREVIATIONS = ["et al.", "e.g.", "i.e.", "Fig.", "fig.", "vs.", "Dr.", "approx.", "No.",
                 "cf.", "Eq.", "eq.", "Ref.", "Sec.", "Ch.", "Vol.", "pp.", "St.", "Mr.", "Ms."]
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])[\"”’)]?\s+(?=[A-Z0-9\[(\"“*])")


@dataclass
class Extraction:
    citations: dict[str, Citation]
    claims: list[Claim]
    warnings: list[str] = field(default_factory=list)
    used_llm: bool = False


# =============================================================================
# Reference list
# =============================================================================
def _clean_doi(doi: str) -> str:
    return doi.rstrip(".,;:").lower()


def _surnames(author_part: str) -> list[str]:
    """'Ashish Vaswani, Noam Shazeer et al.' or 'He, K., Zhang, X.' -> surnames."""
    s = re.sub(r"\bet al\.?", "", author_part)
    s = re.sub(r"\s+(?:and|&)\s+", ", ", s)
    out = []
    for piece in (p.strip(" .") for p in s.split(",")):
        if not piece or INITIALS_RE.match(piece + "."):
            continue  # bare initials belong to the previous surname
        words = piece.split()
        if len(words) >= 3 and all(w[:1].isupper() for w in words) and not any("." in w for w in words):
            out.append(piece)  # likely an organisation: "Open Science Collaboration"
            continue
        # "Kaiming He" -> He ; "He" -> He ; "J. P. A. Ioannidis" -> Ioannidis
        names = [w for w in words if not INITIALS_RE.match(w)]
        if names:
            out.append(names[-1])
    return out


def _split_entries(refs_text: str) -> list[tuple[str, str]]:
    """Split a reference section into (key, entry_text), joining wrapped lines."""
    entries: list[tuple[str, list[str]]] = []
    numbered = any(ENTRY_START_RE.match(line) for line in refs_text.splitlines())
    for line in refs_text.splitlines():
        if not line.strip():
            if not numbered and entries and entries[-1][1]:
                entries.append(("", []))
            continue
        m = ENTRY_START_RE.match(line) if numbered else None
        if m:
            entries.append((m.group(1) or m.group(2), [line[m.end():].strip()]))
        elif numbered and entries:
            entries[-1][1].append(line.strip())
        elif not numbered:
            # unnumbered bibliography: one entry per line or per blank-separated block
            if entries and entries[-1][1] and not line[:1].isspace() and _looks_like_new_entry(line):
                entries.append(("", [line.strip()]))
            elif entries:
                entries[-1][1].append(line.strip())
            else:
                entries.append(("", [line.strip()]))
    out, n = [], 0
    for key, lines in entries:
        if not lines:
            continue
        n += 1
        out.append((key or f"R{n}", " ".join(lines)))
    return out


def _looks_like_new_entry(line: str) -> bool:
    return bool(re.match(r"^\s*[-*•]?\s*[A-Z][A-Za-z'\-]+,", line)) or line.lstrip().startswith(("-", "*", "•"))


def parse_reference(key: str, entry: str) -> Citation:
    c = Citation(key=key, raw=entry)
    entry_wo_links = MD_LINK_RE.sub(lambda m: f" {m.group(2)} ", entry)

    if m := DOI_RE.search(entry_wo_links):
        c.doi = _clean_doi(m.group(1))
    if m := ARXIV_RE.search(entry_wo_links):
        c.arxiv_id = m.group(1)
    links = [u for _, u in MD_LINK_RE.findall(entry)] or URL_RE.findall(entry)
    if links:
        c.url = links[0].rstrip(".,;")

    ym = YEAR_PAREN_RE.search(entry) or YEAR_RE.search(entry)
    if ym:
        c.year = int(ym.group(1))

    # Title: *italics*, _italics_, "quoted" or “quoted”
    tm = (re.search(r"(?<!\*)\*(?!\*)([^*]+?)\*(?!\*)", entry)
          or re.search(r"(?<![\w])_([^_]+?)_(?![\w])", entry)
          or re.search(r"[\"“]([^\"”]{8,}?)[\"”]", entry))
    if tm:
        c.title = tm.group(1).strip().rstrip(".")
        after = entry[tm.end():]
    elif ym:
        # "Authors (2005). Title. Venue." -> take the sentence after the year
        after_year = entry[ym.end():].lstrip(" .)")
        parts = re.split(r"\.\s+", after_year, maxsplit=1)
        c.title = parts[0].strip()
        after = parts[1] if len(parts) > 1 else ""
    else:
        after = ""

    if after:
        venue = re.split(r"\s*(?:Citations:|\[|https?://|doi:|arXiv:)", after.lstrip(" .\"”"), maxsplit=1)[0]
        c.venue = venue.strip(" .,")

    author_part = entry[: ym.start()] if ym else entry[: tm.start()] if tm else ""
    c.authors = _surnames(author_part)
    return c


def parse_references(refs_text: str) -> dict[str, Citation]:
    return {key: parse_reference(key, text) for key, text in _split_entries(refs_text)}


# =============================================================================
# Inline citations
# =============================================================================
def _expand_numbers(spec: str) -> list[str]:
    out: list[str] = []
    for part in re.split(r"\s*,\s*", spec):
        rng = re.split(r"\s*[-–—]\s*", part)
        if len(rng) == 2 and rng[0].isdigit() and rng[1].isdigit() and int(rng[1]) - int(rng[0]) < 50:
            out += [str(i) for i in range(int(rng[0]), int(rng[1]) + 1)]
        elif part.strip().isdigit():
            out.append(part.strip())
    return out


def _match_author_year(surname: str, year: int, refs: dict[str, Citation]) -> str | None:
    s = surname.casefold()
    hits = [k for k, c in refs.items() if c.authors and c.authors[0].casefold().endswith(s.split()[-1])]
    exact = [k for k in hits if refs[k].year == year]
    if exact:
        return exact[0]
    return hits[0] if len(hits) == 1 else None


@dataclass
class Marker:
    start: int
    end: int
    keys: list[str]


def find_markers(text: str, refs: dict[str, Citation], extra: dict[str, Citation]) -> list[Marker]:
    """Find citation markers in `text`. Unknown author-year/DOI/URL citations are
    added to `extra` so the resolver can still look them up."""
    markers: list[Marker] = []

    for m in NUM_MARKER_RE.finditer(text):
        keys = _expand_numbers(m.group(1))
        if keys:
            markers.append(Marker(m.start(), m.end(), keys))

    def ay_key(surname: str, year: int) -> str:
        k = _match_author_year(surname, year, refs)
        if k:
            return k
        k = f"ay:{surname}{year}"
        extra.setdefault(k, Citation(key=k, raw=f"{surname} ({year})", authors=[surname], year=year))
        return k

    taken = [(mk.start, mk.end) for mk in markers]
    for m in PAREN_AY_RE.finditer(text):
        keys = []
        for part in m.group(1).split(";"):
            if pm := AY_PART_RE.match(part):
                keys.append(ay_key(pm.group(1), int(pm.group(2))))
        if keys:
            markers.append(Marker(m.start(), m.end(), keys))
            taken.append((m.start(), m.end()))
    for m in NARRATIVE_AY_RE.finditer(text):
        if any(a <= m.start() < b for a, b in taken):
            continue
        k = ay_key(m.group(1), int(m.group(2)))
        # Narrative citations stay in the claim text ("Ioannidis (2005) argues..."),
        # so only the "(2005)" part is a marker.
        paren = text.index("(", m.start())
        markers.append(Marker(paren, m.end(), [k]))

    for m in MD_LINK_RE.finditer(text):
        label, url = m.groups()
        key = _link_key(url, extra)
        markers.append(Marker(m.start(), m.end(), [key]))
        markers[-1].label = label  # type: ignore[attr-defined]
    covered = [(mk.start, mk.end) for mk in markers]
    for m in DOI_RE.finditer(text):
        if any(a <= m.start() < b for a, b in covered):
            continue
        start = text.rfind("doi:", max(0, m.start() - 5), m.start())
        start = start if start != -1 else m.start()
        url_start = text.rfind("https://", max(0, m.start() - 20), m.start())
        if url_start != -1 and "doi.org" in text[url_start:m.start()]:
            start = url_start
        markers.append(Marker(start, m.end(), [_link_key(f"https://doi.org/{m.group(1)}", extra)]))
        covered.append((start, m.end()))
    for m in URL_RE.finditer(text):
        if any(a <= m.start() < b for a, b in covered):
            continue
        markers.append(Marker(m.start(), m.end(), [_link_key(m.group(0).rstrip(".,;"), extra)]))

    markers.sort(key=lambda mk: mk.start)
    return markers


def _link_key(url: str, extra: dict[str, Citation]) -> str:
    if m := DOI_RE.search(url):
        doi = _clean_doi(m.group(1))
        k = f"doi:{doi}"
        extra.setdefault(k, Citation(key=k, raw=url, doi=doi, url=url))
        return k
    k = f"url:{url}"
    c = Citation(key=k, raw=url, url=url)
    if m := ARXIV_RE.search(url):
        c.arxiv_id = m.group(1)
    extra.setdefault(k, c)
    return k


# =============================================================================
# Sentences -> claims
# =============================================================================
def _protect(text: str) -> str:
    for abbr in ABBREVIATIONS:
        text = text.replace(abbr, abbr.replace(".", "\x00"))
    return re.sub(r"(\d)\.(\d)", "\\1\x00\\2", text)


def split_sentences(paragraph: str) -> list[str]:
    parts = SENT_SPLIT_RE.split(_protect(paragraph))
    sents = [p.replace("\x00", ".").strip() for p in parts if p.strip()]
    # A "sentence" that is only citation markers ("... text. [3]") belongs to the previous one.
    # "A fact. [4] Next one." also: leading markers followed by a capitalised word
    # close the previous sentence. ("[1] introduced X" keeps its subject marker.)
    merged: list[str] = []
    lead = re.compile(r"^((?:\[[\d,\s\-–—]+\]\s*)+)(?:\.\s*)?(?=$|[A-Z\"“])")
    for s in sents:
        m = lead.match(s)
        if merged and m:
            merged[-1] += " " + m.group(1).strip()
            s = s[m.end():].strip()
        if s:
            merged.append(s)
    return merged


def _units(body: str):
    """Yield (section, text_unit): paragraphs, with each bullet item its own unit."""
    section, buf = "", []
    for line in body.splitlines():
        stripped = line.strip()
        heading = re.match(r"^#{1,6}\s+(.*)", stripped)
        if heading or not stripped:
            if buf:
                yield section, " ".join(buf)
                buf = []
            if heading:
                section = heading.group(1).strip()
            continue
        if re.match(r"^([-*•]|\d+[.)])\s+", stripped):
            if buf:
                yield section, " ".join(buf)
            buf = [re.sub(r"^([-*•]|\d+[.)])\s+", "", stripped)]
        else:
            buf.append(stripped)
    if buf:
        yield section, " ".join(buf)


def _clean_claim(text: str) -> str:
    text = re.sub(r"\*\*|__", "", text)
    text = re.sub(r"(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)", "", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip(" ,;:")
    text = re.sub(r"^(?:and|but|while|whereas|which)\s+", "", text, flags=re.IGNORECASE)
    if text and text[-1] not in ".!?":
        text += "."
    return text[:1].upper() + text[1:]


def _strip_markers(sentence: str, markers: list[Marker]) -> str:
    out, pos = [], 0
    for mk in markers:
        if getattr(mk, "label", None) is not None:  # keep link text, drop URL
            out.append(sentence[pos:mk.start] + mk.label)  # type: ignore[attr-defined]
        else:
            out.append(sentence[pos:mk.start])
        pos = mk.end
    out.append(sentence[pos:])
    return "".join(out)


def _with_key_markers(sentence: str, markers: list[Marker]) -> str:
    """Rewrite every marker as [key, key] so the LLM sees the ids it must return."""
    out, pos = [], 0
    for mk in markers:
        label = getattr(mk, "label", None)
        out.append(sentence[pos:mk.start] + (f"{label} " if label else "") + f"[{', '.join(mk.keys)}]")
        pos = mk.end
    out.append(sentence[pos:])
    return "".join(out)


def deterministic_claims(sentence: str, markers: list[Marker]) -> list[tuple[str, list[str]]]:
    """One claim per citation group. If markers sit at several places in the
    sentence, split it into the clauses that end at each marker group."""
    if not markers:
        return []
    groups: list[list[Marker]] = [[markers[0]]]
    for mk in markers[1:]:
        gap = sentence[groups[-1][-1].end:mk.start]
        if gap.strip(" ,;") == "":
            groups[-1].append(mk)
        else:
            groups.append([mk])
    tail = sentence[groups[-1][-1].end:].strip(" .!?;:")
    keys_of = lambda g: list(dict.fromkeys(k for mk in g for k in mk.keys))

    # "**[1]** introduced X": the citation is the subject, so name it in the claim.
    if sentence[: markers[0].start].strip(" *_") == "" and getattr(markers[0], "label", None) is None:
        rest = sentence[groups[0][-1].end:]
        shifted = [Marker(mk.start - groups[0][-1].end, mk.end - groups[0][-1].end, mk.keys)
                   for g in groups[1:] for mk in g]
        text = _clean_claim("The cited work " + _strip_markers(rest, shifted).lstrip(" *_"))
        return [(text, list(dict.fromkeys(k for g in groups for k in keys_of(g))))]

    if len(groups) == 1 or all(getattr(mk, "label", None) is not None for mk in markers):
        all_keys = list(dict.fromkeys(k for g in groups for k in keys_of(g)))
        return [(_clean_claim(_strip_markers(sentence, markers)), all_keys)]

    claims, pos = [], 0
    for i, g in enumerate(groups):
        end = g[-1].end
        if i == len(groups) - 1 and tail:
            end = len(sentence)
        segment = sentence[pos:end]
        seg_markers = [Marker(mk.start - pos, mk.end - pos, mk.keys) for mk in g]
        for src, dst in zip(g, seg_markers):
            if getattr(src, "label", None) is not None:
                dst.label = src.label  # type: ignore[attr-defined]
        text = _clean_claim(_strip_markers(segment, seg_markers))
        if len(text.split()) >= 3:
            claims.append((text, keys_of(g)))
        pos = g[-1].end
    return claims or [(_clean_claim(_strip_markers(sentence, markers)), keys_of(groups[0]))]


# =============================================================================
# LLM atomisation (optional)
# =============================================================================
ATOMIZE_SYSTEM = """You split sentences from research reports into atomic factual claims.
Rules:
- Each claim must be one checkable statement that stands on its own (resolve pronouns).
- Keep numbers, units, comparisons and hedges exactly as written. Do not add facts.
- Attach to each claim only the citation ids (from the given list) that support that part.
- Skip parts that are opinions or report structure, not factual claims about sources.
- If the sentence is already atomic, return it as a single claim."""

ATOMIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "citations"],
            },
        }
    },
    "required": ["claims"],
}


def _strip_llm_markers(text: str) -> str:
    """LLMs sometimes copy citation markers into the claim. A leading marker is
    the subject ("[1] introduced X"), so name it; others are just removed."""
    text = text.strip()
    text = re.sub(r"^(?:\*\*)?\[[\w:.,\s/-]+\](?:\*\*)?\s+(?=[a-z])", "The cited work ", text)
    text = re.sub(r"\s*(?:\*\*)?\[\d+(?:\s*[,–-]\s*\d+)*\](?:\*\*)?", "", text)
    return text.strip()


def llm_atomize(llm, sentence: str, keys: list[str], context: str = "") -> list[tuple[str, list[str]]] | None:
    """Ask the LLM to split one sentence. Returns None if the answer is unusable."""
    user = (f"Section: {context or '(none)'}\n"
            f"Sentence: {sentence}\n"
            f"Citation ids in this sentence: {', '.join(keys)}\n"
            "Return JSON: {\"claims\": [{\"text\": ..., \"citations\": [ids]}]}")
    try:
        data = llm.chat_json(ATOMIZE_SYSTEM, user, ATOMIZE_SCHEMA, name="atomic_claims")
    except Exception:
        return None
    out = []
    for item in (data or {}).get("claims", []):
        text = _strip_llm_markers(str(item.get("text", "")))
        cites = [str(c).strip("[] ") for c in item.get("citations", [])]
        cites = [c for c in cites if c in keys]  # the LLM may not invent citations
        if text and cites:
            out.append((_clean_claim(text), list(dict.fromkeys(cites))))
    covered = {k for _, ks in out for k in ks}
    if not out or covered != set(keys):
        return None
    # Every number in a claim must come from the sentence: the LLM may not alter figures.
    allowed = set(NUMBER_RE.findall(NUM_MARKER_RE.sub(" ", sentence)))
    if any(n not in allowed for text, _ in out for n in NUMBER_RE.findall(text)):
        return None
    return out


# =============================================================================
# Entry point
# =============================================================================
def extract(doc: Document, llm=None) -> Extraction:
    refs = parse_references(doc.references)
    extra: dict[str, Citation] = {}
    claims: list[Claim] = []
    warnings: list[str] = []
    used_llm = False

    for section, unit in _units(doc.body):
        for sentence in split_sentences(unit):
            markers = find_markers(sentence, refs, extra)
            if not markers:
                continue
            keys = list(dict.fromkeys(k for mk in markers for k in mk.keys))
            pieces = None
            if llm is not None:
                # The LLM sees the raw sentence, markers included, so it can tell
                # which citation backs which clause.
                pieces = llm_atomize(llm, _with_key_markers(sentence, markers), keys, section)
                used_llm = used_llm or pieces is not None
            if pieces is None:
                pieces = deterministic_claims(sentence, markers)
            for text, cites in pieces:
                claims.append(Claim(id=len(claims) + 1, text=text, sentence=_clean_claim(_with_key_markers(sentence, markers)),
                                    citation_keys=cites, section=section))

    cited = {k for c in claims for k in c.citation_keys}
    for k in sorted(cited - refs.keys() - extra.keys(), key=lambda s: (len(s), s)):
        warnings.append(f"[{k}] is cited in the text but has no reference entry")
        extra[k] = Citation(key=k, raw=f"[{k}] (missing from reference list)")
    for k in sorted(refs.keys() - cited, key=lambda s: (len(s), s)):
        warnings.append(f"reference [{k}] is listed but never cited")

    return Extraction(citations={**refs, **extra}, claims=claims, warnings=warnings, used_llm=used_llm)
