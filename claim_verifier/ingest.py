"""Step 1: read a .md, .txt or .pdf report and split the body from its reference list."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

REF_HEADINGS = r"references|bibliography|works cited|sources|citations|literature cited|reference list"
# A heading line: optional markdown #'s or bold, the word, optional colon.
REF_HEADING_RE = re.compile(
    rf"^\s*(?P<hashes>#{{1,6}})?\s*(?:\*\*)?\s*(?:{REF_HEADINGS})\s*(?:\*\*)?\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+\S", re.MULTILINE)


@dataclass
class Document:
    path: Path
    kind: str           # md | txt | pdf
    text: str           # full normalised text
    body: str           # everything except the reference list
    references: str     # the reference list section ('' if none found)


def _read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def pdf_to_text(data_or_path) -> str:
    """Extract text from a PDF (path or bytes) and repair line-break hyphenation."""
    import io

    from pypdf import PdfReader

    src = io.BytesIO(data_or_path) if isinstance(data_or_path, (bytes, bytearray)) else str(data_or_path)
    reader = PdfReader(src)
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # a broken page should not sink the whole document
            pages.append("")
    return clean_pdf_text("\n\n".join(pages))


def clean_pdf_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # "consoli-\ndation" -> "consolidation"
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text


def split_references(text: str) -> tuple[str, str]:
    """Return (body, references). Uses the LAST reference-style heading, so a
    'Sources' mention early in the report doesn't swallow the body."""
    matches = list(REF_HEADING_RE.finditer(text))
    if not matches:
        return text, ""
    m = matches[-1]
    body = text[: m.start()].rstrip()
    rest = text[m.end():]
    level = len(m.group("hashes") or "")
    if level:
        # stop at the next markdown heading of the same or higher level
        for h in MD_HEADING_RE.finditer(rest):
            if len(h.group(1)) <= level:
                body = body + "\n\n" + rest[h.start():]
                rest = rest[: h.start()]
                break
    return body, rest.strip()


def read_report(path: str | Path) -> Document:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        kind, text = "pdf", pdf_to_text(path)
    elif suffix in (".md", ".markdown"):
        kind, text = "md", _read_text_file(path)
    elif suffix == ".txt":
        kind, text = "txt", _read_text_file(path)
    else:
        raise ValueError(f"Unsupported report type {suffix!r}: use .md, .txt or .pdf")
    text = text.replace("\r\n", "\n")
    body, refs = split_references(text)
    return Document(path=path, kind=kind, text=text, body=body, references=refs)
