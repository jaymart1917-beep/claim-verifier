"""Step 8: write the verification as Markdown and as one self-contained HTML file.

Both reports have the same parts, in this order: summary score, one row per
claim, the details of each claim (reason, verbatim quote, ranked passages,
flags), the sources, and how to read the verdicts. Everything in them that
comes from the report or the papers is escaped: it is data, never markup.
"""

from __future__ import annotations

import html
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from .models import ClaimResult, ResolveStatus, Source, Verdict

ORDER = [Verdict.SUPPORTED, Verdict.PARTIAL, Verdict.UNSUPPORTED, Verdict.CONTRADICTED,
         Verdict.UNVERIFIABLE, Verdict.FABRICATED]
NOT_JUDGED = "NOT JUDGED"

MEANING = {
    "SUPPORTED": "The source says what the claim says.",
    "PARTIAL": "The source supports part of the claim; the claim is broader or adds something.",
    "UNSUPPORTED": "The source does not say this.",
    "CONTRADICTED": "The source says something different, such as another number.",
    "UNVERIFIABLE": "The source exists, but its text could not be checked.",
    "FABRICATED": "The cited source could not be found.",
    NOT_JUDGED: "Not judged: the LLM was not reachable.",
}
ICON = {"SUPPORTED": "✓", "PARTIAL": "◐", "UNSUPPORTED": "○", "CONTRADICTED": "✗",
        "UNVERIFIABLE": "?", "FABRICATED": "!", NOT_JUDGED: "–"}


def _v(verdict: Verdict | None) -> str:
    return verdict.value if verdict else NOT_JUDGED


def source_url(src: Source | None, fallback: str = "") -> str:
    """Best link to the work itself: DOI, then arXiv, then any known URL."""
    if src and src.doi:
        return f"https://doi.org/{src.doi}"
    if src and src.arxiv_id:
        return f"https://arxiv.org/abs/{src.arxiv_id}"
    if src and src.url:
        return src.url
    return fallback


def _safe_url(url: str) -> str:
    return url if re.match(r"https?://", url or "") else ""


def quote_spans(passage: str, quote: str) -> list[tuple[int, int]]:
    """Where the quote (or each piece of an elided quote) sits in a passage,
    ignoring case and whitespace differences. Empty if it isn't there."""
    spans, pos = [], 0
    for piece in re.split(r"\s*(?:\.\.\.|…)\s*", quote or ""):
        words = re.findall(r"\S+", piece)
        if len(words) < 3:
            continue
        m = re.compile(r"\s+".join(map(re.escape, words)), re.I).search(passage, pos)
        if not m:
            return []
        spans.append((m.start(), m.end()))
        pos = m.end()
    return spans


def _summary(result) -> tuple[Counter, int, int]:
    counts = Counter(_v(result.claim_verdict(c)) for c in result.claims)
    judged = sum(n for v, n in counts.items() if v != NOT_JUDGED)
    return counts, judged, len(result.claims)


def _results_for(result, claim) -> list[ClaimResult]:
    return [r for r in result.results if r.claim.id == claim.id]


def _when(result) -> str:
    return (result.generated or datetime.now()).strftime("%Y-%m-%d %H:%M")


# --- Markdown ----------------------------------------------------------------------------
def _md(text: str) -> str:
    """Report and paper text inside Markdown: no tables broken, no raw HTML."""
    return (text or "").replace("\\", "\\\\").replace("|", "\\|").replace("<", "&lt;").replace("\n", " ")


def second_opinion_note(result) -> str:
    """One line on the borderline verdicts that got a second opinion, or ""."""
    flags = [f for r in result.results for f in r.flags]
    agreed = sum(f.startswith("second opinion agreed") for f in flags)
    settled = sum(f.startswith("opinions differed") and "by 2 of 3" in f for f in flags)
    unsure = sum(f.startswith("opinions differed") and "check by hand" in f for f in flags)
    unsure += sum(f.startswith("second opinion could not quote") for f in flags)
    total = agreed + settled + unsure
    if not total:
        return ""
    parts = [f"{agreed} agreed" if agreed else "", f"{settled} settled 2 of 3" if settled else "",
             f"{unsure} unsettled: check by hand" if unsure else ""]
    return (f"{total} borderline verdict{'s' if total != 1 else ''} got a second opinion: "
            + ", ".join(x for x in parts if x) + ".")


def render_markdown(result) -> str:
    counts, judged, total = _summary(result)
    out = [f"# Claim verification: {_md(result.report_path.name)}", ""]
    score = f"**{result.score}% of judged claims supported**" if result.score is not None else "**No claims judged**"
    out += [f"{score} ({counts.get('SUPPORTED', 0)} of {judged} judged; {total} claims in total)", ""]
    out += [f"Generated {_when(result)} · judge model: {result.model or 'none'} · "
            f"claim extraction: {'LLM' if result.extraction.used_llm else 'deterministic'}", ""]
    if second_opinion_note(result):
        out += [second_opinion_note(result), ""]
    out += ["| Verdict | Claims |", "|---|---:|"]
    out += [f"| {ICON[v]} {v} | {counts[v]} |" for v in [o.value for o in ORDER] + [NOT_JUDGED] if counts.get(v)]
    out.append("")
    for w in result.warnings:
        out += [f"> **Warning:** {_md(w)}", ""]
    out += ["## Claims", "", "| # | Verdict | Claim | Sources |", "|---:|---|---|---|"]
    for c in result.claims:
        v = _v(result.claim_verdict(c))
        srcs = ", ".join(f"[{_md(r.citation_key)}] {_v(r.verdict).lower()}" for r in _results_for(result, c))
        out.append(f"| [{c.id}](#claim-{c.id}) | {ICON[v]} **{v}** | {_md(c.text)} | {srcs} |")

    out += ["", "## Details", ""]
    for c in result.claims:
        v = _v(result.claim_verdict(c))
        out += [f'<a id="claim-{c.id}"></a>', f"### {c.id}. {ICON[v]} {v}", "",
                f"**Claim:** {_md(c.text)}", "", f"**Report sentence:** {_md(c.sentence)}", ""]
        for r in _results_for(result, c):
            src, url = r.source, _safe_url(source_url(r.source))
            title = _md(src.title) if src and src.title else "(source not found)"
            year = f" ({src.year})" if src and src.year else ""
            link = f"[{title}]({url}){year}" if url else f"{title}{year}"
            kind = {"full_text": "full text", "abstract_only": "abstract only"}.get(r.text_kind, "no text")
            out += [f"- **[{_md(r.citation_key)}] {_v(r.verdict)}**: {link} · checked against: {kind}"]
            if r.reason:
                out.append(f"  - Reason: {_md(r.reason)}")
            if r.quote:
                out.append(f"  - Quote from the source: “{_md(r.quote)}”")
            for f in r.flags:
                out.append(f"  - Flag: {_md(f)}")
            if r.passages:
                out += ["", "  <details><summary>Evidence passages (ranked)</summary>", ""]
                out += [f"  {i}. {_md(p.text)}" for i, p in enumerate(r.passages, 1)]
                out += ["", "  </details>"]
            out.append("")

    out += ["## Sources", "", "| Key | Status | Found | Text | Mismatches |", "|---|---|---|---|---|"]
    for key in _cited_keys(result):
        src, txt = result.sources.get(key), result.texts.get(key)
        url = _safe_url(source_url(src))
        found = (f"[{_md(src.title)}]({url})" if url else _md(src.title)) if src and src.title else "-"
        if src and src.year:
            found += f" ({src.year})"
        mism = "; ".join(f"{m.field}: cited {_md(m.cited)}, found {_md(m.found)}" for m in (src.mismatches if src else []))
        out.append(f"| [{_md(key)}] | {src.status.value if src else '-'} | {found} | "
                   f"{(txt.kind if txt else 'none').replace('_', ' ')} | {mism or '-'} |")

    out += ["", "## How to read this", ""]
    out += [f"- **{v}**: {MEANING[v]}" for v in [o.value for o in ORDER]]
    out += ["", "The score counts a claim as supported if any of its cited sources supports it. "
            "Every quote was checked to appear verbatim in the source text. Verdicts come from a "
            "local LLM and can be wrong: read the quote and the passages before relying on one.", ""]
    return "\n".join(out)


def cited_as(c) -> str:
    """The citation as the report gave it: authors (year). Title. Links stay out."""
    if c is None:
        return ""
    authors = ", ".join(c.authors[:3]) + (" et al." if len(c.authors) > 3 else "")
    bits = [f"{authors} ({c.year})" if c.year else authors, c.title,
            f"doi:{c.doi}" if c.doi else "", f"arXiv:{c.arxiv_id}" if c.arxiv_id else ""]
    text = ". ".join(b for b in bits if b)
    return _e(text or c.raw or c.url)


def _cited_keys(result) -> list[str]:
    return list(dict.fromkeys(k for c in result.claims for k in c.citation_keys))


# --- HTML ---------------------------------------------------------------------------------
def _e(text) -> str:
    return html.escape(str(text or ""), quote=True)


def _chip(v: str, small: bool = False) -> str:
    cls = v.lower().replace(" ", "-")
    return f'<span class="chip {cls}{" sm" if small else ""}"><span aria-hidden="true">{ICON[v]}</span> {_e(v)}</span>'


PRIVATE_USE = re.compile("[\ue000-\uf8ff\ufffd]")   # PDF glyphs with no Unicode meaning


def _highlight(passage: str, quote: str) -> str:
    passage = PRIVATE_USE.sub("", passage)
    spans = quote_spans(passage, quote)
    out, pos = [], 0
    for a, b in spans:
        out += [_e(passage[pos:a]), f"<mark>{_e(passage[a:b])}</mark>"]
        pos = b
    return "".join(out) + _e(passage[pos:])


CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#59636e;--line:#d1d9e0;--card:#f6f8fa;--mark:#fff3b0;
--sup:#1a7f37;--sup-bg:#dafbe1;--par:#7d5a00;--par-bg:#fff8c5;--uns:#a0470b;--uns-bg:#fff1e5;
--con:#cf222e;--con-bg:#ffebe9;--unv:#57606a;--unv-bg:#eaeef2;--fab:#8250df;--fab-bg:#fbefff;--nj:#57606a;--nj-bg:#f6f8fa}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--line:#30363d;--card:#151b23;--mark:#5c4a00;
--sup:#56d364;--sup-bg:#12361e;--par:#e3b341;--par-bg:#3b2e05;--uns:#f0883e;--uns-bg:#3d1d04;
--con:#ff7b72;--con-bg:#430b0b;--unv:#9198a1;--unv-bg:#262c36;--fab:#d2a8ff;--fab-bg:#2e1a4a;--nj:#9198a1;--nj-bg:#151b23}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 20px 64px}h1{font-size:24px;margin:0 0 4px}h2{font-size:19px;margin:40px 0 12px;border-bottom:1px solid var(--line);padding-bottom:6px}
.meta,.muted{color:var(--muted);font-size:13px}a{color:inherit}
.summary{display:flex;gap:28px;align-items:center;flex-wrap:wrap;margin:20px 0 8px}
.score{font-size:44px;font-weight:700;line-height:1}.score small{display:block;font-size:13px;font-weight:400;color:var(--muted);margin-top:6px}
.bar{display:flex;height:14px;border-radius:7px;overflow:hidden;min-width:260px;flex:1;background:var(--card)}
.bar span{display:block;height:100%}.legend{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.chip{display:inline-flex;gap:4px;align-items:center;font-size:12px;font-weight:600;padding:2px 8px;border-radius:999px;white-space:nowrap;border:1px solid transparent}
.chip.sm{font-size:11px;padding:1px 6px}
button.chip{cursor:pointer;font-family:inherit}button.chip[aria-pressed=false]{opacity:.4}
.supported{color:var(--sup);background:var(--sup-bg)}.partial{color:var(--par);background:var(--par-bg)}.unsupported{color:var(--uns);background:var(--uns-bg)}
.contradicted{color:var(--con);background:var(--con-bg)}.unverifiable{color:var(--unv);background:var(--unv-bg)}.fabricated{color:var(--fab);background:var(--fab-bg)}.not-judged{color:var(--nj);background:var(--nj-bg)}
.b-supported{background:var(--sup)}.b-partial{background:var(--par)}.b-unsupported{background:var(--uns)}.b-contradicted{background:var(--con)}.b-unverifiable{background:var(--unv)}.b-fabricated{background:var(--fab)}.b-not-judged{background:var(--line)}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;vertical-align:top;padding:8px 10px;border-bottom:1px solid var(--line)}
th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:600}td.num,th.num{text-align:right;color:var(--muted);width:3.5em;min-width:3.5em;white-space:nowrap;overflow-wrap:normal;word-break:keep-all}
tr.row:hover{background:var(--card)}td{overflow-wrap:anywhere}.src{white-space:nowrap;margin:1px 0}.wrap{overflow-x:auto}
.claim{border:1px solid var(--line);border-left-width:4px;border-radius:8px;padding:14px 16px;margin:14px 0;scroll-margin-top:12px}
.claim.v-supported{border-left-color:var(--sup)}.claim.v-partial{border-left-color:var(--par)}.claim.v-unsupported{border-left-color:var(--uns)}.claim.v-contradicted{border-left-color:var(--con)}.claim.v-unverifiable{border-left-color:var(--unv)}.claim.v-fabricated{border-left-color:var(--fab)}.claim.v-not-judged{border-left-color:var(--line)}
.claim h3{font-size:16px;margin:0 0 6px;display:flex;gap:10px;align-items:baseline}.claim h3 .n{color:var(--muted);font-weight:500}
.sentence{color:var(--muted);font-size:13px;margin:0 0 10px}.pair{border-top:1px dashed var(--line);padding-top:10px;margin-top:10px}
.pair .head{display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}.pair p{margin:6px 0}
blockquote{margin:8px 0;padding:8px 12px;border-left:3px solid var(--line);background:var(--card);border-radius:0 6px 6px 0}
ul.flags{margin:6px 0;padding-left:18px;font-size:13px;color:var(--muted)}details{margin-top:6px}summary{cursor:pointer;font-size:13px;color:var(--muted)}
ol.passages{font-size:13px;padding-left:22px}ol.passages li{margin:6px 0}mark{background:var(--mark);color:inherit;padding:0 1px;border-radius:2px}
.warn{border:1px solid var(--par);background:var(--par-bg);color:var(--fg);padding:8px 12px;border-radius:6px;font-size:14px}
dl.how{display:grid;grid-template-columns:max-content 1fr;gap:6px 14px;font-size:14px}dl.how dd{margin:0}
@media print{button.chip{display:none}details{display:block}details>*{display:block}}
"""

JS = """
document.querySelectorAll('button[data-v]').forEach(b=>b.addEventListener('click',()=>{
  b.setAttribute('aria-pressed', b.getAttribute('aria-pressed')==='true'?'false':'true');
  const on=new Set([...document.querySelectorAll('button[data-v][aria-pressed=true]')].map(x=>x.dataset.v));
  document.querySelectorAll('[data-verdict]').forEach(el=>{el.hidden=!on.has(el.dataset.verdict)});
}));
"""


def render_html(result) -> str:
    counts, judged, total = _summary(result)
    present = [v for v in [o.value for o in ORDER] + [NOT_JUDGED] if counts.get(v)]
    score = f"{result.score}%" if result.score is not None else "–"
    bar = "".join(f'<span class="b-{v.lower().replace(" ", "-")}" style="width:{100 * counts[v] / total:.2f}%" '
                  f'title="{_e(v)}: {counts[v]}"></span>' for v in present) if total else ""
    filters = "".join(f'<button type="button" class="chip {v.lower().replace(" ", "-")}" data-v="{_e(v)}" '
                      f'aria-pressed="true" title="{_e(MEANING[v])}"><span aria-hidden="true">{ICON[v]}</span> '
                      f"{_e(v)} {counts[v]}</button>" for v in present)

    rows = []
    for c in result.claims:
        v = _v(result.claim_verdict(c))
        chips = "".join(f'<div class="src"><span class="muted">[{_e(r.citation_key)}]</span> {_chip(_v(r.verdict), True)}</div>'
                        for r in _results_for(result, c))
        rows.append(f'<tr class="row" data-verdict="{_e(v)}"><td class="num"><a href="#claim-{c.id}">{c.id}</a></td>'
                    f"<td>{_chip(v)}</td><td>{_e(c.text)}</td><td>{chips}</td></tr>")

    details = []
    for c in result.claims:
        v = _v(result.claim_verdict(c))
        pairs = []
        for r in _results_for(result, c):
            src, url = r.source, _safe_url(source_url(r.source))
            title = _e(src.title) if src and src.title else "(source not found)"
            title = f'<a href="{_e(url)}" target="_blank" rel="noopener noreferrer">{title}</a>' if url else title
            year = f" ({src.year})" if src and src.year else ""
            kind = {"full_text": "full text", "abstract_only": "abstract only"}.get(r.text_kind, "no text")
            parts = [f'<div class="head"><b>[{_e(r.citation_key)}]</b> {_chip(_v(r.verdict), True)} '
                     f'<span>{title}{year}</span> <span class="muted">· checked against {kind}</span></div>']
            if r.reason:
                parts.append(f"<p>{_e(r.reason)}</p>")
            if r.quote:
                parts.append(f'<blockquote><span class="muted">Quote from the source (verified verbatim):</span><br>'
                             f"“{_e(r.quote)}”</blockquote>")
            if r.flags:
                parts.append('<ul class="flags">' + "".join(f"<li>{_e(f)}</li>" for f in r.flags) + "</ul>")
            if r.passages:
                items = "".join(f"<li>{_highlight(p.text, r.quote)}</li>" for p in r.passages)
                parts.append(f"<details><summary>Evidence passages the judge saw ({len(r.passages)}, ranked)</summary>"
                             f'<ol class="passages">{items}</ol></details>')
            pairs.append(f'<div class="pair">{"".join(parts)}</div>')
        details.append(f'<section class="claim v-{v.lower().replace(" ", "-")}" id="claim-{c.id}" data-verdict="{_e(v)}">'
                       f'<h3><span class="n">{c.id}.</span> {_chip(v)} <span>{_e(c.text)}</span></h3>'
                       f'<p class="sentence">Report: “{_e(c.sentence)}”</p>{"".join(pairs)}</section>')

    src_rows = []
    for key in _cited_keys(result):
        src, txt = result.sources.get(key), result.texts.get(key)
        cited = result.extraction.citations.get(key)
        url = _safe_url(source_url(src))
        found = _e(src.title) if src and src.title else "–"
        if url and src and src.title:
            found = f'<a href="{_e(url)}" target="_blank" rel="noopener noreferrer">{found}</a>'
        if src and src.year:
            found += f" ({src.year})"
        status = src.status.value.replace("_", " ").lower() if src else "–"
        status_cls = "supported" if src and src.status == ResolveStatus.FOUND else \
            "fabricated" if src and src.status == ResolveStatus.NOT_FOUND else "unverifiable"
        mism = "<br>".join(f"{_e(m.severity)} {_e(m.field)}: cited {_e(m.cited)}, found {_e(m.found)}"
                           for m in (src.mismatches if src else [])) or '<span class="muted">none</span>'
        origin = _safe_url(txt.origin) if txt else ""
        kind = (txt.kind if txt else "none").replace("_", " ")
        kind = f'<a href="{_e(origin)}" target="_blank" rel="noopener noreferrer">{kind}</a>' if origin else kind
        src_rows.append(f'<tr><td class="num">[{_e(key)}]</td><td class="muted">{cited_as(cited)}</td>'
                        f'<td><span class="chip sm {status_cls}">{_e(status)}</span><br>{found}</td>'
                        f"<td>{kind}</td><td>{mism}</td></tr>")

    how = "".join(f"<dt>{_chip(v)}</dt><dd>{_e(MEANING[v])}</dd>" for v in [o.value for o in ORDER])
    warnings = "".join(f'<p class="warn">Warning: {_e(w)}</p>' for w in result.warnings)
    name = _e(result.report_path.name)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Claim verification: {name}</title><style>{CSS}</style></head>
<body><main>
<h1>Claim verification: {name}</h1>
<div class="meta">Generated {_when(result)} · judge model: {_e(result.model or "none")} · claim extraction: {"LLM" if result.extraction.used_llm else "deterministic"}</div>
{f'<div class="meta">{_e(second_opinion_note(result))}</div>' if second_opinion_note(result) else ""}
<div class="summary"><div class="score">{score}<small>of judged claims supported ({counts.get("SUPPORTED", 0)} of {judged} judged; {total} claims)</small></div>
<div style="flex:1;min-width:260px"><div class="bar" role="img" aria-label="{_e(", ".join(f"{v} {counts[v]}" for v in present))}">{bar}</div>
<div class="legend">{filters}</div><div class="muted" style="margin-top:6px">Click a verdict to hide or show those claims.</div></div></div>
{warnings}
<h2>Claims</h2>
<div class="wrap"><table><thead><tr><th class="num">#</th><th>Verdict</th><th>Claim</th><th>Sources</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<h2>Details</h2>
{"".join(details)}
<h2>Sources</h2>
<div class="wrap"><table><thead><tr><th class="num">Key</th><th>Cited as</th><th>Found</th><th>Text checked</th><th>Metadata mismatches</th></tr></thead><tbody>{"".join(src_rows)}</tbody></table></div>
<h2>How to read this</h2>
<dl class="how">{how}</dl>
<p class="muted">The score counts a claim as supported if any of its cited sources supports it. Every quote was checked to appear verbatim in the source text. Verdicts come from a local LLM and can be wrong: read the quote and the passages before relying on one.</p>
</main><script>{JS}</script></body></html>
"""


def write_reports(result, out_dir: Path) -> tuple[Path, Path]:
    """Write <report>-verification.md and .html into out_dir; return both paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = result.report_path.stem + "-verification"
    md_path, html_path = out_dir / f"{stem}.md", out_dir / f"{stem}.html"
    md_path.write_text(render_markdown(result), encoding="utf-8")
    html_path.write_text(render_html(result), encoding="utf-8")
    return md_path, html_path
