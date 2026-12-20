"""The `check` command: run the pipeline up to --stage and print what each stage found."""

from __future__ import annotations

import sys
import time
from collections import Counter

from .cache import Cache
from .config import load_config
from .extract import extract
from .ingest import read_report
from .http import Http
from .llm import LLM
from .models import ResolveStatus
from .resolve import resolve_all
from .evidence import rank
from .retrieve import Retriever


def _print_sources(citations, sources) -> None:
    _p("\n--- sources ---")
    for key in [k for k in citations if k in sources]:
        s, c = sources[key], citations[key]
        _p(f"[{key}] {s.status.value:<9} {c.title or c.raw[:60]}")
        if s.status.value in ("FOUND", "AMBIGUOUS") and s.title:
            first = s.authors[0] if s.authors else "?"
            _p(f"      found: \"{s.title}\" ({first}, {s.year}) via {s.matched_via}, title score {s.match_score:.0f}")
            text = "abstract" if s.abstract else "no abstract"
            _p(f"      {text}; {len(s.oa_urls)} open-access link(s)"
               + (f"; doi {s.doi}" if s.doi else "") + (f"; arXiv {s.arxiv_id}" if s.arxiv_id else ""))
        for m in s.mismatches:
            _p(f"      ! {m.severity} {m.field} mismatch: cited {m.cited!r}, found {m.found!r}")
        for n in s.notes:
            _p(f"      - {n}")


def _p(*a) -> None:
    print(*a, flush=True)


def _run_judge(args, cfg, t0, write: bool = False) -> int:
    """--stage judge prints every verdict in full; --stage full (the default)
    prints one line per claim and writes the Markdown and HTML reports."""
    from .pipeline import verify

    try:
        res = verify(args.report, out_dir=args.out if write else None, config=cfg,
                     use_llm=not args.no_llm, progress=None if write else (lambda m: _p(f"  {m}")))
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        _p(f"error: {e}")
        return 2
    if write:
        for c in res.claims:
            v = res.claim_verdict(c)
            text = c.text if len(c.text) < 90 else c.text[:87] + "..."
            _p(f"{c.id:>3}. {(v.value if v else 'NOT JUDGED'):<13} {text}")
        counts = Counter(res.claim_verdict(c).value if res.claim_verdict(c) else "NOT JUDGED" for c in res.claims)
        _p(f"\n{len(res.claims)} claims: " + ", ".join(f"{k} {n}" for k, n in counts.most_common()))
        _p(f"score: {res.score}% supported" if res.score is not None else "score: n/a (nothing judged)")
        for w in res.warnings:
            _p(f"warning: {w}")
        _p(f"[7/7 report] {res.md_path}\n              {res.html_path}")
        _p(f"done in {time.perf_counter() - t0:.1f}s")
        return 0
    _p("\n--- verdicts ---")
    for r in res.results:
        v = r.verdict.value if r.verdict else "NOT JUDGED"
        _p(f"\n{r.claim.id:>3}. [{r.citation_key}] {v}  ({r.text_kind or 'no text'})")
        _p(f"     claim:  {r.claim.text}")
        if r.reason:
            _p(f"     reason: {r.reason}")
        if r.quote:
            _p(f"     quote:  \"{r.quote}\"")
        for f in r.flags:
            _p(f"     flag:   {f}")
    counts = Counter(res.claim_verdict(c).value if res.claim_verdict(c) else "NOT JUDGED" for c in res.claims)
    _p(f"\n[6/7 judge] {len(res.claims)} claims: " + ", ".join(f"{k} {n}" for k, n in counts.most_common()))
    _p(f"score: {res.score}% supported" if res.score is not None else "score: n/a (nothing judged)")
    _p(f"done in {time.perf_counter() - t0:.1f}s")
    return 0


def run_check(args) -> int:
    cfg = load_config(args.config, refresh=args.refresh)
    if getattr(args, "no_second_opinion", False):
        cfg.llm_second_opinion = False
    if args.no_llm:
        cfg.extract_use_llm = "never"
    t0 = time.perf_counter()
    if args.stage in ("judge", "full"):
        return _run_judge(args, cfg, t0, write=args.stage == "full")

    try:
        doc = read_report(args.report)
    except (FileNotFoundError, ValueError) as e:
        _p(f"error: {e}")
        return 2

    _p(f"[1/7 ingest] {doc.path.name} ({doc.kind}): {len(doc.text):,} chars, "
       f"body {len(doc.body):,}, references {len(doc.references):,}")
    if args.stage == "ingest":
        _p("\n--- references section ---")
        _p(doc.references or "(no reference section found)")
        return 0

    cache = Cache(cfg.cache_path)
    llm = None
    if cfg.extract_use_llm != "never":
        candidate = LLM(cfg, cache)
        if candidate.available():
            llm = candidate
        elif cfg.extract_use_llm == "always":
            _p(f"error: LM Studio is not reachable at {cfg.llm_base_url}")
            return 2
        else:
            _p(f"  note: LM Studio not reachable at {cfg.llm_base_url}; using deterministic extraction")

    ex = extract(doc, llm=llm)
    mode = f"LLM ({llm.model})" if ex.used_llm else "deterministic"
    _p(f"[2/7 extract] {len(ex.claims)} claims, {len(ex.citations)} citations, mode: {mode}")
    for w in ex.warnings:
        _p(f"  warning: {w}")
    if args.stage == "extract":
        _p("\n--- citations ---")
        for key, c in ex.citations.items():
            ids = ", ".join(x for x in (f"doi:{c.doi}" if c.doi else "", f"arXiv:{c.arxiv_id}" if c.arxiv_id else "") if x)
            _p(f"[{key}] {', '.join(c.authors[:3]) or '?'} ({c.year or '?'}) {c.title or '(no title)'}"
               f"{'  | ' + ids if ids else ''}{'  | ' + c.url if c.url and not c.doi else ''}")
        _p("\n--- claims ---")
        for cl in ex.claims:
            _p(f"{cl.id:>3}. [{', '.join(cl.citation_keys)}] {cl.text}")
        _p(f"\ndone in {time.perf_counter() - t0:.1f}s")
        return 0

    http = Http(cache, cfg.http_timeout, cfg.http_retries, cfg.http_min_interval, cfg.refresh)
    cited = list(dict.fromkeys(k for cl in ex.claims for k in cl.citation_keys))
    t1 = time.perf_counter()
    sources = resolve_all(ex.citations, http, cfg, keys=cited,
                          progress=lambda k, s: _p(f"  [{k}] {s.status.value}"))
    found = sum(s.status == ResolveStatus.FOUND for s in sources.values())
    _p(f"[3/7 resolve] {found}/{len(sources)} sources found in {time.perf_counter() - t1:.1f}s "
       f"(cache: {cache.hits} hits, {cache.misses} misses)")
    if args.stage == "resolve":
        _print_sources(ex.citations, sources)
        _p(f"\ndone in {time.perf_counter() - t0:.1f}s")
        return 0

    retriever = Retriever(http)
    texts = {}
    t2 = time.perf_counter()
    for key in [k for k in ex.citations if k in sources]:
        texts[key] = retriever.retrieve(sources[key])
    kinds = Counter(t.kind for t in texts.values())
    _p(f"[4/7 retrieve] full text {kinds['full_text']}, abstract only {kinds['abstract_only']}, "
       f"none {kinds['none']} in {time.perf_counter() - t2:.1f}s")
    if args.stage == "retrieve":
        _p("\n--- source texts ---")
        for key, t in texts.items():
            origin = t.origin if len(t.origin) < 70 else t.origin[:67] + "..."
            _p(f"[{key}] {t.kind:<13} {len(t.text):>7,} chars  {origin}")
            for n in t.notes:
                _p(f"      - {n}")
        _p(f"\ndone in {time.perf_counter() - t0:.1f}s")
        return 0

    t3 = time.perf_counter()
    evidence = {}
    for cl in ex.claims:
        for key in cl.citation_keys:
            if texts.get(key) and texts[key].text:
                evidence[(cl.id, key)] = rank(cl.text, texts[key].text)
    _p(f"[5/7 evidence] ranked passages for {len(evidence)} claim-source pairs "
       f"in {time.perf_counter() - t3:.1f}s")
    if args.stage == "evidence":
        _p("\n--- top passage per claim and source ---")
        for cl in ex.claims:
            _p(f"\n{cl.id:>3}. {cl.text}")
            for key in cl.citation_keys:
                passages = evidence.get((cl.id, key))
                if not passages:
                    _p(f"     [{key}] (no text: {texts[key].kind})")
                    continue
                top = passages[0]
                snippet = top.text if len(top.text) < 260 else top.text[:257] + "..."
                _p(f"     [{key}] {texts[key].kind}, score {top.score:.1f}: {snippet}")
        _p(f"\ndone in {time.perf_counter() - t0:.1f}s")
        return 0

    return 1  # unreachable: every stage returns above


if __name__ == "__main__":
    sys.exit("use: python -m claim_verifier check ...")
