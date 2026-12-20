"""Run the labelled eval set and print accuracy per verdict type.

    python tests/eval/run_eval.py --stage resolve   # existence + metadata flags (steps 1-3)
    python tests/eval/run_eval.py --stage evidence  # is the labelled passage in the BM25 top 3?
    python tests/eval/run_eval.py --stage full      # final verdicts (needs steps 4-6)

Each case in cases.jsonl is one claim plus the citation it was attributed to,
with the verdict a careful human gives after reading the source.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from claim_verifier.cache import Cache
from claim_verifier.config import load_config
from claim_verifier.http import Http
from claim_verifier.models import Citation, ResolveStatus
from claim_verifier.resolve import Resolver
from claim_verifier.retrieve import Retriever

HERE = Path(__file__).resolve().parent
VERDICTS = ["SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED", "FABRICATED", "UNVERIFIABLE"]


def load_cases(path: Path) -> list[dict]:
    cases = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip() and not line.lstrip().startswith("//"):
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError as e:
                sys.exit(f"{path.name}:{n}: bad JSON ({e})")
    return cases


def citation_of(case: dict) -> Citation:
    return Citation(key=case["id"], **case["citation"])


# --- resolve stage -----------------------------------------------------------------
RESOLVE_LABEL = {ResolveStatus.FOUND: "EXISTS", ResolveStatus.NOT_FOUND: "FABRICATED",
                 ResolveStatus.AMBIGUOUS: "AMBIGUOUS", ResolveStatus.LOOKUP_FAILED: "LOOKUP_FAILED"}


def run_resolve(cases: list[dict], resolver: Resolver) -> list[dict]:
    rows = []
    for case in cases:
        src = resolver.resolve(citation_of(case))
        expected = "FABRICATED" if case["expected"] == "FABRICATED" else "EXISTS"
        flags = sorted({m.field for m in src.mismatches})
        rows.append({
            "id": case["id"], "category": case["category"], "verdict_type": case["expected"],
            "expected": expected, "predicted": RESOLVE_LABEL[src.status],
            "expected_flags": sorted(case.get("expected_flags", [])), "flags": flags,
            "detail": src.title if src.status == ResolveStatus.FOUND else "; ".join(src.notes),
        })
    return rows


def report_resolve(rows: list[dict]) -> float:
    print(f"\n{'id':<4} {'category':<22} {'expected':<11} {'predicted':<13} {'flags':<16} ok")
    for r in rows:
        ok = r["expected"] == r["predicted"] and r["expected_flags"] == r["flags"]
        print(f"{r['id']:<4} {r['category']:<22} {r['expected']:<11} {r['predicted']:<13} "
              f"{','.join(r['flags']) or '-':<16} {'yes' if ok else 'NO'}")

    print("\nExistence accuracy by expected verdict type")
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["verdict_type"]].append(r["expected"] == r["predicted"])
    for vt in VERDICTS:
        if vt in by_type:
            hits = by_type[vt]
            print(f"  {vt:<13} {sum(hits)}/{len(hits)}  {100 * sum(hits) / len(hits):5.1f}%")
    correct = sum(r["expected"] == r["predicted"] for r in rows)
    print(f"  {'overall':<13} {correct}/{len(rows)}  {100 * correct / len(rows):5.1f}%")

    real = [r for r in rows if r["expected"] == "EXISTS"]
    flagged_ok = sum(r["expected_flags"] == r["flags"] for r in real)
    false_flags = [r["id"] for r in real if r["flags"] and not r["expected_flags"]]
    missed = [r["id"] for r in real if r["expected_flags"] and r["expected_flags"] != r["flags"]]
    print(f"\nMetadata flags on real sources: {flagged_ok}/{len(real)} exactly right"
          f"{'; false flags: ' + ', '.join(false_flags) if false_flags else ''}"
          f"{'; missed: ' + ', '.join(missed) if missed else ''}")
    return correct / len(rows)


# --- evidence stage ----------------------------------------------------------------
def run_evidence(cases: list[dict], resolver: Resolver, retriever: Retriever) -> list[dict]:
    from claim_verifier.evidence import rank
    from claim_verifier.verbatim import contains

    rows = []
    for case in cases:
        if not case.get("evidence"):
            continue
        text = retriever.retrieve(resolver.resolve(citation_of(case)))
        passages = rank(case["claim"], text.text)
        hit = next((i + 1 for i, p in enumerate(passages) if contains(p.text, case["evidence"])), None)
        rows.append({"id": case["id"], "category": case["category"], "text_kind": text.kind,
                     "in_text": contains(text.text, case["evidence"]), "rank": hit,
                     "top": passages[0].text if passages else ""})
    return rows


def report_evidence(rows: list[dict]) -> float:
    print(f"\n{'id':<4} {'category':<22} {'text':<14} {'in text':<8} {'rank in top 3'}")
    for r in rows:
        print(f"{r['id']:<4} {r['category']:<22} {r['text_kind']:<14} {'yes' if r['in_text'] else 'NO':<8} "
              f"{r['rank'] or 'MISS'}")
        if not r["rank"]:
            print(f"     top passage: {r['top'][:160]}...")
    hits = sum(bool(r["rank"]) for r in rows)
    first = sum(r["rank"] == 1 for r in rows)
    print(f"\nEvidence recall@3: {hits}/{len(rows)}  ({100 * hits / len(rows):.0f}%);  "
          f"ranked first: {first}/{len(rows)}")
    return hits / len(rows)


# --- full stage --------------------------------------------------------------------
def run_full(cases: list[dict], cfg) -> list[dict]:
    from claim_verifier.pipeline import Context, check_claim

    ctx = Context(cfg)
    if ctx.llm is None:
        sys.exit(f"--stage full needs LM Studio running at {cfg.llm_base_url}")
    print(f"judge model: {ctx.llm.model}")
    rows = []
    for case in cases:
        sentence = case.get("sentence")
        if sentence:
            sentence = sentence.replace("[1]", f"[{case['id']}]")  # same id the judge is told
        result = check_claim(case["claim"], citation_of(case), ctx, sentence=sentence)
        rows.append({"id": case["id"], "category": case["category"], "expected": case["expected"],
                     "predicted": result.verdict.value if result.verdict else "NONE",
                     "reason": result.reason, "quote": result.quote, "flags": result.flags})
        print(f"  {case['id']}: {rows[-1]['predicted']}", flush=True)
    return rows


def report_full(rows: list[dict]) -> float:
    print(f"\n{'id':<4} {'category':<22} {'expected':<13} {'predicted':<13} ok")
    for r in rows:
        ok = r["expected"] == r["predicted"]
        print(f"{r['id']:<4} {r['category']:<22} {r['expected']:<13} {r['predicted']:<13} {'yes' if ok else 'NO'}")
        if not ok:
            print(f"     reason: {r['reason'][:220]}")
            if r["quote"]:
                print(f"     quote:  {r['quote'][:220]}")
        for f in r["flags"]:
            print(f"     flag:   {f[:160]}")
    retried = sum(any("quote rejected" in f for f in r["flags"]) for r in rows)
    failed = sum(any("quote not found verbatim" in f for f in r["flags"]) for r in rows)
    print(f"\nQuote check: {retried} retried, {failed} downgraded to UNVERIFIABLE")
    print("\nAccuracy by verdict type")
    for vt in VERDICTS:
        sub = [r for r in rows if r["expected"] == vt]
        if sub:
            hits = sum(r["expected"] == r["predicted"] for r in sub)
            print(f"  {vt:<13} {hits}/{len(sub)}  {100 * hits / len(sub):5.1f}%")
    correct = sum(r["expected"] == r["predicted"] for r in rows)
    print(f"  {'overall':<13} {correct}/{len(rows)}  {100 * correct / len(rows):5.1f}%")

    labels = [v for v in VERDICTS if any(r["expected"] == v or r["predicted"] == v for r in rows)]
    counts = Counter((r["expected"], r["predicted"]) for r in rows)
    short = {v: v[:5] for v in labels}
    print("\nConfusion matrix (rows = expected, columns = predicted)")
    print(" " * 14 + " ".join(f"{short[v]:>6}" for v in labels))
    for e in labels:
        print(f"  {e:<12}" + " ".join(f"{counts[(e, p)] or '.':>6}" for p in labels))
    return correct / len(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["resolve", "evidence", "full"], default="full")
    ap.add_argument("--cases", default=str(HERE / "cases.jsonl"),
                    help="cases file (cases.jsonl; heldout.jsonl was held out until its first run, see its header)")
    ap.add_argument("--refresh", action="store_true", help="ignore the cache")
    ap.add_argument("--config", help="use another config file (config.local.toml next to it is merged too)")
    ap.add_argument("--json", help="also write per-case results to this file")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):    # Windows pipes default to cp1252; papers have β, ×, ≥
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_config(args.config, refresh=args.refresh)
    cases = load_cases(Path(args.cases))
    print(f"{len(cases)} cases from {Path(args.cases).name}, stage: {args.stage}")
    t0 = time.perf_counter()
    if args.stage == "resolve":
        cache = Cache(cfg.cache_path)
        http = Http(cache, cfg.http_timeout, cfg.http_retries, cfg.http_min_interval, cfg.refresh)
        rows = run_resolve(cases, Resolver(http, cfg))
        report_resolve(rows)
    elif args.stage == "evidence":
        cache = Cache(cfg.cache_path)
        http = Http(cache, cfg.http_timeout, cfg.http_retries, cfg.http_min_interval, cfg.refresh)
        rows = run_evidence(cases, Resolver(http, cfg), Retriever(http))
        report_evidence(rows)
    else:
        rows = run_full(cases, cfg)
        report_full(rows)
    print(f"\n{time.perf_counter() - t0:.1f}s")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
