"""One check, run in its own process so the window stays responsive and Cancel
can stop it at once. Progress goes to stdout as one JSON object per line.

    python -m claim_verifier.desktop.worker --input report.md --out runs/123 [--refresh] [--no-llm] [--no-second-opinion]

The steps are the ones pipeline.verify() takes, in the same order, using the
same functions. Only the progress events are new.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from ..config import Config, load_config
from ..extract import extract
from ..ingest import read_report
from ..pipeline import Context, VerificationResult, judge_pair
from ..report import write_reports


def run_check(report_path: Path, out_dir: Path | None, cfg: Config, use_llm: bool = True,
              emit=lambda _event: None, ctx: Context | None = None) -> VerificationResult:
    """Same result as pipeline.verify(report_path, out_dir, cfg, use_llm), plus events."""
    if not use_llm:
        cfg.extract_use_llm = "never"
    ctx = ctx or Context(cfg)

    emit({"type": "stage", "stage": "extract"})
    doc = read_report(report_path)
    llm = None if cfg.extract_use_llm == "never" else ctx.llm
    if cfg.extract_use_llm == "always" and llm is None:
        raise RuntimeError(f"LM Studio is not reachable at {cfg.llm_base_url}")
    ex = extract(doc, llm=llm)
    pairs = [(claim, key) for claim in ex.claims for key in claim.citation_keys]
    emit({"type": "extracted", "claims": len(ex.claims), "citations": len(ex.citations),
          "pairs": len(pairs), "mode": "LLM" if ex.used_llm else "deterministic"})

    if not use_llm:
        ctx._llm, ctx._llm_checked = None, True
    results = []
    for n, (claim, key) in enumerate(pairs, 1):
        citation = ex.citations[key]
        where = {"claim": claim.id, "of": len(ex.claims), "pair": n, "pairs": len(pairs), "key": key}
        # judge_pair resolves and retrieves through ctx, which memoises both, so
        # doing them first here only lets us report the stage; the work isn't repeated.
        emit({"type": "pair", "stage": "resolve", **where})
        src = ctx.source(citation)
        emit({"type": "pair", "stage": "retrieve", **where})
        ctx.text(key, src)
        # Ranking takes milliseconds and runs inside judge_pair, right before the LLM call.
        emit({"type": "pair", "stage": "evidence", **where})
        emit({"type": "pair", "stage": "judge", **where})
        r = judge_pair(ctx, claim, citation)
        results.append(r)
        emit({"type": "verdict", **where, "verdict": r.verdict.value if r.verdict else None})

    out = VerificationResult(Path(report_path), ex, results, ctx.sources, ctx.texts, list(ex.warnings),
                             model=ctx.llm.model if ctx.llm and any(r.verdict for r in results) else "",
                             generated=datetime.now())
    unjudged = sum(out.claim_verdict(c) is None for c in out.claims)
    if unjudged:
        out.warnings.insert(0, f"{unjudged} of {len(out.claims)} claims were not judged because the LLM "
                               f"was not used or not reachable; the score covers only the other "
                               f"{len(out.claims) - unjudged}.")
    if out_dir is not None:
        emit({"type": "stage", "stage": "report"})
        out.md_path, out.html_path = write_reports(out, Path(out_dir))
    return out


def summary(res: VerificationResult) -> dict:
    counts = Counter(v.value if (v := res.claim_verdict(c)) else "NOT JUDGED" for c in res.claims)
    return {"score": res.score, "claims": len(res.claims), "counts": dict(counts), "model": res.model,
            "warnings": res.warnings, "md": str(res.md_path) if res.md_path else None,
            "html": str(res.html_path) if res.html_path else None}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="claim_verifier.desktop.worker")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--no-second-opinion", action="store_true")
    p.add_argument("--config")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    def emit(event: dict) -> None:
        print(json.dumps(event, ensure_ascii=False), flush=True)

    t0 = time.perf_counter()
    try:
        cfg = load_config(args.config, refresh=args.refresh)
        cfg.llm_second_opinion = cfg.llm_second_opinion and not args.no_second_opinion
        res = run_check(Path(args.input), Path(args.out), cfg, use_llm=not args.no_llm, emit=emit)
    except Exception as e:  # the window shows this; the process just ends
        emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        return 1
    emit({"type": "done", "seconds": round(time.perf_counter() - t0, 1), **summary(res)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
