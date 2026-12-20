"""Command line entry point: python -m claim_verifier check report.md --out reports/"""

from __future__ import annotations

import argparse
import sys

from . import __version__

STAGES = ["ingest", "extract", "resolve", "retrieve", "evidence", "judge", "full"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="claim_verifier",
        description="Check whether a report's claims are supported by the sources it cites.",
    )
    p.add_argument("--version", action="version", version=f"claim-verifier {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="verify a .md, .txt or .pdf report")
    c.add_argument("report", help="path to the report")
    c.add_argument("--out", default="reports", help="folder for the output reports (default: reports/)")
    c.add_argument("--stage", choices=STAGES, default="full",
                   help="stop after this stage and print its output (default: full)")
    c.add_argument("--no-llm", action="store_true", help="never call the LLM (deterministic extraction)")
    c.add_argument("--refresh", action="store_true", help="ignore cached results and refetch")
    c.add_argument("--no-second-opinion", action="store_true",
                   help="don't re-judge borderline (PARTIAL/UNSUPPORTED) verdicts")
    c.add_argument("--config", help="path to a config.toml (default: ./config.toml or the repo's)")
    return p


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252, which can't print ligatures, Greek
    # letters, etc. found in papers; never crash on output.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    if args.command == "check":
        from .cli_check import run_check
        return run_check(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
