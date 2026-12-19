"""Stand-in for claim_verifier.desktop.worker in tests: prints scripted events.

    python -m tests.fake_worker --input x --out dir [--mode done|error|slow|crash]
"""

import json
import sys
import time
from pathlib import Path


def emit(e):
    print(json.dumps(e), flush=True)


def main():
    args = sys.argv[1:]
    mode = args[args.index("--mode") + 1] if "--mode" in args else "done"
    out = Path(args[args.index("--out") + 1])
    emit({"type": "stage", "stage": "extract"})
    emit({"type": "extracted", "claims": 2, "citations": 1, "pairs": 2, "mode": "deterministic"})
    if mode == "slow":
        emit({"type": "pair", "stage": "judge", "claim": 1, "of": 2, "pair": 1, "pairs": 2, "key": "1"})
        time.sleep(60)
    if mode == "crash":
        print("Traceback: something broke", file=sys.stderr)
        sys.exit(3)
    if mode == "error":
        emit({"type": "error", "message": "ValueError: bad report"})
        sys.exit(1)
    (out / "r-verification.html").write_text("<html></html>", encoding="utf-8")
    emit({"type": "done", "score": 50.0, "claims": 2, "counts": {"SUPPORTED": 1, "UNSUPPORTED": 1},
          "model": "fake", "seconds": 0.1, "md": str(out / "r-verification.md"),
          "html": str(out / "r-verification.html"), "warnings": []})


if __name__ == "__main__":
    main()
