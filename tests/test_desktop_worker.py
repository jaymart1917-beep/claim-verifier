"""The desktop worker must give exactly what pipeline.verify() gives, plus events."""

from pathlib import Path

import pytest

from claim_verifier import pipeline
from claim_verifier.config import load_config
from claim_verifier.desktop import worker
from claim_verifier.models import ResolveStatus, Source
from claim_verifier.retrieve import SourceText

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample_report.md"


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """No network: every source 'exists' except [6]; texts are tiny."""
    def source(self, c):
        status = ResolveStatus.NOT_FOUND if c.key == "6" else ResolveStatus.FOUND
        return self.sources.setdefault(c.key, Source(c.key, status, title=c.title, year=c.year))

    def text(self, key, src):
        return self.texts.setdefault(key, SourceText("abstract_only", f"Abstract for {key}. " * 20, "abstract"))

    monkeypatch.setattr(pipeline.Context, "source", source)
    monkeypatch.setattr(pipeline.Context, "text", text)
    return load_config(cache_path=tmp_path / "cache.sqlite")


def test_worker_matches_verify(offline, tmp_path):
    events = []
    ours = worker.run_check(SAMPLE, tmp_path / "w", offline, use_llm=False, emit=events.append)
    ref = pipeline.verify(SAMPLE, out_dir=tmp_path / "v", config=load_config(cache_path=tmp_path / "c2.sqlite"),
                          use_llm=False)
    assert [c.text for c in ours.claims] == [c.text for c in ref.claims]
    assert [(r.claim.id, r.citation_key, r.verdict, r.flags) for r in ours.results] == \
           [(r.claim.id, r.citation_key, r.verdict, r.flags) for r in ref.results]
    assert ours.score == ref.score and ours.warnings == ref.warnings
    assert ours.md_path.name == ref.md_path.name and ours.html_path.exists()


def test_worker_events_cover_every_stage_in_order(offline, tmp_path):
    events = []
    res = worker.run_check(SAMPLE, tmp_path / "w", offline, use_llm=False, emit=events.append)
    assert events[0] == {"type": "stage", "stage": "extract"}
    extracted = events[1]
    assert extracted["type"] == "extracted" and extracted["claims"] == len(res.claims)
    pairs = [e for e in events if e["type"] == "pair" and e["pair"] == 1]
    assert [e["stage"] for e in pairs] == ["resolve", "retrieve", "evidence", "judge"]
    verdicts = [e for e in events if e["type"] == "verdict"]
    assert len(verdicts) == extracted["pairs"] == len(res.results)
    assert events[-1] == {"type": "stage", "stage": "report"}
    s = worker.summary(res)
    assert s["claims"] == len(res.claims) and s["html"].endswith("-verification.html")


def test_worker_main_reports_errors_as_events(capsys, tmp_path):
    code = worker.main(["--input", str(tmp_path / "missing.md"), "--out", str(tmp_path / "o"), "--no-llm"])
    out = capsys.readouterr().out.strip().splitlines()
    assert code == 1 and '"type": "error"' in out[-1]
