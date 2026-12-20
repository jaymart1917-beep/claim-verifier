"""Desktop app service layer: inputs, history, worker runs, LM Studio, settings."""

import time
import tomllib
from pathlib import Path

import pytest

from claim_verifier.desktop import service


@pytest.fixture(autouse=True)
def app_data(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAIM_VERIFIER_APP_DATA", str(tmp_path / "app-data"))
    return tmp_path / "app-data"


# --- inputs -----------------------------------------------------------------------
def test_pasted_text_is_saved_under_app_data(app_data):
    p = service.save_pasted("# Report\nA claim [1].")
    assert p.parent.parent == app_data / "inputs" and p.name == "pasted-report.md"
    assert p.read_text(encoding="utf-8") == "# Report\nA claim [1]."
    with pytest.raises(ValueError):
        service.save_pasted("   \n")


def test_upload_is_copied_with_a_safe_name(app_data, tmp_path):
    src = tmp_path / "My Report (final).md"
    src.write_text("x", encoding="utf-8")
    p = service.save_upload(src)
    assert p.parent.parent == app_data / "inputs" and p.name == "My-Report-final-.md"
    assert service.save_upload(src).parent != p.parent      # a second copy never overwrites the first
    assert src.exists()                              # original untouched
    bad = tmp_path / "notes.docx"
    bad.write_text("x")
    with pytest.raises(ValueError, match=r"\.md, \.txt or \.pdf"):
        service.save_upload(bad)
    with pytest.raises(FileNotFoundError):
        service.save_upload(tmp_path / "missing.pdf")


def test_dropped_bytes_are_saved(app_data):
    p = service.save_upload_bytes("paper.PDF", b"%PDF-1.4")
    assert p.read_bytes() == b"%PDF-1.4" and p.parent.parent == app_data / "inputs" and p.name == "paper.PDF"
    with pytest.raises(ValueError):
        service.save_upload_bytes("evil.exe", b"MZ")


# --- history --------------------------------------------------------------------------
def test_history_keeps_latest_state_newest_first_and_skips_bad_lines(app_data):
    a = service.Run(id="a", name="one.md", input="x", created="2026-12-18T10:00:00", status="running")
    service.save_run(a)
    a.status, a.score = "done", 80.0
    service.save_run(a)
    service.save_run(service.Run(id="b", name="two.md", input="y", created="2026-12-18T11:00:00", status="done"))
    service.save_run(service.Run(id="c", name="three.md", input="z", created="2026-12-18T12:00:00"))  # running
    with (app_data / "history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("not json\n{\"id\": \"broken\"}\n")
    runs = service.list_runs()
    assert [r.id for r in runs] == ["b", "a"]
    assert service.get_run("a").score == 80.0 and service.get_run("c") is None


# --- running a check in a worker process -------------------------------------------------
def wait_finished(run, timeout=30):
    events, deadline = [], time.monotonic() + timeout
    while time.monotonic() < deadline:
        events += run.events()
        if events and events[-1]["type"] == "finished":
            return events
        time.sleep(0.05)
    raise AssertionError(f"worker did not finish: {events}")


def test_check_run_streams_events_and_records_history(tmp_path):
    run = service.CheckRun(tmp_path / "r.md", "r.md", module="tests.fake_worker")
    events = wait_finished(run)
    assert [e["type"] for e in events] == ["stage", "extracted", "done", "finished"]
    assert events[-1]["status"] == "done"
    saved = service.get_run(run.run.id)
    assert saved.score == 50.0 and saved.counts == {"SUPPORTED": 1, "UNSUPPORTED": 1}
    assert Path(saved.html).exists() and Path(saved.html).parent == saved.run_dir


def test_cancel_stops_the_worker_at_once(tmp_path):
    run = service.CheckRun(tmp_path / "r.md", "r.md", module="tests.fake_worker", extra_args=["--mode", "slow"])
    deadline = time.monotonic() + 20
    seen = []
    while not any(e.get("stage") == "judge" for e in seen) and time.monotonic() < deadline:
        seen += run.events()
        time.sleep(0.05)
    t0 = time.monotonic()
    run.cancel()
    events = wait_finished(run, timeout=10)
    assert time.monotonic() - t0 < 5
    assert events[-1]["status"] == "cancelled" and service.get_run(run.run.id).status == "cancelled"


@pytest.mark.parametrize("mode,expected", [("error", "ValueError: bad report"), ("crash", "something broke")])
def test_failed_runs_keep_the_reason(tmp_path, mode, expected):
    run = service.CheckRun(tmp_path / "r.md", "r.md", module="tests.fake_worker", extra_args=["--mode", mode])
    events = wait_finished(run)
    assert events[-1]["status"] == "failed"
    assert expected in service.get_run(run.run.id).error


def test_worker_flags_follow_the_toggles(tmp_path, monkeypatch):
    calls = []

    class FakePopen:
        def __init__(self, args, **kw):
            calls.append(args)
            self.stdout, self.stderr = iter([]), type("E", (), {"read": lambda s: b""})()

        def wait(self):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(service.subprocess, "Popen", FakePopen)
    service.CheckRun(tmp_path / "r.md", "r.md", use_cache=False, use_llm=False)
    service.CheckRun(tmp_path / "r.md", "r.md")
    assert "--refresh" in calls[0] and "--no-llm" in calls[0]
    assert "--refresh" not in calls[1] and "--no-llm" not in calls[1]
    service.CheckRun(tmp_path / "r.md", "r.md", second_opinion=False)
    assert "--no-second-opinion" in calls[2] and "--no-second-opinion" not in calls[1]
    assert calls[1][1:3] == ["-m", "claim_verifier.desktop.worker"]


# --- LM Studio status ------------------------------------------------------------------------
class FakeResp:
    def __init__(self, status, data):
        self.status_code, self._data = status, data
        self.ok = status < 400

    def json(self):
        return self._data

    def raise_for_status(self):
        if not self.ok:
            raise service.requests.HTTPError(str(self.status_code))


def fake_get(routes):
    def get(url, timeout=0):
        for suffix, resp in routes.items():
            if url.endswith(suffix):
                if isinstance(resp, Exception):
                    raise resp
                return resp
        raise service.requests.ConnectionError(url)
    return get


V0 = {"data": [{"id": "qwen/qwen3-8b", "type": "llm", "state": "loaded"},
               {"id": "qwen/qwen3-vl-8b", "type": "vlm", "state": "not-loaded"},
               {"id": "text-embedding-nomic", "type": "embeddings", "state": "loaded"}]}


def test_lmstudio_up_with_configured_model(monkeypatch):
    monkeypatch.setattr(service.requests, "get", fake_get({"/api/v0/models": FakeResp(200, V0)}))
    st = service.lmstudio_status("http://localhost:1234/v1", "qwen/qwen3-8b")
    assert st.up and st.ready and st.loaded == ["qwen/qwen3-8b"]
    assert st.available == ["qwen/qwen3-8b", "qwen/qwen3-vl-8b"]       # embeddings left out
    assert "running with qwen/qwen3-8b" in st.message


def test_lmstudio_up_but_wrong_model_or_none_loaded(monkeypatch):
    monkeypatch.setattr(service.requests, "get", fake_get({"/api/v0/models": FakeResp(200, V0)}))
    st = service.lmstudio_status("http://localhost:1234/v1", "llama-3")
    assert st.up and not st.ready and "llama-3 is not loaded" in st.message
    none = {"data": [{"id": "qwen/qwen3-8b", "type": "llm", "state": "not-loaded"}]}
    monkeypatch.setattr(service.requests, "get", fake_get({"/api/v0/models": FakeResp(200, none)}))
    assert "no model is loaded" in service.lmstudio_status("http://localhost:1234/v1", "qwen/qwen3-8b").message


def test_lmstudio_older_server_and_down(monkeypatch):
    monkeypatch.setattr(service.requests, "get", fake_get({
        "/api/v0/models": FakeResp(404, {}), "/v1/models": FakeResp(200, {"data": [{"id": "m1"}, {"id": "nomic-embed"}]})}))
    st = service.lmstudio_status("http://localhost:1234/v1", "m1")
    assert st.ready and st.loaded == ["m1"]
    monkeypatch.setattr(service.requests, "get", fake_get({}))
    st = service.lmstudio_status("http://localhost:1234/v1", "m1")
    assert not st.up and "not running" in st.message


def test_find_lms(monkeypatch, tmp_path):
    monkeypatch.setattr(service.shutil, "which", lambda name: None)
    monkeypatch.setattr(service.Path, "home", lambda: tmp_path)
    assert service.find_lms() is None
    ok, msg = service.run_lms("server", "start")
    assert not ok and "not found" in msg
    exe = tmp_path / ".lmstudio" / "bin" / "lms.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    assert service.find_lms() == exe


# --- settings ----------------------------------------------------------------------------------
def test_dump_toml_round_trips():
    data = {"general": {"contact_email": 'a"b@c.org', "cache_path": "C:\\x\\cache.sqlite"},
            "llm": {"model": "qwen/qwen3-8b", "temperature": 0.0, "timeout": 180},
            "extract": {"use_llm": True}}
    assert tomllib.loads(service.dump_toml(data)) == data


def test_save_settings_keeps_other_keys(tmp_path):
    path = tmp_path / "config.local.toml"
    path.write_text('[general]\ncontact_email = "old@x.org"\n\n[resolve]\nsemantic_scholar_api_key = "KEEP"\n',
                    encoding="utf-8")
    service.save_settings("qwen/qwen3-8b", "new@example.org", "D:/cache/cv.sqlite", path)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data == {"general": {"contact_email": "new@example.org", "cache_path": "D:/cache/cv.sqlite"},
                    "resolve": {"semantic_scholar_api_key": "KEEP"}, "llm": {"model": "qwen/qwen3-8b"}}
    assert path.read_text(encoding="utf-8").startswith("# Personal settings")


def test_save_settings_validates(tmp_path):
    path = tmp_path / "config.local.toml"
    with pytest.raises(ValueError, match="email"):
        service.save_settings("m", "not-an-email", "", path)
    with pytest.raises(ValueError, match="model"):
        service.save_settings(" ", "a@b.org", "", path)
    assert not path.exists()
    service.save_settings("m", "", "", path)          # blank email and cache are allowed
    assert tomllib.loads(path.read_text(encoding="utf-8"))["general"] == {"contact_email": ""}


def _done_run(tmp_path):
    out = service.app_data() / "runs" / "r1"
    out.mkdir(parents=True)
    (out / "r-verification.html").write_text("<html><head><title>x</title></head><body>"
                                             '<a href="#claim-1">1</a></body></html>', encoding="utf-8")
    (out / "r-verification.md").write_text("# r", encoding="utf-8")
    run = service.Run(id="r1", name="r.md", input="r.md", created="2026-12-19T10:00:00", status="done",
                      md=str(out / "r-verification.md"), html=str(out / "r-verification.html"))
    service.save_run(run)
    return run


def test_report_for_display_keeps_anchor_links_in_the_report(tmp_path):
    _done_run(tmp_path)
    run, html = service.report_for_display("r1")
    assert run.name == "r.md"
    assert html.startswith('<html><head><base href="about:srcdoc"><title>')


def test_report_for_display_explains_missing_reports(tmp_path):
    run = _done_run(tmp_path)
    with pytest.raises(ValueError, match="isn't in the history"):
        service.report_for_display("nope")
    service.save_run(service.Run(id="c1", name="c.md", input="c.md", created="2026-12-19T11:00:00", status="cancelled"))
    with pytest.raises(ValueError, match="cancelled"):
        service.report_for_display("c1")
    Path(run.html).unlink()
    with pytest.raises(ValueError, match="no longer on disk"):
        service.report_for_display("r1")


def test_export_report_copies_md_and_html(tmp_path):
    _done_run(tmp_path)
    assert service.export_report("r1", "md", tmp_path / "out.md").read_text(encoding="utf-8") == "# r"
    assert "claim-1" in service.export_report("r1", "html", tmp_path / "out.html").read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        service.export_report("r1", "pdf", tmp_path / "x.pdf")
