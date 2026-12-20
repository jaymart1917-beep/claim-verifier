"""Desktop launcher pieces that don't need a window: icon, shortcut script, API."""

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_icon_holds_every_size_as_png():
    data = (ROOT / "assets" / "claim-verifier.ico").read_bytes()
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind) == (0, 1) and count == 7
    sizes = []
    for i in range(count):
        w, h, _, _, _, bpp, length, offset = struct.unpack("<BBBBHHII", data[6 + 16 * i: 22 + 16 * i])
        assert data[offset:offset + 8] == b"\x89PNG\r\n\x1a\n" and bpp == 32
        assert offset + length <= len(data)
        sizes.append(w or 256)
    assert sizes == [16, 24, 32, 48, 64, 128, 256]
    assert (ROOT / "claim_verifier" / "desktop" / "ui" / "icon.png").read_bytes()[:4] == b"\x89PNG"


def test_shortcut_script_starts_pythonw_with_the_icon():
    ps = (ROOT / "scripts" / "install_shortcuts.ps1").read_text(encoding="utf-8")
    assert "'.venv\\Scripts\\pythonw.exe'" in ps and "'app_gui.py'" in ps
    assert "'assets\\claim-verifier.ico'" in ps and "'Claim Verifier.lnk'" in ps
    assert "GetFolderPath('Desktop')" in ps and "GetFolderPath('Programs')" in ps and "$Remove" in ps


def test_api_has_no_public_non_method_attributes():
    """pywebview walks every public attribute of the API object; a stored window froze it."""
    import app_gui
    api = app_gui.Api()
    api._window = object()
    public = [n for n in vars(api) if not n.startswith("_")]
    assert public == []
    assert api.app_info()["title"] == "Claim Verifier"


def test_prepare_input_saves_under_app_data(tmp_path, monkeypatch):
    import base64
    import app_gui
    monkeypatch.setenv("CLAIM_VERIFIER_APP_DATA", str(tmp_path / "app-data"))
    monkeypatch.setattr(app_gui, "ROOT", tmp_path)
    api = app_gui.Api()
    r = api.prepare_input({"kind": "paste", "text": "A claim [1]."})
    assert r["ok"] and r["name"] == "Pasted text" and r["saved"].startswith("app-data")
    r = api.prepare_input({"kind": "bytes", "name": "r.md", "data": base64.b64encode(b"x").decode()})
    assert r["ok"] and Path(r["path"]).read_bytes() == b"x"
    assert api.prepare_input({"kind": "paste", "text": "  "}) == {"ok": False, "error": "The pasted text is empty."}
    assert not api.prepare_input({"kind": "bytes", "name": "x.exe", "data": ""})["ok"]


def _api_with_fake_worker(tmp_path, monkeypatch, mode):
    import functools
    import app_gui
    from claim_verifier.desktop import service
    monkeypatch.setenv("CLAIM_VERIFIER_APP_DATA", str(tmp_path / "app-data"))
    monkeypatch.setattr(app_gui, "ROOT", tmp_path)
    monkeypatch.setattr(service, "CheckRun", functools.partial(
        service.CheckRun, module="tests.fake_worker", extra_args=["--mode", mode]))
    return app_gui.Api()


def _poll_until_finished(api, seconds=20):
    import time
    events, end = [], time.time() + seconds
    while time.time() < end:
        events += api.poll()
        if events and events[-1]["type"] == "finished":
            return events
        time.sleep(0.05)
    raise AssertionError(f"no finished event: {events}")


def test_check_runs_and_reports_progress(tmp_path, monkeypatch):
    api = _api_with_fake_worker(tmp_path, monkeypatch, "done")
    r = api.start_check({"kind": "paste", "text": "A claim [1]."}, True, False)
    assert r["ok"] and r["name"] == "Pasted text"
    events = _poll_until_finished(api)
    kinds = [e["type"] for e in events]
    assert kinds[:2] == ["stage", "extracted"] and "done" in kinds
    assert events[-1]["status"] == "done" and events[-1]["run"]["use_llm"] is False


def test_only_one_check_at_a_time_and_cancel(tmp_path, monkeypatch):
    import time
    api = _api_with_fake_worker(tmp_path, monkeypatch, "slow")
    assert api.start_check({"kind": "paste", "text": "x [1]."})["ok"]
    assert api.start_check({"kind": "paste", "text": "y [1]."}) == {"ok": False, "error": "A check is already running."}
    t0 = time.time()
    assert api.cancel() == {"ok": True}
    assert _poll_until_finished(api, 5)[-1]["status"] == "cancelled" and time.time() - t0 < 5
    assert api.cancel() == {"ok": False}


def test_closing_the_window_stops_a_running_check(tmp_path, monkeypatch):
    api = _api_with_fake_worker(tmp_path, monkeypatch, "slow")
    api.start_check({"kind": "paste", "text": "x [1]."})
    api._shutdown()
    assert _poll_until_finished(api, 5)[-1]["status"] == "cancelled"


def test_save_settings_writes_local_config_and_keeps_an_unchanged_cache_path(tmp_path, monkeypatch):
    import tomllib
    import app_gui
    from claim_verifier.desktop import service
    local = tmp_path / "config.local.toml"
    local.write_text('[resolve]\nsemantic_scholar_api_key = "k"\n', encoding="utf-8")
    monkeypatch.setattr(service, "local_config_path", lambda: local)
    monkeypatch.setattr(service, "get_settings", lambda: service.Settings("m", "", str(tmp_path / "c.sqlite")))
    api = app_gui.Api()
    assert api.save_settings("qwen/qwen3-8b", "me@example.org", str(tmp_path / "c.sqlite")) == {
        "ok": True, "file": "config.local.toml"}
    data = tomllib.loads(local.read_text(encoding="utf-8"))
    assert data["llm"]["model"] == "qwen/qwen3-8b" and data["general"]["contact_email"] == "me@example.org"
    assert "cache_path" not in data["general"] and data["resolve"]["semantic_scholar_api_key"] == "k"
    api.save_settings("qwen/qwen3-8b", "me@example.org", str(tmp_path / "other" / "c.sqlite"))
    assert tomllib.loads(local.read_text(encoding="utf-8"))["general"]["cache_path"].endswith("c.sqlite")
    assert api.save_settings("m", "not-an-email", "")["ok"] is False


def _instance_fakes(locks, windows, still_open=(True,)):
    """What each create(), find_window() and is_open() call returns, in turn."""
    import app_gui
    locks, windows, opens, focused, slept = iter(locks), iter(windows), iter(still_open), [], []
    return (app_gui.claim_instance, dict(create=lambda: next(locks), find_window=lambda: next(windows, 0),
                                         focus=focused.append, is_open=lambda h: next(opens, True),
                                         sleep=slept.append, timeout=1.0, settle=0.5), focused, slept)


def test_first_copy_starts():
    claim, kw, focused, slept = _instance_fakes([True], [])
    assert claim(**kw) is True and focused == [] and slept == []


def test_second_copy_brings_the_open_window_forward():
    claim, kw, focused, _ = _instance_fakes([False], [42])
    assert claim(**kw) is False and focused == [42]


def test_relaunch_while_the_old_copy_closes_waits_then_starts():
    """The bug: the old copy still held the lock with its window gone, so nothing opened."""
    claim, kw, focused, slept = _instance_fakes([False, False, False, True], [0, 0, 0])
    assert claim(**kw) is True and focused == [] and len(slept) == 3


def test_relaunch_while_the_old_window_is_still_closing_starts_once_it_is_gone():
    """Seen live: the old window still existed for a moment, so the new copy 'focused' it and quit."""
    claim, kw, focused, slept = _instance_fakes([False, True], [42], still_open=[False])
    assert claim(**kw) is True and focused == []


def test_a_stuck_copy_without_a_window_does_not_block_forever():
    claim, kw, focused, slept = _instance_fakes([False] * 100, [])
    assert claim(**kw) is True and sum(slept) >= 1.0 and focused == []
