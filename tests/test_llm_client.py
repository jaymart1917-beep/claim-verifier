"""The LLM client's connection to LM Studio."""

import tomllib
from pathlib import Path

from claim_verifier.cache import Cache
from claim_verifier.config import Config, load_config
from claim_verifier.llm import LLM

ROOT = Path(__file__).resolve().parent.parent


def test_lm_studio_is_reached_by_ip_not_localhost():
    """On Windows, localhost tries IPv6 first and LM Studio listens on IPv4 only: +2 s a request."""
    assert Config.llm_base_url.startswith("http://127.0.0.1:")
    toml = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    assert toml["llm"]["base_url"].startswith("http://127.0.0.1:")


def test_every_call_reuses_one_connection(tmp_path):
    class FakeResponse:
        status_code, ok = 200, True
        def json(self):
            return {"choices": [{"message": {"content": '{"n": 1}'}}]}

    class FakeSession:
        def __init__(self):
            self.posts = 0
        def post(self, url, json, timeout):
            self.posts += 1
            return FakeResponse()

    from dataclasses import replace
    cfg = replace(load_config(), llm_load_args="")   # not this PC's config.local.toml
    llm = LLM(cfg, Cache(tmp_path / "c.sqlite"))
    llm._model = "m"
    llm.http = session = FakeSession()
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    for i in range(3):
        assert llm.chat_json("s", f"u{i}", schema) == {"n": 1}
    assert session.posts == 3


def _llm_for_load(tmp_path, monkeypatch, load_args, state):
    from dataclasses import replace
    import claim_verifier.llm as llm_mod
    calls = []
    monkeypatch.setattr(llm_mod, "find_lms", lambda: Path("lms.exe"))
    monkeypatch.setattr(llm_mod.subprocess, "run", lambda args, **kw: calls.append(args))
    cfg = replace(load_config(), llm_model="qwen/qwen3-8b", llm_load_args=load_args)
    llm = LLM(cfg, Cache(tmp_path / "c.sqlite"))
    monkeypatch.setattr(llm, "model_loaded", lambda: state)
    return llm, calls


def test_an_unloaded_model_is_loaded_with_load_args_once(tmp_path, monkeypatch):
    llm, calls = _llm_for_load(tmp_path, monkeypatch, "--gpu off --parallel 1", False)
    llm.ensure_loaded()
    llm.ensure_loaded()
    assert calls == [["lms.exe", "load", "qwen/qwen3-8b", "-y", "--gpu", "off", "--parallel", "1"]]


def test_a_loaded_model_or_no_load_args_is_left_alone(tmp_path, monkeypatch):
    for args, state in (("--gpu off", True), ("", False), ("--gpu off", None)):
        llm, calls = _llm_for_load(tmp_path, monkeypatch, args, state)
        llm.ensure_loaded()
        assert calls == [], (args, state)


def test_a_chat_call_loads_the_model_first(tmp_path, monkeypatch):
    """Seen live: with a model name configured, chat calls never went through available()."""
    llm, calls = _llm_for_load(tmp_path, monkeypatch, "--gpu off", False)
    order = []
    monkeypatch.setattr(llm, "ensure_loaded", lambda: order.append("load"))

    class R:
        status_code, ok = 200, True
        def json(self):
            order.append("post")
            return {"choices": [{"message": {"content": '{"n": 1}'}}]}

    llm.http = type("S", (), {"post": lambda self, *a, **k: R()})()
    llm.chat_json("s", "u", {"type": "object"})
    assert order == ["load", "post"]
