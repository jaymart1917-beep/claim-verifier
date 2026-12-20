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

    cfg = load_config()
    llm = LLM(cfg, Cache(tmp_path / "c.sqlite"))
    llm._model = "m"
    llm.http = session = FakeSession()
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    for i in range(3):
        assert llm.chat_json("s", f"u{i}", schema) == {"n": 1}
    assert session.posts == 3
