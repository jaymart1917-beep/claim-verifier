from claim_verifier.cache import Cache, make_key
from claim_verifier.http import Http


def test_make_key_is_stable_and_order_independent():
    assert make_key("GET", "u", {"a": 1, "b": 2}) == make_key("GET", "u", {"b": 2, "a": 1})
    assert make_key("GET", "u", {"a": 1}) != make_key("GET", "u", {"a": 2})


def test_http_roundtrip():
    c = Cache(":memory:")
    c.put_http("k", "https://x", 200, "application/json", "https://x", b'{"ok": true}')
    hit = c.get_http("k")
    assert hit["status"] == 200 and hit["body"] == b'{"ok": true}'
    assert c.get_http("missing") is None
    assert (c.hits, c.misses) == (1, 1)


def test_llm_roundtrip():
    c = Cache(":memory:")
    c.put_llm("k", "m", "req", "resp")
    assert c.get_llm("k") == "resp"


def test_http_get_served_from_cache_without_network(monkeypatch):
    c = Cache(":memory:")
    http = Http(c)
    key = make_key("GET", "https://api.example/x", {"q": "a"}, "")
    c.put_http(key, "https://api.example/x", 200, "application/json", "https://api.example/x", b"[1]")

    def boom(*a, **k):
        raise AssertionError("network should not be called")
    monkeypatch.setattr(http.session, "get", boom)
    r = http.get("https://api.example/x", params={"q": "a"})
    assert r.from_cache and r.json() == [1]


def test_http_does_not_cache_server_errors(monkeypatch):
    c = Cache(":memory:")
    http = Http(c, retries=1, min_interval=0)

    class R:
        status_code, content, headers, url = 503, b"down", {}, "https://api.example/y"
    monkeypatch.setattr(http.session, "get", lambda *a, **k: R())
    r = http.get("https://api.example/y")
    assert r.status == 503
    assert c.get_http(make_key("GET", "https://api.example/y", {}, "")) is None


def test_rate_limited_host_is_skipped_for_rest_of_run(monkeypatch):
    http = Http(Cache(":memory:"), retries=1, min_interval=0)
    calls = []

    class R:
        status_code, content, headers, url = 429, b"slow down", {}, "https://api.example/a"
    monkeypatch.setattr(http.session, "get", lambda *a, **k: calls.append(1) or R())
    assert http.get("https://api.example/a").status == 429
    assert http.get("https://api.example/b").status == 429
    assert len(calls) == 1 and len(http.failures) == 2
