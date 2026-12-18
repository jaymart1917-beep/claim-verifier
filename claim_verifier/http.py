"""Cached, rate-limited HTTP GET with retries.

Every network read in claim-verifier goes through `Http.get`, so a rerun on
the same report never hits the network twice for the same URL.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import requests

from .cache import Cache, make_key

USER_AGENT = "claim-verifier/0.1 (local research-report checker)"
CACHEABLE = {401, 403, 404, 410, 451}  # plus every 2xx (paywalls/blocks are stable too)
# Personal values that must not shape cache keys (so the cache is portable).
KEY_EXCLUDED_PARAMS = {"mailto", "email"}
# Hosts that ask for slower request rates than the default.
HOST_INTERVALS = {"export.arxiv.org": 3.0, "api.semanticscholar.org": 1.2}


@dataclass
class Response:
    url: str
    status: int
    body: bytes
    content_type: str = ""
    final_url: str = ""
    from_cache: bool = False

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.body)


class Http:
    def __init__(self, cache: Cache, timeout: float = 25, retries: int = 3,
                 min_interval: float = 1.0, refresh: bool = False):
        self.cache = cache
        self.timeout = timeout
        self.retries = retries
        self.min_interval = min_interval
        self.refresh = refresh
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last_call: dict[str, float] = {}
        self.failures: list[tuple[str, int]] = []   # (url, status) of uncached errors
        self.host_headers: dict[str, dict] = {}      # e.g. API keys for one host
        self.limited_hosts: set[str] = set()         # still 429 after retries: skip this run

    def _wait_turn(self, host: str) -> None:
        last = self._last_call.get(host)
        if last is not None:
            interval = max(self.min_interval, HOST_INTERVALS.get(host, 0)) if self.min_interval else 0
            delay = interval - (time.monotonic() - last)
            if delay > 0:
                time.sleep(delay)
        self._last_call[host] = time.monotonic()

    def get(self, url: str, params: dict | None = None, headers: dict | None = None) -> Response:
        """GET `url`, from the cache when possible. Contact-email params are sent
        but left out of the cache key."""
        params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
        key_params = {k: v for k, v in params.items() if k not in KEY_EXCLUDED_PARAMS}
        key = make_key("GET", url, key_params, (headers or {}).get("Accept", ""))

        if not self.refresh:
            hit = self.cache.get_http(key)
            if hit is not None:
                return Response(url, hit["status"], hit["body"], hit["content_type"] or "",
                                hit["final_url"] or url, from_cache=True)

        host = urlparse(url).netloc
        if host in self.limited_hosts:
            self.failures.append((url, 429))
            return Response(url, 429, b"skipped: host rate-limited earlier in this run", "", url)
        last_error: Exception | None = None
        for attempt in range(self.retries):
            self._wait_turn(host)
            try:
                hdrs = {**self.host_headers.get(host, {}), **(headers or {})}
                r = self.session.get(url, params=params, headers=hdrs,
                                     timeout=self.timeout, allow_redirects=True)
            except requests.RequestException as e:
                last_error = e
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = r.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1)
                last_error = requests.HTTPError(f"HTTP {r.status_code}")
                if attempt < self.retries - 1:
                    time.sleep(min(wait, 30))
                    continue
                self.failures.append((url, r.status_code))
                if r.status_code == 429:
                    self.limited_hosts.add(host)
                return Response(url, r.status_code, r.content,
                                r.headers.get("Content-Type", ""), r.url)
            resp = Response(url, r.status_code, r.content,
                            r.headers.get("Content-Type", ""), r.url)
            if resp.ok or resp.status in CACHEABLE:
                self.cache.put_http(key, url, resp.status, resp.content_type,
                                    resp.final_url, resp.body)
            return resp
        # Network failure on every attempt: report as status 0, never cached.
        self.failures.append((url, 0))
        return Response(url, 0, str(last_error).encode(), "", url)

    def get_json(self, url: str, params: dict | None = None, **kw) -> dict | None:
        """GET and parse JSON. Returns None for non-2xx or unparseable bodies."""
        resp = self.get(url, params=params, **kw)
        if not resp.ok:
            return None
        try:
            return resp.json()
        except ValueError:
            return None
