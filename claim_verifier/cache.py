"""SQLite cache for HTTP responses and LLM calls, so reruns are fast and free."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS http (
    key TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    status INTEGER NOT NULL,
    content_type TEXT,
    final_url TEXT,
    body BLOB,
    fetched_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    ns TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (ns, key)
);
CREATE TABLE IF NOT EXISTS llm (
    key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    request TEXT NOT NULL,
    response TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


def make_key(*parts) -> str:
    """Stable sha256 over JSON-serialised parts (dicts are key-sorted)."""
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Cache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)
        self.hits = 0
        self.misses = 0

    # --- HTTP -------------------------------------------------------------
    def get_http(self, key: str) -> dict | None:
        row = self.conn.execute(
            "SELECT url, status, content_type, final_url, body FROM http WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        url, status, ctype, final_url, body = row
        return {"url": url, "status": status, "content_type": ctype,
                "final_url": final_url, "body": body or b""}

    def put_http(self, key: str, url: str, status: int, content_type: str | None,
                 final_url: str | None, body: bytes) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO http VALUES (?, ?, ?, ?, ?, ?, ?)",
            (key, url, status, content_type, final_url, body, time.time()),
        )
        self.conn.commit()

    # --- LLM --------------------------------------------------------------
    def get_llm(self, key: str) -> str | None:
        row = self.conn.execute("SELECT response FROM llm WHERE key = ?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return row[0]

    def put_llm(self, key: str, model: str, request: str, response: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO llm VALUES (?, ?, ?, ?, ?)",
            (key, model, request, response, time.time()),
        )
        self.conn.commit()

    # --- derived values (e.g. text extracted from a PDF) ---------------------
    def get_kv(self, ns: str, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM kv WHERE ns = ? AND key = ?", (ns, key)).fetchone()
        return row[0] if row else None

    def put_kv(self, ns: str, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO kv VALUES (?, ?, ?, ?)", (ns, key, value, time.time()))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
