"""Load settings from config.toml, then overlay config.local.toml (gitignored)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    contact_email: str = ""
    cache_path: Path = PACKAGE_ROOT / ".cache" / "claim_verifier.sqlite"
    http_timeout: float = 25
    http_retries: int = 3
    http_min_interval: float = 1.0
    llm_base_url: str = "http://127.0.0.1:1234/v1"
    llm_model: str = "local-model"
    llm_temperature: float = 0.0
    llm_timeout: float = 180
    llm_prompt_suffix: str = ""
    llm_load_args: str = ""
    llm_second_opinion: bool = True
    extract_use_llm: str = "auto"  # auto | always | never
    title_threshold: float = 90
    s2_api_key: str = ""
    refresh: bool = False  # bypass cached reads (still writes)
    extra: dict = field(default_factory=dict)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _find_config_dir(explicit: Path | None) -> Path:
    if explicit:
        return explicit.parent
    for candidate in (Path.cwd(), PACKAGE_ROOT):
        if (candidate / "config.toml").exists():
            return candidate
    return PACKAGE_ROOT


def load_config(path: str | Path | None = None, **overrides) -> Config:
    """Read config.toml (+ config.local.toml next to it). Keyword overrides win."""
    explicit = Path(path) if path else None
    root = _find_config_dir(explicit)
    data: dict = {}
    for name in ((explicit.name if explicit else "config.toml"), "config.local.toml"):
        f = root / name
        if f.exists():
            data = _merge(data, tomllib.loads(f.read_text(encoding="utf-8")))

    g, h, l, e, r = (data.get(k, {}) for k in ("general", "http", "llm", "extract", "resolve"))
    cache_path = Path(g.get("cache_path", ".cache/claim_verifier.sqlite"))
    if not cache_path.is_absolute():
        cache_path = root / cache_path

    cfg = Config(
        contact_email=g.get("contact_email", ""),
        cache_path=cache_path,
        http_timeout=h.get("timeout", 25),
        http_retries=h.get("retries", 3),
        http_min_interval=h.get("min_interval", 1.0),
        llm_base_url=l.get("base_url", "http://127.0.0.1:1234/v1").rstrip("/"),
        llm_model=l.get("model", "local-model"),
        llm_temperature=l.get("temperature", 0.0),
        llm_timeout=l.get("timeout", 180),
        llm_prompt_suffix=l.get("prompt_suffix", ""),
        llm_load_args=l.get("load_args", ""),
        llm_second_opinion=l.get("second_opinion", True),
        extract_use_llm=e.get("use_llm", "auto"),
        title_threshold=r.get("title_threshold", 90),
        s2_api_key=r.get("semantic_scholar_api_key", ""),
        extra=data,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg
