"""Minimal client for LM Studio's OpenAI-compatible server, with SQLite caching.

Only two pipeline steps call it: claim extraction and the final judgment.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import requests

from .cache import Cache, make_key
from .config import Config


class LLMError(RuntimeError):
    pass


def find_lms() -> Path | None:
    """The lms command-line tool, if LM Studio installed it."""
    found = shutil.which("lms")
    if found:
        return Path(found)
    default = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms")
    return default if default.exists() else None


class LLM:
    def __init__(self, cfg: Config, cache: Cache):
        self.cfg = cfg
        self.cache = cache
        self.base = cfg.llm_base_url
        self.http = requests.Session()   # one kept-alive connection for every call
        self._load_checked = False
        self._model: str | None = None if cfg.llm_model in ("", "auto", "local-model") else cfg.llm_model

    # --- availability ------------------------------------------------------
    def loaded_models(self) -> list[str]:
        try:
            r = self.http.get(f"{self.base}/models", timeout=3)
            r.raise_for_status()
            ids = [m.get("id", "") for m in r.json().get("data", [])]
        except (requests.RequestException, ValueError):
            return []
        return [i for i in ids if i and "embed" not in i.lower()]

    def available(self) -> bool:
        models = self.loaded_models()
        if not models:
            return False
        if self._model is None:
            self._model = models[0]  # config says "local-model": use whatever is loaded
        return True

    def model_loaded(self) -> bool | None:
        """Whether LM Studio has the model loaded; None if it can't say (no /api/v0)."""
        root = self.base.rsplit("/v1", 1)[0]
        try:
            r = self.http.get(f"{root}/api/v0/models", timeout=3)
            r.raise_for_status()
            data = r.json()["data"]
        except (requests.RequestException, ValueError, KeyError):
            return None
        return any(m.get("id") == self._model and m.get("state") == "loaded" for m in data)

    def ensure_loaded(self) -> None:
        """Load the model with llm.load_args if it isn't loaded yet.

        LM Studio lists every downloaded model and loads one on its first request, with
        its own defaults. load_args lets a machine use other settings (say, CPU only).
        A model that is already loaded is left as it is. Checked once per LLM object.
        """
        if self._load_checked or not self.cfg.llm_load_args or not self._model:
            return
        self._load_checked = True
        if self.model_loaded() is not False:
            return
        lms = find_lms()
        if not lms:
            return
        try:
            subprocess.run([str(lms), "load", self._model, "-y", *shlex.split(self.cfg.llm_load_args)],
                           capture_output=True, timeout=300,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired):
            pass   # the first request will still load it, with LM Studio's defaults

    @property
    def model(self) -> str:
        if self._model is None and not self.available():
            raise LLMError(f"LM Studio is not reachable at {self.base}")
        return self._model or ""

    # --- calls -------------------------------------------------------------
    def chat_json(self, system: str, user: str, schema: dict, name: str = "result",
                  max_tokens: int = 1200) -> dict:
        """Chat completion that must return a JSON object matching `schema`."""
        model = self.model
        if self.cfg.llm_prompt_suffix:
            user = f"{user}\n\n{self.cfg.llm_prompt_suffix}"
        request = {"model": model, "system": system, "user": user, "schema": schema,
                   "temperature": self.cfg.llm_temperature}
        key = make_key("llm", request)
        if not self.cfg.refresh:
            hit = self.cache.get_llm(key)
            if hit is not None:
                return json.loads(hit)

        payload = {
            "model": model,
            "temperature": self.cfg.llm_temperature,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": name, "strict": True, "schema": schema}},
        }
        content = self._post(payload)
        if content is None:  # server rejected structured output: retry with plain prompting
            payload.pop("response_format")
            payload["messages"][1]["content"] += "\n\nReply with a single JSON object only."
            content = self._post(payload)
        data = parse_json_object(content or "")
        if data is None:
            raise LLMError(f"LLM did not return valid JSON: {(content or '')[:200]!r}")
        self.cache.put_llm(key, model, json.dumps(request, ensure_ascii=False),
                           json.dumps(data, ensure_ascii=False))
        return data

    def _post(self, payload: dict) -> str | None:
        self.ensure_loaded()   # every real request comes here; cached answers don't
        try:
            r = self.http.post(f"{self.base}/chat/completions", json=payload, timeout=self.cfg.llm_timeout)
        except requests.RequestException as e:
            raise LLMError(f"LM Studio request failed: {e}") from e
        if r.status_code == 400 and "response_format" in payload:
            return None
        if not r.ok:
            raise LLMError(f"LM Studio returned HTTP {r.status_code}: {r.text[:200]}")
        try:
            return r.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError) as e:
            raise LLMError(f"Unexpected LM Studio response: {r.text[:200]}") from e


def parse_json_object(text: str) -> dict | None:
    """Parse a JSON object from model output, tolerating ```json fences and
    <think>...</think> preambles from reasoning models."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except ValueError:
            return None
    return None
