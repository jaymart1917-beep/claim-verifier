"""Everything the desktop window does that isn't drawing: saving inputs, running
checks in a worker process, history, LM Studio status and local settings.

All app files live under app-data/ (gitignored): inputs/<time>/ for pasted text
and copied files (original name kept, so reports keep it too), runs/<id>/ for each run's reports, history.jsonl for the list.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import requests

from ..config import PACKAGE_ROOT, load_config

ALLOWED = {".md", ".txt", ".pdf"}
LOCAL_CONFIG = "config.local.toml"


def app_data() -> Path:
    """The app's own folder. CLAIM_VERIFIER_APP_DATA overrides it (tests)."""
    return Path(os.environ.get("CLAIM_VERIFIER_APP_DATA") or PACKAGE_ROOT / "app-data")


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]


def safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(name).name).strip("-.") or "report"
    return stem[:80]


# --- inputs ----------------------------------------------------------------------
def _input_dir() -> Path:
    folder = app_data() / "inputs" / _stamp()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_pasted(text: str) -> Path:
    """Write pasted report text to app-data/inputs/ and return the file."""
    if not text.strip():
        raise ValueError("The pasted text is empty.")
    path = _input_dir() / "pasted-report.md"
    path.write_text(text, encoding="utf-8")
    return path


def save_upload(source: str | Path) -> Path:
    """Copy a chosen or dropped report into app-data/inputs/ and return the copy."""
    source = Path(source)
    if source.suffix.lower() not in ALLOWED:
        raise ValueError(f"Use a .md, .txt or .pdf file (got {source.suffix or 'no extension'}).")
    if not source.is_file():
        raise FileNotFoundError(f"File not found: {source}")
    path = _input_dir() / safe_name(source.name)
    shutil.copy2(source, path)
    return path


def save_upload_bytes(name: str, data: bytes) -> Path:
    """Same as save_upload, for a file the window read itself (drag and drop)."""
    if Path(name).suffix.lower() not in ALLOWED:
        raise ValueError(f"Use a .md, .txt or .pdf file (got {Path(name).suffix or 'no extension'}).")
    path = _input_dir() / safe_name(name)
    path.write_bytes(data)
    return path


# --- history -------------------------------------------------------------------------
@dataclass
class Run:
    id: str
    name: str                     # what the user checked: a file name or "Pasted text"
    input: str
    created: str                  # ISO time
    use_cache: bool = True
    use_llm: bool = True
    second_opinion: bool = True
    status: str = "running"       # running | done | failed | cancelled
    score: float | None = None
    claims: int = 0
    counts: dict = field(default_factory=dict)
    model: str = ""
    seconds: float | None = None
    md: str | None = None
    html: str | None = None
    error: str = ""

    @property
    def run_dir(self) -> Path:
        return app_data() / "runs" / self.id


def _history_file() -> Path:
    return app_data() / "history.jsonl"


def save_run(run: Run) -> None:
    """Append the run's latest state. The last line for an id wins."""
    f = _history_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(run), ensure_ascii=False) + "\n")


def list_runs() -> list[Run]:
    """Finished runs, newest first. Unreadable lines are skipped."""
    f = _history_file()
    if not f.exists():
        return []
    latest: dict[str, Run] = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            data = json.loads(line)
            latest[data["id"]] = Run(**{k: v for k, v in data.items() if k in Run.__dataclass_fields__})
        except (ValueError, KeyError, TypeError):
            continue
    runs = [r for r in latest.values() if r.status != "running"]
    return sorted(runs, key=lambda r: r.created, reverse=True)


def get_run(run_id: str) -> Run | None:
    return next((r for r in list_runs() if r.id == run_id), None)


# --- running a check ------------------------------------------------------------------
def _worker_python() -> str:
    """python.exe next to the running interpreter (pythonw.exe has no stdout)."""
    exe = Path(sys.executable)
    console = exe.with_name("python.exe")
    return str(console if exe.name.lower() == "pythonw.exe" and console.exists() else exe)


class CheckRun:
    """A check running in a worker process. Read progress with events()."""

    def __init__(self, input_path: Path, name: str, use_cache: bool = True, use_llm: bool = True,
                 extra_args: list[str] | None = None, module: str = "claim_verifier.desktop.worker",
                 second_opinion: bool = True):
        self.run = Run(id=_stamp(), name=name, input=str(input_path), created=datetime.now().isoformat(),
                       use_cache=use_cache, use_llm=use_llm, second_opinion=second_opinion)
        self.run.run_dir.mkdir(parents=True, exist_ok=True)
        args = [_worker_python(), "-m", module,
                "--input", str(input_path), "--out", str(self.run.run_dir)]
        args += [] if use_cache else ["--refresh"]
        args += [] if use_llm else ["--no-llm"]
        args += [] if second_opinion else ["--no-second-opinion"]
        args += extra_args or []
        self._q: queue.Queue = queue.Queue()
        self.cancelled = False
        self.proc = subprocess.Popen(
            args, cwd=str(PACKAGE_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        save_run(self.run)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        final = None
        for raw in self.proc.stdout:
            try:
                event = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if event.get("type") in ("done", "error"):
                final = event
            self._q.put(event)
        code = self.proc.wait()
        err = self.proc.stderr.read().decode("utf-8", errors="replace").strip()
        r = self.run
        if self.cancelled:
            r.status = "cancelled"
        elif final and final["type"] == "done":
            r.status = "done"
            for k in ("score", "claims", "counts", "model", "seconds", "md", "html"):
                setattr(r, k, final.get(k))
        else:
            r.status = "failed"
            r.error = (final or {}).get("message") or err[-500:] or f"worker exited with code {code}"
        save_run(r)
        self._q.put({"type": "finished", "status": r.status, "run": asdict(r)})

    def events(self) -> list[dict]:
        """Events received since the last call."""
        out = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                return out

    def cancel(self) -> None:
        """Stop the worker now. The cache keeps whatever was already fetched."""
        if self.proc.poll() is None:
            self.cancelled = True
            self.proc.terminate()

    @property
    def running(self) -> bool:
        return self.proc.poll() is None


# --- LM Studio ------------------------------------------------------------------------
@dataclass
class LMStatus:
    up: bool
    base_url: str
    configured: str               # llm.model from the config
    loaded: list[str]             # LLMs loaded in memory (embedding models left out)
    available: list[str]          # LLMs LM Studio can load
    message: str

    @property
    def ready(self) -> bool:
        return self.up and bool(self.loaded) and (self.configured in self.loaded or not self.configured)


def lmstudio_status(base_url: str | None = None, model: str | None = None, timeout: float = 2.0) -> LMStatus:
    cfg = load_config()
    base = (base_url or cfg.llm_base_url).rstrip("/")
    configured = cfg.llm_model if model is None else model
    configured = "" if configured in ("auto", "local-model") else configured
    root = base[:-3] if base.endswith("/v1") else base
    try:
        r = requests.get(f"{root}/api/v0/models", timeout=timeout)       # has load state
        if r.ok:
            models = [m for m in r.json().get("data", []) if m.get("type") in ("llm", "vlm")]
            loaded = [m["id"] for m in models if m.get("state") == "loaded"]
            available = [m["id"] for m in models]
        else:                                                              # older LM Studio
            r = requests.get(f"{base}/models", timeout=timeout)
            r.raise_for_status()
            available = [m["id"] for m in r.json().get("data", []) if "embed" not in m["id"].lower()]
            loaded = available
    except (requests.RequestException, ValueError, KeyError):
        return LMStatus(False, base, configured, [], [], f"LM Studio is not running at {base}.")
    if not loaded:
        msg = "LM Studio is running, but no model is loaded."
    elif configured and configured not in loaded:
        msg = f"LM Studio is running, but {configured} is not loaded (loaded: {', '.join(loaded)})."
    else:
        msg = f"LM Studio is running with {configured or loaded[0]}."
    return LMStatus(True, base, configured, loaded, available, msg)


def find_lms() -> Path | None:
    from claim_verifier.llm import find_lms as _find
    return _find()


def run_lms(*args: str, timeout: float = 60) -> tuple[bool, str]:
    lms = find_lms()
    if not lms:
        return False, "The lms command was not found. Start LM Studio and turn on its local server."
    try:
        p = subprocess.run([str(lms), *args], capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace",
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"lms {' '.join(args)} failed: {e}"
    return p.returncode == 0, (p.stdout + p.stderr).strip()


def start_lm_server() -> tuple[bool, str]:
    return run_lms("server", "start")


def load_model(model: str) -> tuple[bool, str]:
    """Load the model with the same llm.load_args the checks use."""
    import shlex
    return run_lms("load", model, "--yes", *shlex.split(load_config().llm_load_args), timeout=300)


# --- settings ------------------------------------------------------------------------
def local_config_path() -> Path:
    return PACKAGE_ROOT / LOCAL_CONFIG


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)   # a JSON string is a valid TOML basic string
    raise TypeError(f"can't write {type(v).__name__} to TOML")


def dump_toml(data: dict) -> str:
    """TOML for a dict of tables holding str/int/float/bool values."""
    lines: list[str] = []
    top = {k: v for k, v in data.items() if not isinstance(v, dict)}
    for k, v in top.items():
        lines.append(f"{k} = {_toml_value(v)}")
    for table, values in data.items():
        if isinstance(values, dict):
            if lines:
                lines.append("")
            lines.append(f"[{table}]")
            lines += [f"{k} = {_toml_value(v)}" for k, v in values.items() if not isinstance(v, dict)]
    return "\n".join(lines) + "\n"


@dataclass
class Settings:
    model: str
    contact_email: str
    cache_path: str


def get_settings() -> Settings:
    cfg = load_config()
    return Settings(cfg.llm_model, cfg.contact_email, str(cfg.cache_path))


def save_settings(model: str, contact_email: str, cache_path: str, path: Path | None = None) -> Path:
    """Write the three settings into config.local.toml, keeping every other key in it."""
    path = path or local_config_path()
    data = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    email = contact_email.strip()
    if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise ValueError("That doesn't look like an email address.")
    if not model.strip():
        raise ValueError("Enter a model name, as LM Studio shows it (for example qwen/qwen3-8b).")
    data.setdefault("llm", {})["model"] = model.strip()
    data.setdefault("general", {})["contact_email"] = email
    if cache_path.strip():
        data["general"]["cache_path"] = cache_path.strip()
    header = "# Personal settings, merged over config.toml. Gitignored: never commit this file.\n\n"
    path.write_text(header + dump_toml(data), encoding="utf-8")
    return path


# --- results ------------------------------------------------------------------------------

def report_for_display(run_id: str) -> tuple[Run, str]:
    """The run and its HTML report, ready to show in an iframe (srcdoc).

    A srcdoc page resolves relative links against the app page, so "#claim-3" would
    load the app inside the frame. A base of about:srcdoc keeps those jumps in the report.
    """
    run = get_run(run_id)
    if run is None:
        raise ValueError("That run isn't in the history.")
    if run.status != "done" or not run.html:
        raise ValueError(f"This run has no report (it {run.status}).")
    path = Path(run.html)
    if not path.exists():
        raise ValueError(f"The report is no longer on disk: {path}")
    html = path.read_text(encoding="utf-8")
    return run, html.replace("<head>", '<head><base href="about:srcdoc">', 1)


def export_report(run_id: str, kind: str, dest: str | Path) -> Path:
    """Copy a run's .md or .html report to dest."""
    if kind not in ("md", "html"):
        raise ValueError(f"Unknown report kind: {kind}")
    run = get_run(run_id)
    src = Path(getattr(run, kind) or "") if run else None
    if not src or not src.is_file():
        raise ValueError("This run's report is no longer on disk.")
    dest = Path(dest)
    shutil.copyfile(src, dest)
    return dest
