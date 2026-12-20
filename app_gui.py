"""Claim Verifier: a desktop window over the claim-verifier pipeline (pywebview).

Run it without a console window:

    .venv\\Scripts\\pythonw.exe app_gui.py

The window is HTML (claim_verifier/desktop/ui/) shown in Windows' built-in
WebView2, so the verification report renders exactly as in a browser. Every
operation goes through claim_verifier.desktop.service; checks run in a worker
process, so the window never freezes and Cancel stops a check at once.
Startup errors go to a message box and to app-data/errors.log.
"""

from __future__ import annotations

import ctypes
import os
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

TITLE = "Claim Verifier"
ICON = ROOT / "assets" / "claim-verifier.ico"
UI = ROOT / "claim_verifier" / "desktop" / "ui" / "index.html"
APP_ID = "ClaimVerifier.Desktop"


def log_error(where: str, exc: BaseException) -> None:
    """Append a JSON line to app-data/errors.log. Never raises."""
    try:
        from claim_verifier.desktop.service import app_data
        path = app_data() / "errors.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "source": "app_gui", "where": where,
               "error": f"{type(exc).__name__}: {exc}",
               "traceback": "".join(traceback.format_exception(exc))[-4000:]}
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    except Exception:
        pass


def message_box(text: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(None, text, TITLE, 0x10)     # MB_ICONERROR
    except Exception:
        pass


def claim_instance(create, find_window, focus, is_open=lambda hwnd: True, sleep=time.sleep,
                   timeout: float = 8.0, settle: float = 1.0) -> bool:
    """True if this process should open the window.

    create() takes the one-per-user lock and says whether it got it. If another copy
    holds it, wait: a copy that is still closing lets go within a few seconds (then
    start), and one that is starting shows its window (then bring it forward). A window
    found while its copy is closing goes away within the settle time, so it is only
    brought forward if it is still open after that. If neither happens, start anyway
    rather than doing nothing.
    """
    waited = 0.0
    while True:
        if create():
            return True
        hwnd = find_window()
        if hwnd:
            sleep(settle)
            waited += settle
            if is_open(hwnd):
                focus(hwnd)
                return False
            continue
        if waited >= timeout:
            return True
        sleep(0.25)
        waited += 0.25


class _Win32Instance:
    """The Windows side of claim_instance: a named mutex and the app's window."""

    def __init__(self):
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)   # reliable GetLastError
        self.u32 = ctypes.windll.user32
        self.k32.CreateMutexW.restype = ctypes.c_void_p
        self.k32.CloseHandle.argtypes = [ctypes.c_void_p]
        self.handle = None                                           # held until exit

    def create(self) -> bool:
        if self.handle:
            self.k32.CloseHandle(self.handle)                        # or our own handle keeps it alive
        self.handle = self.k32.CreateMutexW(None, False, f"Local\\{APP_ID}")
        return ctypes.get_last_error() != 183                        # ERROR_ALREADY_EXISTS

    def find_window(self) -> int:
        hwnd = self.u32.FindWindowW(None, TITLE)
        if not hwnd:
            return 0
        cls = ctypes.create_unicode_buffer(256)
        self.u32.GetClassNameW(hwnd, cls, 256)
        return hwnd if cls.value.startswith("WindowsForms10") else 0   # pywebview's window, not a stray title

    def is_open(self, hwnd: int) -> bool:
        return bool(self.u32.IsWindow(hwnd) and self.u32.IsWindowVisible(hwnd))

    def focus(self, hwnd: int) -> None:
        self.u32.ShowWindow(hwnd, 9)                                 # SW_RESTORE
        self.u32.SetForegroundWindow(hwnd)


_instance: _Win32Instance | None = None


def should_start() -> bool:
    global _instance
    try:
        _instance = _Win32Instance()
        return claim_instance(_instance.create, _instance.find_window, _instance.focus, _instance.is_open)
    except Exception as e:                                           # never block the app on this
        log_error("single instance", e)
        return True


def set_window_icon(window) -> None:
    """pywebview's Windows backend has no icon option: set it on the WinForms form."""
    try:
        import clr  # noqa: F401  (pythonnet, installed with pywebview)
        from System import Action
        from System.Drawing import Icon
        form = window.native
        # BeginInvoke, not Invoke: this handler may run while the form's thread waits on it.
        form.BeginInvoke(Action(lambda: setattr(form, "Icon", Icon(str(ICON)))))
    except Exception as e:
        log_error("set_window_icon", e)


class Api:
    """Methods the page calls as window.pywebview.api.<name>(...).

    pywebview exposes every public attribute to the page and walks into it, so
    anything that isn't an API method must start with an underscore."""

    def __init__(self):
        self._window = None
        self._run = None

    def app_info(self) -> dict:
        from claim_verifier import __version__
        return {"title": TITLE, "version": __version__}

    # --- LM Studio -----------------------------------------------------------------
    def lm_status(self) -> dict:
        from claim_verifier.desktop import service
        st = service.lmstudio_status()
        return {"up": st.up, "ready": st.ready, "message": st.message, "configured": st.configured,
                "model": st.configured or (st.loaded[0] if st.loaded else ""), "loaded": st.loaded,
                "models": sorted(set(st.available) | set(st.loaded)),
                "lms": service.find_lms() is not None}

    def lm_start(self) -> dict:
        from claim_verifier.desktop import service
        ok, msg = service.start_lm_server()
        return {"ok": ok, "message": msg}

    def lm_load(self) -> dict:
        from claim_verifier.desktop import service
        st = service.lmstudio_status()
        ok, msg = service.load_model(st.configured) if st.configured else (False, "No model is set in Settings.")
        return {"ok": ok, "message": msg}

    # --- choosing a report -------------------------------------------------------------
    def browse(self) -> dict | None:
        import webview
        picked = self._window.create_file_dialog(webview.FileDialog.OPEN,
                                                 file_types=("Reports (*.md;*.txt;*.pdf)", "All files (*.*)"))
        if not picked:
            return None
        path = Path(picked[0] if isinstance(picked, (list, tuple)) else picked)
        return {"path": str(path), "name": path.name}

    def prepare_input(self, source: dict) -> dict:
        """Save the chosen file, dropped file or pasted text under app-data/inputs."""
        import base64
        from claim_verifier.desktop import service
        try:
            kind = source.get("kind")
            if kind == "paste":
                path, name = service.save_pasted(source.get("text", "")), "Pasted text"
            elif kind == "path":
                path, name = service.save_upload(source["path"]), Path(source["path"]).name
            elif kind == "bytes":
                path = service.save_upload_bytes(source["name"], base64.b64decode(source["data"]))
                name = source["name"]
            else:
                raise ValueError("Choose a file or paste a report.")
        except (ValueError, OSError, KeyError) as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "path": str(path), "name": name, "saved": str(path.relative_to(ROOT))}

    # --- running a check ---------------------------------------------------------------
    def start_check(self, source: dict, use_cache: bool = True, use_llm: bool = True,
                    second_opinion: bool = True) -> dict:
        from claim_verifier.desktop import service
        if self._run is not None and self._run.running:
            return {"ok": False, "error": "A check is already running."}
        prep = self.prepare_input(source)
        if not prep["ok"]:
            return prep
        try:
            self._run = service.CheckRun(Path(prep["path"]), prep["name"], use_cache=bool(use_cache),
                                         use_llm=bool(use_llm), second_opinion=bool(second_opinion))
        except OSError as e:
            log_error("start_check", e)
            return {"ok": False, "error": f"Could not start the check: {e}"}
        return {"ok": True, "id": self._run.run.id, "name": prep["name"], "saved": prep["saved"]}

    def poll(self) -> list[dict]:
        """Progress events since the last call."""
        return self._run.events() if self._run is not None else []

    def cancel(self) -> dict:
        if self._run is not None and self._run.running:
            self._run.cancel()
            return {"ok": True}
        return {"ok": False}

    # --- results and history -------------------------------------------------------------
    def history(self) -> list[dict]:
        from dataclasses import asdict
        from claim_verifier.desktop import service
        return [asdict(r) | {"has_report": r.status == "done" and bool(r.html) and Path(r.html).exists()}
                for r in service.list_runs()]

    def open_report(self, run_id: str) -> dict:
        from dataclasses import asdict
        from claim_verifier.desktop import service
        try:
            run, html = service.report_for_display(run_id)
        except (ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "run": asdict(run), "html": html}

    def open_folder(self, run_id: str) -> dict:
        from claim_verifier.desktop import service
        run = service.get_run(run_id)
        if run is None or not run.run_dir.exists():
            return {"ok": False, "error": "This run's folder is no longer on disk."}
        os.startfile(run.run_dir)
        return {"ok": True}

    def export_report(self, run_id: str, kind: str) -> dict:
        import webview
        from claim_verifier.desktop import service
        run = service.get_run(run_id)
        src = getattr(run, kind, None) if run and kind in ("md", "html") else None
        if not src:
            return {"ok": False, "error": "This run has no report to export."}
        label = "Markdown (*.md)" if kind == "md" else "Web page (*.html)"
        picked = self._window.create_file_dialog(webview.FileDialog.SAVE, save_filename=Path(src).name,
                                                 file_types=(label, "All files (*.*)"))
        if not picked:
            return {"ok": False, "cancelled": True}
        try:
            dest = service.export_report(run_id, kind, picked[0] if isinstance(picked, (list, tuple)) else picked)
        except (ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "path": str(dest)}

    # --- settings --------------------------------------------------------------------
    def get_settings(self) -> dict:
        from claim_verifier.desktop import service
        st = service.get_settings()
        cache = Path(st.cache_path)
        return {"model": st.model, "contact_email": st.contact_email, "cache_path": st.cache_path,
                "cache_mb": round(cache.stat().st_size / 1e6, 1) if cache.is_file() else None,
                "file": service.local_config_path().name}

    def browse_cache_folder(self, current: str) -> str | None:
        import webview
        picked = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        if not picked:
            return None
        folder = picked[0] if isinstance(picked, (list, tuple)) else picked
        return str(Path(folder) / (Path(current).name or "claim_verifier.sqlite"))

    def save_settings(self, model: str, contact_email: str, cache_path: str) -> dict:
        from claim_verifier.desktop import service
        current = service.get_settings().cache_path
        changed = cache_path.strip() and Path(cache_path.strip()).resolve() != Path(current).resolve()
        try:
            path = service.save_settings(model, contact_email, cache_path.strip() if changed else "")
        except (ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "file": path.name}

    def _shutdown(self) -> None:
        """Window closing: don't leave a worker running."""
        if self._run is not None and self._run.running:
            self._run.cancel()


def main() -> None:
    try:   # own taskbar button and icon instead of Python's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except Exception:
        pass
    if not should_start():
        return
    try:
        import webview
        api = Api()
        window = webview.create_window(TITLE, str(UI), js_api=api, width=1180, height=820,
                                       min_size=(860, 600), background_color="#ffffff")
        api._window = window
        window.events.shown += lambda: set_window_icon(window)
        window.events.closing += api._shutdown
        # Private mode: a fresh browser data folder per run, so a crashed run can't lock the next one.
        webview.start(private_mode=True)
    except Exception as e:   # no console under pythonw: say what happened, then exit
        log_error("startup", e)
        message_box(f"The app could not start:\n\n{e}\n\nDetails are in app-data\\errors.log.")


if __name__ == "__main__":
    main()
