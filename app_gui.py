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
import json
import sys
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


def focus_running_instance() -> bool:
    """True if the app is already open (a second double-click): bring it forward."""
    try:
        k32, u32 = ctypes.windll.kernel32, ctypes.windll.user32
        k32.CreateMutexW.restype = ctypes.c_void_p
        focus_running_instance.mutex = k32.CreateMutexW(None, False, f"Local\\{APP_ID}")  # held until exit
        if k32.GetLastError() != 183:                    # ERROR_ALREADY_EXISTS
            return False
        hwnd = u32.FindWindowW(None, TITLE)
        if hwnd:
            u32.ShowWindow(hwnd, 9)                      # SW_RESTORE
            u32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        return False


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

    def app_info(self) -> dict:
        from claim_verifier import __version__
        return {"title": TITLE, "version": __version__}


def main() -> None:
    try:   # own taskbar button and icon instead of Python's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except Exception:
        pass
    if focus_running_instance():
        return
    try:
        import webview
        api = Api()
        window = webview.create_window(TITLE, str(UI), js_api=api, width=1180, height=820,
                                       min_size=(860, 600), background_color="#ffffff")
        api._window = window
        window.events.shown += lambda: set_window_icon(window)
        # Private mode: a fresh browser data folder per run, so a crashed run can't lock the next one.
        webview.start(private_mode=True)
    except Exception as e:   # no console under pythonw: say what happened, then exit
        log_error("startup", e)
        message_box(f"The app could not start:\n\n{e}\n\nDetails are in app-data\\errors.log.")


if __name__ == "__main__":
    main()
