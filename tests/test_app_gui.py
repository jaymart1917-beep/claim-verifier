"""Desktop launcher pieces that don't need a window: icon, shortcut script, API."""

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_icon_holds_every_size_as_png():
    data = (ROOT / "assets" / "claim-verifier.ico").read_bytes()
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind) == (0, 1) and count == 7
    sizes = []
    for i in range(count):
        w, h, _, _, _, bpp, length, offset = struct.unpack("<BBBBHHII", data[6 + 16 * i: 22 + 16 * i])
        assert data[offset:offset + 8] == b"\x89PNG\r\n\x1a\n" and bpp == 32
        assert offset + length <= len(data)
        sizes.append(w or 256)
    assert sizes == [16, 24, 32, 48, 64, 128, 256]
    assert (ROOT / "claim_verifier" / "desktop" / "ui" / "icon.png").read_bytes()[:4] == b"\x89PNG"


def test_shortcut_script_starts_pythonw_with_the_icon():
    ps = (ROOT / "scripts" / "install_shortcuts.ps1").read_text(encoding="utf-8")
    assert "'.venv\\Scripts\\pythonw.exe'" in ps and "'app_gui.py'" in ps
    assert "'assets\\claim-verifier.ico'" in ps and "'Claim Verifier.lnk'" in ps
    assert "GetFolderPath('Desktop')" in ps and "GetFolderPath('Programs')" in ps and "$Remove" in ps


def test_api_has_no_public_non_method_attributes():
    """pywebview walks every public attribute of the API object; a stored window froze it."""
    import app_gui
    api = app_gui.Api()
    api._window = object()
    public = [n for n in vars(api) if not n.startswith("_")]
    assert public == []
    assert api.app_info()["title"] == "Claim Verifier"
