"""Draw assets/claim-verifier.ico (and the window's PNG copy) with the standard library only.

A teal tile with a white page of text lines, one line underlined as the quoted
evidence, and a green check badge (the same badge as Agent Audit Ledger's icon).
Each size is stored as a PNG inside the .ico (supported since Windows Vista).
Run: .venv\\Scripts\\python.exe scripts\\make_icon.py
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
OUT = ASSETS / "claim-verifier.ico"
UI_PNG = ASSETS.parent / "claim_verifier" / "desktop" / "ui" / "icon.png"
TEAL, WHITE, GREEN, INK, MARK = (14, 104, 112), (255, 255, 255), (46, 160, 67), (150, 175, 180), (240, 190, 60)


def draw(n: int) -> list[list[tuple[int, int, int, int]]]:
    px = [[(0, 0, 0, 0)] * n for _ in range(n)]
    s = n / 64.0

    def rect(x0, y0, x1, y1, c, r=0.0):
        for y in range(int(y0 * s), int(y1 * s)):
            for x in range(int(x0 * s), int(x1 * s)):
                cx = min(max(x + .5, (x0 + r) * s), (x1 - r) * s)
                cy = min(max(y + .5, (y0 + r) * s), (y1 - r) * s)
                if (x + .5 - cx) ** 2 + (y + .5 - cy) ** 2 <= (r * s) ** 2 + 1e-9:
                    px[y][x] = (*c, 255)

    def disc(cx, cy, r, c):
        for y in range(max(0, int((cy - r) * s) - 1), min(n, int((cy + r) * s) + 2)):
            for x in range(max(0, int((cx - r) * s) - 1), min(n, int((cx + r) * s) + 2)):
                if (x + .5 - cx * s) ** 2 + (y + .5 - cy * s) ** 2 <= (r * s) ** 2:
                    px[y][x] = (*c, 255)

    rect(2, 2, 62, 62, TEAL, r=10)
    rect(13, 9, 45, 55, WHITE, r=3)                   # the page
    for y, x1 in ((15, 39), (22, 39), (36, 33), (43, 30)):
        rect(18, y, x1, y + 3.5, INK, r=1.5)          # text lines
    rect(18, 29, 39, 32.5, (40, 60, 64), r=1.5)       # the quoted line ...
    rect(18, 33.5, 39, 35, MARK)                      # ... underlined
    disc(47, 47, 12, WHITE)                           # check badge
    disc(47, 47, 10, GREEN)
    for t in range(0, 60):                            # check mark
        f = t / 59
        if f < 0.4:
            x, y = 41 + f / 0.4 * 4.5, 47 + f / 0.4 * 4.5
        else:
            g = (f - 0.4) / 0.6
            x, y = 45.5 + g * 7, 51.5 - g * 9
        disc(x, y, 1.6, WHITE)
    return px


def png(px) -> bytes:
    n = len(px)
    raw = b"".join(b"\x00" + bytes(v for p in row for v in p) for row in px)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main() -> None:
    sizes = (16, 24, 32, 48, 64, 128, 256)
    images = [png(draw(n)) for n in sizes]
    head = struct.pack("<HHH", 0, 1, len(images))
    offset, dirs = 6 + 16 * len(images), b""
    for n, img in zip(sizes, images):
        dirs += struct.pack("<BBBBHHII", n % 256, n % 256, 0, 0, 1, 32, len(img), offset)
        offset += len(img)
    ASSETS.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(head + dirs + b"".join(images))
    UI_PNG.write_bytes(images[sizes.index(128)])                   # for the window header
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
