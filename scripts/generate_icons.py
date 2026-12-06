"""Generate exact-dimension PNG icons (16x16, 48x48, 128x128) for the Chrome MV3 extension."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent.parent / "chrome-extension" / "icons"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_icon(size: int) -> None:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = max(1, size // 16)
    radius = max(3, size // 5)

    # Crisp dark-slate optical instrument badge
    draw.rounded_rectangle(
        [pad, pad, size - pad - 1, size - pad - 1],
        radius=radius,
        fill=(19, 27, 36, 255),
        outline=(56, 139, 253, 255),
        width=max(1, size // 28),
    )

    # Twin diverging curves: Cobalt (Run A) + Copper (Run B)
    w = size
    pts_a = [
        (int(w * 0.18), int(w * 0.72)),
        (int(w * 0.42), int(w * 0.56)),
        (int(w * 0.65), int(w * 0.40)),
        (int(w * 0.84), int(w * 0.30)),
    ]
    pts_b = [
        (int(w * 0.18), int(w * 0.72)),
        (int(w * 0.42), int(w * 0.56)),
        (int(w * 0.65), int(w * 0.64)),
        (int(w * 0.84), int(w * 0.72)),
    ]
    stroke = max(2, size // 12)
    draw.line(pts_a, fill=(56, 152, 236, 255), width=stroke, joint="curve")
    draw.line(pts_b, fill=(234, 88, 12, 255), width=stroke, joint="curve")

    # Divergence node dot
    cx, cy = pts_a[1]
    r = max(2, size // 14)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(248, 250, 252, 255))

    out_path = OUT_DIR / f"icon-{size}.png"
    img.save(out_path, format="PNG")
    print(f"Created {out_path} ({size}x{size})")


def main() -> None:
    for s in (16, 48, 128):
        make_icon(s)


if __name__ == "__main__":
    main()
