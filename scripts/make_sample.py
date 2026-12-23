#!/usr/bin/env python3
"""Make the README's sample image from cartoon drawings. No real photos are involved.

Draws two cartoon parents in a few thousand settings (the tiles) and two cartoon children (the
target), then runs montager's own layout and rendering on them. Face recognition is skipped:
the cartoon people are labelled as they are drawn.

Usage: python scripts/make_sample.py [docs/sample.jpg]
"""
from __future__ import annotations

import colorsys
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from montager import build, config  # noqa: E402

COLS, ROWS, TILE, N_TILES, SS = 48, 32, 96, 2400, 3
INK = (45, 35, 35)
LOOKS = {
    "A": {"skin": (232, 188, 158), "hair": (70, 50, 40), "style": "short", "glasses": True, "beard": True},
    "B": {"skin": (246, 206, 182), "hair": (176, 72, 40), "style": "long"},
    "K1": {"skin": (248, 210, 184), "hair": (228, 184, 92), "style": "bunches", "cheeks": True},
    "K2": {"skin": (240, 198, 168), "hair": (84, 58, 42), "style": "curly", "cheeks": True},
}


def disc(d, x, y, r, **kw):
    d.ellipse([x - r, y - r, x + r, y + r], **kw)


def person(d, cx, cy, r, look, shirt):
    """Head and shoulders; (cx, cy) is the middle of the face and r its half-width, in pixels."""
    skin, hair, style = look["skin"], look["hair"], look["style"]
    if style == "long":
        d.ellipse([cx - 1.3 * r, cy - 1.25 * r, cx + 1.3 * r, cy + 2.0 * r], fill=hair)
    if style == "bunches":
        for s in (-1, 1):
            disc(d, cx + s * 1.3 * r, cy - 0.35 * r, 0.5 * r, fill=hair)
    d.ellipse([cx - 1.9 * r, cy + 1.3 * r, cx + 1.9 * r, cy + 4.2 * r], fill=shirt)
    d.rectangle([cx - 0.36 * r, cy + 0.7 * r, cx + 0.36 * r, cy + 1.55 * r],
                fill=tuple(int(c * 0.88) for c in skin))
    for s in (-1, 1):
        disc(d, cx + s * 0.98 * r, cy, 0.2 * r, fill=skin)
    d.ellipse([cx - r, cy - 1.1 * r, cx + r, cy + 1.1 * r], fill=skin)
    if look.get("beard"):
        d.chord([cx - r, cy - 0.5 * r, cx + r, cy + 1.14 * r], 12, 168, fill=hair)
    d.pieslice([cx - 1.06 * r, cy - 1.26 * r, cx + 1.06 * r, cy + 0.12 * r], 180, 360, fill=hair)
    if style == "curly":
        for k in range(7):
            disc(d, cx + (k - 3) * 0.31 * r, cy - 0.95 * r + abs(k - 3) * 0.13 * r, 0.3 * r, fill=hair)
    if look.get("cheeks"):
        for s in (-1, 1):
            disc(d, cx + s * 0.58 * r, cy + 0.32 * r, 0.17 * r, fill=(244, 160, 150))
    for s in (-1, 1):
        disc(d, cx + s * 0.4 * r, cy - 0.08 * r, 0.1 * r, fill=INK)
    w = max(1, round(r * 0.07))
    if look.get("glasses"):
        for s in (-1, 1):
            disc(d, cx + s * 0.4 * r, cy - 0.08 * r, 0.27 * r, outline=INK, width=w)
        d.line([cx - 0.13 * r, cy - 0.08 * r, cx + 0.13 * r, cy - 0.08 * r], fill=INK, width=w)
    d.arc([cx - 0.42 * r, cy + 0.08 * r, cx + 0.42 * r, cy + 0.62 * r], 20, 160,
          fill=(250, 240, 235) if look.get("beard") else INK, width=max(1, round(r * 0.09)))


def colour(rng, s=(0.15, 0.9), v=(0.15, 1.0)):
    r, g, b = colorsys.hsv_to_rgb(rng.random(), rng.uniform(*s), rng.uniform(*v))
    return int(r * 255), int(g * 255), int(b * 255)


def gradient(w, h, top, bottom):
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    a = np.array(top, np.float32) * (1 - t) + np.array(bottom, np.float32) * t
    return Image.fromarray(np.broadcast_to(a, (h, w, 3)).astype(np.uint8).copy())


def scene(rng, n):
    """A simple backdrop: plain wall, sky, outdoors with a horizon, a room, night or a party."""
    kind = rng.choice(["plain", "sky", "outdoors", "outdoors", "room", "night", "party"])
    if kind == "night":
        im = gradient(n, n, (8, 12, 40), (45, 45, 95))
    elif kind in ("sky", "outdoors"):
        im = gradient(n, n, colour(rng, v=(0.5, 1.0)), colour(rng, s=(0.05, 0.5), v=(0.7, 1.0)))
    else:
        im = Image.new("RGB", (n, n), colour(rng))
    d = ImageDraw.Draw(im)
    if kind == "night":
        for _ in range(14):
            disc(d, rng.random() * n, rng.random() * n * 0.6, n * 0.008, fill=(240, 240, 210))
    if kind == "outdoors":
        d.rectangle([0, rng.uniform(0.5, 0.8) * n, n, n], fill=colour(rng, s=(0.2, 0.8), v=(0.3, 0.95)))
    if kind == "room":
        x, y = rng.uniform(0.05, 0.6) * n, rng.uniform(0.05, 0.3) * n
        d.rectangle([x, y, x + 0.3 * n, y + 0.24 * n], fill=colour(rng), outline=INK, width=max(1, n // 60))
        d.rectangle([0, 0.86 * n, n, n], fill=colour(rng, s=(0.2, 0.6), v=(0.2, 0.6)))
    if kind == "party":
        for _ in range(26):
            disc(d, rng.random() * n, rng.random() * n, n * rng.uniform(0.012, 0.03), fill=colour(rng, v=(0.7, 1.0)))
    return im


def tile(rng, n=TILE):
    """One cartoon snapshot of parent A, parent B or both. Returns (image, people)."""
    big = n * SS
    im = scene(rng, big)
    d = ImageDraw.Draw(im)
    who = rng.choices([["A"], ["B"], ["A", "B"]], [4, 4, 2])[0]
    if len(who) == 2:
        r, cx, cy = rng.uniform(0.14, 0.2) * big, rng.uniform(0.45, 0.55) * big, rng.uniform(0.4, 0.55) * big
        left, right = rng.sample(who, 2)
        person(d, cx - 1.2 * r, cy, r, LOOKS[left], colour(rng))
        person(d, cx + 1.2 * r, cy, r, LOOKS[right], colour(rng))
    else:
        r = rng.uniform(0.16, 0.42) * big
        person(d, rng.uniform(0.3, 0.7) * big, rng.uniform(0.38, 0.58) * big, r, LOOKS[who[0]], colour(rng))
    a = np.asarray(im.resize((n, n), Image.LANCZOS)).astype(np.float32) * rng.uniform(0.5, 1.1)
    old = rng.random()
    if old < 0.12:  # an old print: sepia or black and white
        a = a.mean(2, keepdims=True) * np.array([1.07, 0.92, 0.72] if old < 0.08 else [1.0, 1.0, 1.0], np.float32)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), who


def target(w=1440, h=960):
    """Two cartoon children side by side. Returns (image, face boxes as fractions)."""
    W, H = w * 2, h * 2
    im = gradient(W, H, (104, 170, 230), (205, 232, 246))
    d = ImageDraw.Draw(im)
    d.ellipse([-0.3 * W, 0.8 * H, 1.3 * W, 1.7 * H], fill=(112, 176, 88))
    r, cy, boxes = 0.25 * H, 0.46, []
    for key, cx, shirt in (("K1", 0.3, (214, 58, 58)), ("K2", 0.7, (246, 196, 60))):
        person(d, cx * W, cy * H, r, LOOKS[key], shirt)
        boxes.append([cx - r / W, cy - 1.1 * r / H, cx + r / W, cy + 1.1 * r / H])
    return im.resize((w, h), Image.LANCZOS), boxes


def font(size):
    for name in ("Helvetica.ttc", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main(out: Path) -> None:
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        work = root / "data" / "work"
        (work / "tiles").mkdir(parents=True)
        (root / "data" / "raw" / "target").mkdir(parents=True)
        tgt, faces = target()
        tgt.save(root / "data" / "raw" / "target" / "target.png")
        rows = []
        for i in range(N_TILES):
            im, who = tile(rng)
            name = f"{i:05d}.jpg"
            im.save(work / "tiles" / name, quality=95)
            rows.append({"sha": f"{i:064x}", "tile": f"tiles/{name}", "path": f"raw/{who[0]}/{name}",
                         "category": "+".join(who), "people": who, "manual": False, "date": ""})
        (work / "tiles.json").write_text(json.dumps(rows))
        (root / "config.yaml").write_text(yaml.safe_dump({
            "data_dir": "data", "target": "raw/target/target.png",
            "people": {"A": {"label": "Parent A"}, "B": {"label": "Parent B"}},
            "grid": {"cols": COLS, "rows": ROWS, "tile_px": TILE},
            "tint": 0.15, "color_shift": 0.5, "target_faces": faces}))
        cfg = config.load(root / "config.yaml")
        L = build.layout(cfg, COLS, ROWS, 1)
        px, n = 24, 5
        mosaic = Image.fromarray(build.render_image(cfg, L, px, cfg.tint))
        c0, r0 = COLS // 2 - n, round(faces[0][3] * ROWS) - 2  # a chin, both shirts and some sky
        zoom = Image.fromarray(build.render_image(cfg, L, 80, cfg.tint, (c0, r0, c0 + n, r0 + n)))

    pad, lab, side = 20, 34, 400
    fig = Image.new("RGB", (pad * 3 + mosaic.width + side, pad * 2 + lab + mosaic.height), "white")
    d = ImageDraw.Draw(fig)
    f = font(21)
    x2, y = pad * 2 + mosaic.width, pad + lab
    d.text((pad, pad), f"The mosaic: {COLS * ROWS:,} cartoon portraits of two parents, each used once", fill=INK, font=f)
    fig.paste(mosaic, (pad, y))
    box = [pad + c0 * px, y + r0 * px, pad + (c0 + n) * px, y + (r0 + n) * px]
    d.rectangle([b + s for b, s in zip(box, (-3, -3, 3, 3))], outline=(20, 20, 20), width=5)
    d.rectangle(box, outline="white", width=2)
    d.text((x2, pad), "The picture it recreates", fill=INK, font=f)
    small = tgt.resize((side, side * tgt.height // tgt.width), Image.LANCZOS)
    fig.paste(small, (x2, y))
    y2 = y + small.height + pad
    d.text((x2, y2), "Close-up of the outlined square", fill=INK, font=f)
    fig.paste(zoom, (x2, y2 + lab))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out, quality=88, optimize=True)
    print(f"wrote {out} ({fig.width}x{fig.height})")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "docs/sample.jpg"))
