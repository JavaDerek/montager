"""Stage 3/4: lay out the mosaic, render previews and the print file."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import match
from .config import Config
from .imageio import load_rgb


# ---------- target ----------

def prepare_target(cfg: Config, cols: int, rows: int):
    """Target cropped to the grid's aspect ratio (keeping the faces), its face boxes as cell
    fractions, at analysis resolution (cols*sub x rows*sub*... large enough for features)."""
    rgb = load_rgb(cfg.target)
    h, w = rgb.shape[:2]
    faces = _target_faces(cfg, rgb)
    aspect = cols / rows
    if w / h > aspect:          # too wide: crop width around the faces
        nw = int(round(h * aspect))
        cx = np.mean([(f[0] + f[2]) / 2 for f in faces]) * w if faces else w / 2
        x0 = int(np.clip(cx - nw / 2, 0, w - nw))
        rgb = rgb[:, x0:x0 + nw]
        faces = [[(f[0] * w - x0) / nw, f[1], (f[2] * w - x0) / nw, f[3]] for f in faces]
    else:                       # too tall: crop height
        nh = int(round(w / aspect))
        cy = np.mean([(f[1] + f[3]) / 2 for f in faces]) * h if faces else h / 2
        y0 = int(np.clip(cy - nh / 2, 0, h - nh))
        rgb = rgb[y0:y0 + nh]
        faces = [[f[0], (f[1] * h - y0) / nh, f[2], (f[3] * h - y0) / nh] for f in faces]
    return rgb, faces


def _target_faces(cfg, rgb):
    if cfg.target_faces:
        return [list(map(float, f)) for f in cfg.target_faces]
    from .faces import FaceEngine
    eng = FaceEngine(cfg.root / "models")
    h, w = rgb.shape[:2]
    found = [f for f in eng.detect(rgb) if f["score"] > 0.8]
    found.sort(key=lambda f: -f["box"][3])
    big = [f for f in found if f["box"][3] > 0.4 * found[0]["box"][3]] if found else []
    return [[f["box"][0] / w, f["box"][1] / h, (f["box"][0] + f["box"][2]) / w, (f["box"][1] + f["box"][3]) / h] for f in big]


def tone_match(rgb: np.ndarray, tile_col: np.ndarray) -> np.ndarray:
    """Remap the image's L* so its distribution matches the tiles' mean L* distribution
    (analysis copy only): dark target areas then pick the darkest tiles, light areas the lightest."""
    lab = match.lab(rgb)
    L = lab[..., 0]
    tile_L = np.sort(tile_col.reshape(len(tile_col), -1, 3)[:, :, 0].mean(1))
    q = np.linspace(0, 1, 101)
    src = np.quantile(L, q)
    dst = np.quantile(tile_L, q)
    lab[..., 0] = np.interp(L, src, dst)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def cell_weights(faces, cols, rows, extra):
    """1 everywhere, 1+extra in cells overlapping a face box grown by 25%."""
    wts = np.ones(cols * rows, np.float32)
    for x0, y0, x1, y1 in faces:
        gx, gy = (x1 - x0) * 0.25, (y1 - y0) * 0.25
        for r in range(rows):
            for c in range(cols):
                cx0, cy0, cx1, cy1 = c / cols, r / rows, (c + 1) / cols, (r + 1) / rows
                if cx1 > x0 - gx and cx0 < x1 + gx and cy1 > y0 - gy and cy0 < y1 + gy:
                    wts[r * cols + c] = 1 + extra
    return wts


# ---------- tiles ----------

def load_tiles(cfg: Config):
    rows = json.loads((cfg.work / "tiles.json").read_text())
    cache = cfg.work / "tile_features.npz"
    shas = [r["sha"] for r in rows]
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["shas"]) == shas and int(z["sub"]) == cfg.grid.sub:
            return rows, z["col"], z["str"]
    col, st = [], []
    for r in rows:
        im = cv2.cvtColor(cv2.imread(str(cfg.work / r["tile"])), cv2.COLOR_BGR2RGB)
        c, s = match.features(im, cfg.grid.sub)
        col.append(c); st.append(s)
    col, st = np.stack(col), np.stack(st)
    np.savez(cache, shas=np.array(shas), sub=cfg.grid.sub, col=col, str=st)
    return rows, col, st


# ---------- layout ----------

def layout(cfg: Config, cols: int, rows: int, max_uses: int):
    tiles, tcol, tstr = load_tiles(cfg)
    target, faces = prepare_target(cfg, cols, rows)
    k = 16  # analysis pixels per cell side
    tgt = cv2.resize(target, (cols * k, rows * k), interpolation=cv2.INTER_AREA)
    if cfg.tone_match:
        tgt = tone_match(tgt, tcol)
    cells = match.grid_cells(tgt, cols, rows)
    feats = [match.features(c, cfg.grid.sub) for c in cells]
    ccol = np.stack([f[0] for f in feats]); cstr = np.stack([f[1] for f in feats])
    wts = cell_weights(faces, cols, rows, cfg.weights.face_region)
    both = np.array([1.0 if len(t["people"]) >= 2 else 0.0 for t in tiles], np.float32)
    raw = match.cost_matrix(ccol, cstr, tcol, tstr, np.ones_like(wts), cfg.weights.structure, np.zeros(len(tiles), np.float32))
    bonus = both * cfg.weights.both_bonus * float(np.median(raw))
    cost = match.cost_matrix(ccol, cstr, tcol, tstr, wts, cfg.weights.structure, bonus)
    positions = np.array([[c, r] for r in range(rows) for c in range(cols)], np.float32)
    by_path = {t["path"]: i for i, t in enumerate(tiles)}
    fixed = {}
    for p in cfg.pins:
        if p.file not in by_path:
            raise ValueError(f"pinned file not among accepted tiles: {p.file}")
        if not (0 <= p.col < cols and 0 <= p.row < rows):
            raise ValueError(f"pin outside grid: {p}")
        fixed[p.row * cols + p.col] = by_path[p.file]
    res = match.assign(cost, max_uses, positions, cfg.reuse.min_repeat_distance, fixed)
    return {"tiles": tiles, "assign": res, "target": target, "faces": faces, "cols": cols, "rows": rows,
            "positions": positions, "cost": cost}


def plan(cfg: Config):
    """Grid and reuse to use: the configured grid with unique tiles if there are enough, else
    the configured grid with reuse. Returns (cols, rows, max_uses)."""
    n_tiles = len(json.loads((cfg.work / "tiles.json").read_text()))
    cols, rows = cfg.grid.cols, cfg.grid.rows
    need = cols * rows
    uses = max(cfg.reuse.max_uses, math.ceil(need / max(1, n_tiles)))
    return cols, rows, uses


# ---------- render ----------

def _shift_tile(tile: np.ndarray, cell_mean_lab: np.ndarray, amount: float) -> np.ndarray:
    """Move a tile's mean Lab colour `amount` of the way to the cell's mean, keeping its detail."""
    lab = match.lab(tile)
    lab += amount * (cell_mean_lab - lab.reshape(-1, 3).mean(0))
    lab[..., 0] = np.clip(lab[..., 0], 0, 100)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255, 0, 255).astype(np.uint8)


def render_image(cfg: Config, L: dict, tile_px: int, tint: float, region=None, shift: float | None = None) -> np.ndarray:
    """Composite at tile_px per cell. region=(c0, r0, c1, r1) renders just that block of cells.
    shift (0..1, default cfg.color_shift) nudges each tile's mean colour toward its cell."""
    cols, rows = L["cols"], L["rows"]
    c0, r0, c1, r1 = region or (0, 0, cols, rows)
    shift = cfg.color_shift if shift is None else shift
    if shift > 0:
        th, tw = L["target"].shape[:2]
        small = cv2.resize(L["target"], (cols, rows), interpolation=cv2.INTER_AREA)
        cell_lab = match.lab(small)
    out = np.zeros(((r1 - r0) * tile_px, (c1 - c0) * tile_px, 3), np.uint8)
    cache = {}
    for r in range(r0, r1):
        for c in range(c0, c1):
            t = int(L["assign"][r * cols + c])
            if t not in cache:
                im = cv2.cvtColor(cv2.imread(str(cfg.work / L["tiles"][t]["tile"])), cv2.COLOR_BGR2RGB)
                cache[t] = cv2.resize(im, (tile_px, tile_px), interpolation=cv2.INTER_AREA if tile_px < im.shape[0] else cv2.INTER_CUBIC)
            im = _shift_tile(cache[t], cell_lab[r, c], shift) if shift > 0 else cache[t]
            out[(r - r0) * tile_px:(r - r0 + 1) * tile_px, (c - c0) * tile_px:(c - c0 + 1) * tile_px] = im
    if tint > 0:
        th, tw = L["target"].shape[:2]
        sx, sy = tw / cols, th / rows
        crop = L["target"][int(r0 * sy):int(r1 * sy), int(c0 * sx):int(c1 * sx)]
        over = cv2.resize(crop, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
        out = cv2.addWeighted(out, 1 - tint, over, tint, 0)
    return out


def face_region(L, pad=2):
    cols, rows = L["cols"], L["rows"]
    if not L["faces"]:
        return (cols // 4, rows // 4, 3 * cols // 4, 3 * rows // 4)
    x0 = min(f[0] for f in L["faces"]); y0 = min(f[1] for f in L["faces"])
    x1 = max(f[2] for f in L["faces"]); y1 = max(f[3] for f in L["faces"])
    return (max(0, int(x0 * cols) - pad), max(0, int(y0 * rows) - pad),
            min(cols, int(math.ceil(x1 * cols)) + pad), min(rows, int(math.ceil(y1 * rows)) + pad))


def _save(path: Path, rgb: np.ndarray, q=90):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])


def preview(cfg: Config, tints: list[float], small: bool = False, grid: tuple[int, int] | None = None,
            tag_prefix: str = "", shift: float = 0.0) -> None:
    if grid:
        n_tiles = len(json.loads((cfg.work / "tiles.json").read_text()))
        cols, rows = grid
        uses = max(cfg.reuse.max_uses, math.ceil(cols * rows / n_tiles))
    elif small:
        n_tiles = len(json.loads((cfg.work / "tiles.json").read_text()))
        cols, rows = max(4, cfg.grid.cols // 5), max(4, cfg.grid.rows // 5)
        uses = max(1, math.ceil(cols * rows / n_tiles))
    else:
        cols, rows, uses = plan(cfg)
    L = layout(cfg, cols, rows, uses)
    _report_layout(L, uses)
    out = cfg.out / "preview"
    reg = face_region(L)
    for t in tints:
        tag = f"{tag_prefix}{'small_' if small else ''}tint{int(round(t * 100)):02d}"
        if shift:
            tag += f"_shift{int(round(shift * 100)):02d}"
        _save(out / f"{tag}_full.jpg", render_image(cfg, L, 40 if not small else 60, t, shift=shift))
        _save(out / f"{tag}_faces.jpg", render_image(cfg, L, 120, t, reg, shift=shift))
    np.save(out / f"{tag_prefix}{'small_' if small else ''}assign.npy", L["assign"])
    print(f"previews in {out}")


def _report_layout(L, uses):
    from collections import Counter
    counts = Counter(int(x) for x in L["assign"])
    cats = Counter(L["tiles"][t]["category"] for t in L["assign"])
    d = match.min_repeat_distance(L["assign"], L["positions"])
    print(f"grid {L['cols']}x{L['rows']}, {len(L['tiles'])} tiles available, max uses {uses}; "
          f"distinct used {len(counts)}, most used x{max(counts.values())}, min repeat distance "
          f"{'none' if d == math.inf else round(d, 1)} cells; categories {dict(cats)}; faces {len(L['faces'])}")


def render(cfg: Config) -> None:
    import pyvips
    cols, rows, uses = plan(cfg)
    L = layout(cfg, cols, rows, uses)
    _report_layout(L, uses)
    T = cfg.grid.tile_px
    img = render_image(cfg, L, T, cfg.tint)
    bleed = int(round(cfg.print.bleed_in * cfg.print.dpi))
    if bleed:
        img = cv2.copyMakeBorder(img, bleed, bleed, bleed, bleed, cv2.BORDER_REFLECT)
    out = cfg.out / "print"
    out.mkdir(parents=True, exist_ok=True)
    v = pyvips.Image.new_from_memory(img.tobytes(), img.shape[1], img.shape[0], 3, "uchar")
    v = v.copy(interpretation="srgb", xres=cfg.print.dpi / 25.4, yres=cfg.print.dpi / 25.4)
    v.tiffsave(str(out / "mosaic.tif"), compression="lzw", profile="srgb")
    v.jpegsave(str(out / "mosaic.jpg"), Q=95, profile="srgb", subsample_mode="off")
    # small test print: 6 x 6 in at actual size around the faces
    reg = face_region(L, pad=0)
    cx, cy = (reg[0] + reg[2]) // 2, (reg[1] + reg[3]) // 2
    n = int(6 / (T / cfg.print.dpi))
    c0, r0 = max(0, min(cols - n, cx - n // 2)), max(0, min(rows - n, cy - n // 2))
    test = render_image(cfg, L, T, cfg.tint, (c0, r0, c0 + n, r0 + n))
    tv = pyvips.Image.new_from_memory(test.tobytes(), test.shape[1], test.shape[0], 3, "uchar")
    tv.copy(interpretation="srgb", xres=cfg.print.dpi / 25.4, yres=cfg.print.dpi / 25.4).jpegsave(
        str(out / "test_print_6x6in.jpg"), Q=95, profile="srgb", subsample_mode="off")
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["col", "row", "file", "date", "category", "sha256", "tile_id"])
        for i, t in enumerate(L["assign"]):
            r, c = divmod(i, cols)
            tile = L["tiles"][int(t)]
            w.writerow([c, r, tile["path"], (tile["date"] or "")[:10], tile["category"], tile["sha"].split("#")[0], tile["sha"]])
    np.save(out / "assign.npy", L["assign"])
    (out / "layout.json").write_text(json.dumps({"cols": cols, "rows": rows, "tile_px": T, "tint": cfg.tint,
                                                 "bleed_px": bleed, "dpi": cfg.print.dpi, "test_print_cells": [c0, r0, n]}))
    print(f"print files in {out}")
