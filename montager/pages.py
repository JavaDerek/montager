"""Scanned album pages: one scan holds many prints, so each recognised face becomes its own tile.

A file counts as a page when its name contains one of cfg.prep.pages (e.g. "Album Scan").
Pages are scanned at full resolution with a larger detector size (faces on a page are small
relative to the scan), cached in work/prep/pages.jsonl + pages_emb.npz. Faces of known people
are grouped into crops: two different people close together (same print) share one crop,
everyone else gets their own. Page scan dates are the scanning date, not when the photo was
taken, so page tiles carry no date.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

from .config import default_workers
from .imageio import load_rgb

PAGE_DET_SIZE = 3200


def is_page(cfg, path: str) -> bool:
    name = Path(path).name
    return any(p in name for p in cfg.prep.pages)


def group_faces(faces: list[tuple[str, list[float]]], pair_gap: float = 1.6) -> list[list[int]]:
    """Group known faces (person, [x,y,w,h]) into crops. Two faces of different people pair up
    when the gap between their centres is under pair_gap x the larger face height (same print);
    each face is used once, closest pairs first. Returns lists of face indices."""
    def centre(b):
        return b[0] + b[2] / 2, b[1] + b[3] / 2
    pairs = []
    for i in range(len(faces)):
        for j in range(i + 1, len(faces)):
            if faces[i][0] == faces[j][0]:
                continue
            (xi, yi), (xj, yj) = centre(faces[i][1]), centre(faces[j][1])
            h = max(faces[i][1][3], faces[j][1][3])
            d = ((xi - xj) ** 2 + (yi - yj) ** 2) ** 0.5
            # similar size too: a face in a different, bigger print is not the same photo
            ratio = min(faces[i][1][3], faces[j][1][3]) / h
            if d < pair_gap * h and abs(yi - yj) < 0.8 * h and ratio > 0.6:
                pairs.append((d, i, j))
    used, groups = set(), []
    for _, i, j in sorted(pairs):
        if i not in used and j not in used:
            groups.append([i, j]); used |= {i, j}
    groups += [[i] for i in range(len(faces)) if i not in used]
    return groups


def _scan_one(args):
    sha, path, model_dir = args
    from .faces import FaceEngine
    global _PENGINE
    try:
        _PENGINE
    except NameError:
        _PENGINE = FaceEngine(Path(model_dir), det_size=PAGE_DET_SIZE)
    try:
        rgb = load_rgb(path)
    except Exception as e:
        return sha, {"error": f"decode: {type(e).__name__}: {e}"[:200]}, None
    h, w = rgb.shape[:2]
    faces = _PENGINE.detect(rgb)
    embs = np.stack([f["emb"] for f in faces]) if faces else np.zeros((0, 128), np.float32)
    return sha, {"w": w, "h": h, "faces": [{"box": f["box"], "score": f["score"]} for f in faces]}, embs


def scan(cfg, src: dict, workers: int | None = None) -> tuple[dict, dict]:
    workers = workers or default_workers()
    d = cfg.work / "prep"
    d.mkdir(parents=True, exist_ok=True)
    meta_p, emb_p = d / "pages.jsonl", d / "pages_emb.npz"
    meta = {}
    if meta_p.exists():
        for line in meta_p.read_text().splitlines():
            r = json.loads(line)
            meta[r["sha"]] = r["m"]
    embs = dict(np.load(emb_p)) if emb_p.exists() else {}
    todo = [(s, str(cfg.data_dir / v["path"]), str(cfg.root / "models")) for s, v in src.items() if s not in meta]
    if todo:
        print(f"pages: scanning {len(todo)} album pages at full resolution ({len(meta)} cached), {workers} workers")
        with open(meta_p, "a") as fh, ProcessPoolExecutor(workers) as ex:
            for i, (sha, m, e) in enumerate(ex.map(_scan_one, todo, chunksize=2)):
                meta[sha] = m
                fh.write(json.dumps({"sha": sha, "m": m}) + "\n")
                if e is not None:
                    embs[sha] = e
                if i % 50 == 49:
                    fh.flush(); np.savez(emb_p, **embs); print(f"  {i + 1}/{len(todo)}")
        np.savez(emb_p, **embs)
    return meta, embs


def _cut(args):
    """Worker: load one page once and cut all its planned crops. Returns (rows, rejects)."""
    from .prep import sharpness
    s, path, rel, plans, T, blur, min_face, tdir = args
    rgb = load_rgb(path)
    rows, rejects = [], []
    for n, people, boxes, (x, y, side) in plans:
        tid = f"{s}#{n}"
        fb = max(boxes, key=lambda b: b[3])
        face = rgb[max(0, int(fb[1])):int(fb[1] + fb[3]), max(0, int(fb[0])):int(fb[0] + fb[2])]
        fsharp = sharpness(cv2.resize(cv2.cvtColor(face, cv2.COLOR_RGB2GRAY), (96, 96),
                                      interpolation=cv2.INTER_AREA)) if face.size else 0.0
        face_px = fb[3] / side * T
        if fsharp < blur:
            rejects.append((tid, "blurry face")); continue
        if side < T * 0.75:
            rejects.append((tid, "too low resolution")); continue
        if face_px < min_face:
            rejects.append((tid, "face too small")); continue
        tile = cv2.resize(rgb[y:y + side, x:x + side], (T, T), interpolation=cv2.INTER_AREA)
        name = f"{s[:16]}-p{n}.jpg"
        cv2.imwrite(str(Path(tdir) / name), cv2.cvtColor(tile, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"sha": tid, "tile": f"tiles/{name}", "path": rel,
                     "category": "+".join(people), "people": people, "manual": False,
                     "date": "", "date_from_exif": False, "album_page": True,
                     "face_px": round(face_px, 1), "face_sharp": fsharp, "crop": [x, y, side],
                     "phash": int(str(imagehash.phash(Image.fromarray(tile))), 16)})
    return rows, rejects


def plan(cfg, s: str, m: dict, E, R, keys, thresh: float):
    """Crops to cut from one page: [(n, people, boxes, (x, y, side))], plus rejects."""
    from .prep import square_crop
    if "error" in m:
        return [], [(s, "corrupt/undecodable")]
    if E is None or not len(E):
        return [], [(s, "no known face")]
    sims = E @ R.T
    known = [(keys[int(np.argmax(sims[i]))], m["faces"][i]["box"])
             for i in range(len(E)) if sims[i].max() > thresh]
    if not known:
        return [], [(s, "no known face")]
    W, H = m["w"], m["h"]
    plans, rejects = [], []
    for n, g in enumerate(group_faces(known)):
        boxes = [known[i][1] for i in g]
        crop = square_crop(W, H, boxes, cfg.prep.margin)
        if crop is None and len(g) == 2:
            g = [max(g, key=lambda i: known[i][1][3])]; boxes = [known[g[0]][1]]
            crop = square_crop(W, H, boxes, cfg.prep.margin)
        if crop is None:
            continue
        if f"{s[:16]}#{n}" in cfg.prep.exclude:
            rejects.append((f"{s}#{n}", "excluded in config")); continue
        plans.append((n, sorted({known[i][0] for i in g}), boxes, crop))
    return plans, rejects


def tiles(cfg, src: dict, refs: dict, thresh: float, workers: int | None = None):
    """Crop tiles from album pages, pages in parallel. Returns (rows, rejects); rows match
    prep's tile rows (sha = '<page sha>#<n>') plus a 'phash' for dedupe."""
    workers = workers or default_workers()
    meta, embs = scan(cfg, src, workers)
    keys = sorted(refs)
    R = np.stack([refs[k] for k in keys])
    tdir = cfg.work / "tiles"
    tdir.mkdir(parents=True, exist_ok=True)
    rows, rejects, jobs = [], [], []
    for s in sorted(src):
        plans, rej = plan(cfg, s, meta.get(s, {}), embs.get(s), R, keys, thresh)
        rejects += rej
        if plans:
            jobs.append((s, str(cfg.data_dir / src[s]["path"]), src[s]["path"], plans,
                         cfg.grid.tile_px, cfg.prep.blur_thresh, cfg.prep.min_face_px, str(tdir)))
    with ProcessPoolExecutor(workers) as ex:
        for r, rej in ex.map(_cut, jobs):
            rows += r; rejects += rej
    return rows, rejects
