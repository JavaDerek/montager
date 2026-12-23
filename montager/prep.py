"""Stage 2: turn raw downloads into square, face-centred tiles.

Steps (each cached under work/prep so reruns only do new files):
  scan     decode (EXIF-upright, sRGB), size, date, sharpness, perceptual hash, faces + embeddings
  refs     reference face for each person, from photos only that person's album has; needs confirming
  assign   which known people each face is
  dedupe   near-duplicates by pHash; keep the sharpest
  crop     square crop around the known faces; legibility and blur checks; tile written at tile_px
  report   counts by category and decade, contact sheets of accepted tiles and rejects
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

from .config import Config, default_workers
from .imageio import load_rgb, taken_at
from .sheets import contact_sheet

SCAN_SIDE = 1600


# ---------- pure helpers (unit tested) ----------

def square_crop(img_w: int, img_h: int, boxes: list[list[float]], margin: float) -> tuple[int, int, int] | None:
    """Smallest square (x, y, side) holding every box plus margin*face-height on each side,
    at least 2.4x the tallest face, centred on the boxes and kept inside the image.
    None if the boxes plus margin cannot fit inside the image's shorter side."""
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes); y1 = max(b[1] + b[3] for b in boxes)
    fh = max(b[3] for b in boxes)
    m = margin * fh
    need = max(x1 - x0 + 2 * m, y1 - y0 + 2 * m, 2.4 * fh)
    limit = min(img_w, img_h)
    if x1 - x0 + 2 * m > limit or y1 - y0 + 2 * m > limit:
        return None
    side = int(min(need, limit))
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2 + 0.08 * side  # a little more room below faces than above
    x = int(round(min(max(cx - side / 2, 0), img_w - side)))
    y = int(round(min(max(cy - side / 2, 0), img_h - side)))
    return x, y, side


def phash_groups(hashes: list[int], max_dist: int) -> list[list[int]]:
    """Group indices whose 64-bit hashes are within max_dist (transitively)."""
    n = len(hashes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    arr = np.array(hashes, dtype=np.uint64)
    for i in range(n):
        x = np.bitwise_xor(arr[i + 1:], arr[i])
        d = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([])
        for j in np.nonzero(d <= max_dist)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ---------- scan ----------

def _scan_one(args):
    sha, path, model_dir = args
    from .faces import FaceEngine
    global _ENGINE
    try:
        _ENGINE
    except NameError:
        _ENGINE = FaceEngine(Path(model_dir))
    try:
        rgb = load_rgb(path, max_side=SCAN_SIDE)
    except Exception as e:
        return sha, {"error": f"decode: {type(e).__name__}: {e}"[:200]}, None
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g512 = cv2.resize(gray, (512, round(512 * h / w))) if w >= h else cv2.resize(gray, (round(512 * w / h), 512))
    faces = _ENGINE.detect(rgb)
    embs = np.stack([f["emb"] for f in faces]) if faces else np.zeros((0, 128), np.float32)
    meta = {
        "w": w, "h": h,
        "date": taken_at(path),
        "sharp": sharpness(g512),
        "phash": int(str(imagehash.phash(Image.fromarray(rgb))), 16),
        "faces": [{"box": [v / w if k % 2 == 0 else v / h for k, v in enumerate(f["box"])],
                   "score": f["score"]} for f in faces],
    }
    return sha, meta, embs


def _sources(cfg: Config, all_folders: bool = True) -> dict[str, dict]:
    """sha -> {path, people (album labels), folders, manual} for every decodable-looking image."""
    idx = json.loads((cfg.work / "index.json").read_text())
    src = {sha: {"path": e["paths"][0], "people": e["people"],
                 "folders": e["people"] + e.get("sources", []), "manual": False}
           for sha, e in idx.items() if e["kind"] == "image"}
    from .ingest import sha256
    for f in sorted(cfg.manual.rglob("*")) if cfg.manual.exists() else []:
        if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic", ".tif", ".tiff", ".webp"}:
            src.setdefault(sha256(f), {"path": str(f.relative_to(cfg.data_dir)), "people": [], "folders": ["manual"], "manual": True})["manual"] = True
    ex = cfg.prep.exclude
    return {s: v for s, v in src.items() if not any(s.startswith(e) or e in v["path"] for e in ex)}


def scan(cfg: Config, src: dict, workers: int | None = None) -> tuple[dict, dict]:
    workers = workers or default_workers()
    d = cfg.work / "prep"
    d.mkdir(parents=True, exist_ok=True)
    meta_p, emb_p = d / "scan.jsonl", d / "emb.npz"
    meta = {}
    if meta_p.exists():
        for line in meta_p.read_text().splitlines():
            r = json.loads(line)
            meta[r["sha"]] = r["m"]
    embs = dict(np.load(emb_p)) if emb_p.exists() else {}
    todo = [(s, str(cfg.data_dir / v["path"]), str(cfg.root / "models")) for s, v in src.items() if s not in meta]
    if todo:
        print(f"scan: {len(todo)} new images ({len(meta)} cached), {workers} workers")
        with open(meta_p, "a") as fh, ProcessPoolExecutor(workers) as ex:
            for i, (sha, m, e) in enumerate(ex.map(_scan_one, todo, chunksize=4)):
                meta[sha] = m
                fh.write(json.dumps({"sha": sha, "m": m}) + "\n")
                if e is not None:
                    embs[sha] = e
                if i % 200 == 199:
                    fh.flush(); np.savez(emb_p, **embs); print(f"  {i + 1}/{len(todo)}")
        np.savez(emb_p, **embs)
    return meta, embs


# ---------- reference faces ----------

def build_refs(cfg: Config, src: dict, meta: dict, embs: dict) -> dict[str, np.ndarray]:
    """For each person: faces from photos only their album holds and that show one face;
    the largest mutually-similar group is that person. Writes a sheet for confirmation."""
    from .faces import dominant_cluster
    refs, rdir = {}, cfg.work / "refs"
    rdir.mkdir(parents=True, exist_ok=True)
    for p in cfg.people:
        cand = [(s, 0) for s, v in src.items()
                if v["people"] == [p.key] and len(meta.get(s, {}).get("faces", [])) == 1 and s in embs]
        if not cand:
            continue
        E = np.stack([embs[s][i] for s, i in cand])
        members = dominant_cluster(E)
        centre = E[members].mean(0); centre /= np.linalg.norm(centre)
        refs[p.key] = centre
        np.save(rdir / f"{p.key}.npy", centre)
        # sheet: 12 closest, 12 random members, 6 farthest members
        sims = E[members] @ centre
        order = members[np.argsort(-sims)]
        pick = list(order[:12]) + random.Random(0).sample(list(order[12:-6]) or [], min(12, max(0, len(order) - 18))) + list(order[-6:])
        crops, labels = [], []
        for k in pick:
            s, _ = cand[k]
            crops.append(_face_crop(cfg, src[s]["path"], meta[s]["faces"][0]["box"]))
            labels.append(f"{float(E[k] @ centre):.2f}")
        contact_sheet(crops, labels, rdir / f"refs_{p.key}.jpg", cell=140, cols=10)
        print(f"refs {p.key} ({p.label}): {len(members)}/{len(cand)} single-face photos agree; sheet {rdir / f'refs_{p.key}.jpg'}")
    return refs


def _face_crop(cfg, rel, box, pad=0.35):
    rgb = load_rgb(cfg.data_dir / rel, max_side=SCAN_SIDE)
    h, w = rgb.shape[:2]
    x, y, bw, bh = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    x0, y0 = int(max(0, x - pad * bw)), int(max(0, y - pad * bh))
    x1, y1 = int(min(w, x + bw * (1 + pad))), int(min(h, y + bh * (1 + pad)))
    return rgb[y0:y1, x0:x1]


# ---------- assign, dedupe, crop ----------

def run(cfg: Config, refs_only: bool = False, workers: int | None = None) -> None:
    workers = workers or default_workers()
    from . import pages
    src = _sources(cfg)
    page_src = {s: v for s, v in src.items() if pages.is_page(cfg, v["path"])}
    meta, embs = scan(cfg, src, workers)
    errors = [s for s in src if "error" in meta.get(s, {})]
    refs = build_refs(cfg, src, meta, embs)
    confirm_p = cfg.work / "refs" / "confirmed.json"
    if refs_only or not confirm_p.exists():
        print(f"\nReview the sheets in {cfg.work / 'refs'}; when they are right, create {confirm_p}"
              " (e.g. echo '{\"ok\": true}' >) and rerun prep.")
        return

    from .faces import SFACE_MATCH
    keys = [p.key for p in cfg.people]
    R = np.stack([refs[k] for k in keys])
    rows, reasons = [], Counter()
    rejects = []
    usable = [s for s in src if s not in errors and s not in page_src]

    # dedupe first among usable images
    groups = phash_groups([meta[s]["phash"] for s in usable], cfg.prep.dedupe_hamming)
    keep = set()
    for g in groups:
        best = max(g, key=lambda i: (src[usable[i]]["manual"], meta[usable[i]]["sharp"]))
        keep.add(usable[best])
        for i in g:
            if usable[i] != usable[best]:
                rejects.append((usable[i], "duplicate"))

    tdir = cfg.work / "tiles"
    tdir.mkdir(parents=True, exist_ok=True)
    T = cfg.grid.tile_px
    for s in sorted(keep):
        m, v = meta[s], src[s]
        known = []  # (person, face index)
        if s in embs and len(embs[s]):
            sims = embs[s] @ R.T
            for fi in range(len(sims)):
                k = int(np.argmax(sims[fi]))
                if sims[fi, k] > max(SFACE_MATCH, cfg.prep.match_thresh):
                    known.append((keys[k], fi))
        # one face per person: keep the most similar if a person matched twice
        best = {}
        for k, fi in known:
            if k not in best or embs[s][fi] @ refs[k] > embs[s][best[k]] @ refs[k]:
                best[k] = fi
        people = sorted(best)
        if not people and not v["manual"]:
            rejects.append((s, "no known face")); continue
        W, H = m["w"], m["h"]
        boxes = [[b * (W if i % 2 == 0 else H) for i, b in enumerate(m["faces"][fi]["box"])] for fi in best.values()]
        crop = square_crop(W, H, boxes, cfg.prep.margin) if boxes else None
        if crop is None and len(boxes) > 1:  # both don't fit: keep the larger face
            big = max(range(len(boxes)), key=lambda i: boxes[i][3])
            people = [sorted(best)[big]]
            boxes = [boxes[big]]
            crop = square_crop(W, H, boxes, cfg.prep.margin)
        if crop is None:
            # close-ups: the largest square that fits, centred on the faces (edges may trim hair/chin)
            side = min(W, H)
            if boxes:
                cx = (min(b[0] for b in boxes) + max(b[0] + b[2] for b in boxes)) / 2
                cy = (min(b[1] for b in boxes) + max(b[1] + b[3] for b in boxes)) / 2
            else:
                cx, cy = W / 2, H / 2
            crop = (int(min(max(cx - side / 2, 0), W - side)), int(min(max(cy - side / 2, 0), H - side)), side)
        x, y, side = crop
        # label by whose faces actually sit inside the final crop
        inside = []
        for k, fi in best.items():
            bx, by, bw, bh = [b * (W if i % 2 == 0 else H) for i, b in enumerate(m["faces"][fi]["box"])]
            if x <= bx + bw / 2 <= x + side and y <= by + bh / 2 <= y + side:
                inside.append(k)
        if inside:
            people = sorted(inside)
        face_px = max((b[3] for b in boxes), default=0) / side * T
        if boxes and face_px < cfg.prep.min_face_px and not v["manual"]:
            rejects.append((s, "face too small")); continue
        rgb = load_rgb(cfg.data_dir / v["path"], max_side=SCAN_SIDE)
        sc = rgb.shape[1] / W
        tile = rgb[int(y * sc):int((y + side) * sc), int(x * sc):int((x + side) * sc)]
        if boxes:
            fb = max(boxes, key=lambda b: b[3])  # judge the largest known face
            hh, ww = rgb.shape[:2]
            fx0, fy0 = max(0, int(fb[0] * sc)), max(0, int(fb[1] * sc))
            fx1, fy1 = min(ww, int((fb[0] + fb[2]) * sc)), min(hh, int((fb[1] + fb[3]) * sc))
            face_rgb = rgb[fy0:fy1, fx0:fx1]
            fsharp = sharpness(cv2.resize(cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY), (96, 96),
                                          interpolation=cv2.INTER_AREA)) if face_rgb.size else 0.0
            if fsharp < cfg.prep.blur_thresh and not v["manual"]:
                rejects.append((s, "blurry face")); continue
        else:
            fsharp = None
        if tile.shape[0] < T * 0.75:
            if not v["manual"]:
                rejects.append((s, "too low resolution")); continue
        tile = cv2.resize(tile, (T, T), interpolation=cv2.INTER_AREA if tile.shape[0] >= T else cv2.INTER_CUBIC)
        cv2.imwrite(str(tdir / f"{s[:16]}.jpg"), cv2.cvtColor(tile, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        date = m["date"] or datetime.fromtimestamp((cfg.data_dir / v["path"]).stat().st_mtime).isoformat()
        cat = "+".join(people) if people else "manual"
        rows.append({"sha": s, "tile": f"tiles/{s[:16]}.jpg", "path": v["path"], "category": cat,
                     "people": people, "manual": v["manual"], "date": date, "date_from_exif": bool(m["date"]),
                     "face_px": round(face_px, 1), "face_sharp": fsharp, "crop": [x, y, side]})
    for s in errors:
        rejects.append((s, "corrupt/undecodable"))

    # album pages: one tile per recognised face (or couple), deduped among themselves
    if page_src:
        prow, prej = pages.tiles(cfg, page_src, refs, max(SFACE_MATCH, cfg.prep.match_thresh), workers)
        rejects += prej
        for g in phash_groups([r["phash"] for r in prow], cfg.prep.dedupe_hamming):
            best = max(g, key=lambda i: prow[i]["face_sharp"])
            for i in g:
                if i != best:
                    rejects.append((prow[i]["sha"], "duplicate"))
                    (cfg.work / prow[i]["tile"]).unlink(missing_ok=True)
                else:
                    r = dict(prow[i]); r.pop("phash"); rows.append(r)

    (cfg.work / "tiles.json").write_text(json.dumps(rows, indent=1))
    (cfg.work / "rejects.json").write_text(json.dumps([{"sha": s, "path": src[s.split("#")[0]]["path"], "reason": r} for s, r in rejects], indent=1))
    report(cfg, rows, rejects, src)


def report(cfg, rows, rejects, src):
    cats = Counter(r["category"] for r in rows)
    dec = Counter((r["date"][:3] + "0s") if r["date"] else "album page (undated)" for r in rows)
    reasons = Counter(r for _, r in rejects)
    lines = [f"accepted tiles: {len(rows)}",
             "by category: " + ", ".join(f"{k}={v}" for k, v in sorted(cats.items())),
             "by decade: " + ", ".join(f"{k}={v}" for k, v in sorted(dec.items())),
             f"rejected: {len(rejects)} — " + ", ".join(f"{k}={v}" for k, v in reasons.most_common())]
    txt = "\n".join(lines)
    (cfg.work / "prep_report.txt").write_text(txt + "\n")
    print(txt)
    rng = random.Random(1)
    sample = rng.sample(rows, min(200, len(rows)))
    imgs = [cv2.cvtColor(cv2.imread(str(cfg.work / r["tile"])), cv2.COLOR_BGR2RGB) for r in sample]
    contact_sheet(imgs, [f'{r["category"]} {r["date"][:4]}' for r in sample], cfg.work / "sheets" / "accepted.jpg", cell=120, cols=20)
    rs = rng.sample(rejects, min(60, len(rejects)))
    imgs = [load_rgb(cfg.data_dir / src[s.split("#")[0]]["path"], max_side=240) for s, _ in rs]
    contact_sheet(imgs, [r for _, r in rs], cfg.work / "sheets" / "rejects.jpg", cell=160, cols=10)
