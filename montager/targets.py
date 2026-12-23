"""Find and rank candidate target photos that show every target person (e.g. two siblings).

Scanned album pages (prep.pages) are collages, never targets, so they are skipped.

Reference faces for each target person come from a folder of their face-labelled photos
(config `target_people`), built the same way as tile references. Every scanned image in any
folder is then checked for all target people, and candidates are scored for print suitability.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from .config import Config
from .imageio import load_rgb
from .prep import SCAN_SIDE, _sources, scan, sharpness
from .sheets import contact_sheet

TARGET_MATCH = 0.42  # mean of the 5 nearest reference similarities


def _refs(src, meta, embs, key):
    """All single-face embeddings from this person's folder (their face-labelled photos).
    Kept as a set, not averaged, so faces from different ages all count."""
    cand = [s for s, v in src.items() if key in v.get("folders", []) and len(meta.get(s, {}).get("faces", [])) == 1 and s in embs]
    if len(cand) < 3:
        raise RuntimeError(f"target person {key}: only {len(cand)} single-face photos to learn from")
    return np.stack([embs[s][0] for s in cand]), len(cand)


def knn_score(face_embs: np.ndarray, ref_embs: np.ndarray, k: int = 5) -> np.ndarray:
    """Mean of the k highest cosine similarities from each face to the reference set."""
    sims = face_embs @ ref_embs.T
    k = min(k, sims.shape[1])
    return np.sort(sims, axis=1)[:, -k:].mean(axis=1)


def score_candidate(rgb: np.ndarray, boxes_px: list[list[float]]) -> dict:
    """Print-suitability measures for one image (boxes in rgb pixel space). Higher is better."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    face_frac = min(b[3] for b in boxes_px) / h
    fs = []
    mask = np.ones_like(gray, bool)
    for x, y, bw, bh in boxes_px:
        x0, y0, x1, y1 = int(max(0, x)), int(max(0, y)), int(min(w, x + bw)), int(min(h, y + bh))
        f = gray[y0:y1, x0:x1]
        if f.size:
            fs.append(sharpness(cv2.resize(f, (128, 128), interpolation=cv2.INTER_AREA)))
        ibw, ibh = int(bw), int(bh)
        mask[max(0, y0 - ibh // 2):min(h, y1 + ibh * 2), max(0, x0 - ibw // 2):min(w, x1 + ibw // 2)] = False
    edges = cv2.Canny(gray, 80, 160) > 0
    bg_busy = float(edges[mask].mean()) if mask.any() else 0.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    return {"face_frac": round(face_frac, 3), "face_sharp": round(min(fs) if fs else 0, 1),
            "contrast": round(float(lab[..., 0].std()), 1), "bg_busy": round(bg_busy, 3),
            "brightness": round(float(lab[..., 0].mean()), 1)}


def rank(rows: list[dict]) -> list[dict]:
    """Composite rank: big sharp faces first, then contrast, simple background, resolution."""
    def r(key, rev=True):
        vals = sorted(x[key] for x in rows)
        return {id(x): (vals.index(x[key]) / max(1, len(vals) - 1)) if rev else 1 - vals.index(x[key]) / max(1, len(vals) - 1) for x in rows}
    parts = [(r("face_frac"), 3), (r("face_sharp"), 2.5), (r("contrast"), 1), (r("bg_busy", rev=False), 1), (r("mpix"), 1.5)]
    for x in rows:
        x["score"] = round(sum(p[id(x)] * wt for p, wt in parts) / sum(wt for _, wt in parts), 3)
        if x["brightness"] < 60 or x["brightness"] > 200:
            x["score"] -= 0.15  # badly exposed
    return sorted(rows, key=lambda x: -x["score"])


def run(cfg: Config, keys: list[str], top: int = 24, workers: int | None = None) -> list[dict]:
    src = _sources(cfg, all_folders=True)
    meta, embs = scan(cfg, src, workers)
    refs = {k: _refs(src, meta, embs, k) for k in keys}
    for k, (_, n) in refs.items():
        print(f"target ref {k}: {n} single-face reference photos")
    rows = []
    from .pages import is_page
    for s, v in src.items():
        if s not in embs or len(embs[s]) < len(keys) or is_page(cfg, v["path"]):
            continue
        sims = np.stack([knn_score(embs[s], refs[k][0]) for k in keys], axis=1)  # faces x keys
        pick, used = [], set()
        for j in range(len(keys)):
            order = np.argsort(-sims[:, j])
            fi = next((int(i) for i in order if int(i) not in used and sims[i, j] > TARGET_MATCH), None)
            if fi is None:
                break
            used.add(fi); pick.append(fi)
        if len(pick) < len(keys):
            continue
        m = meta[s]
        rgb = load_rgb(cfg.data_dir / v["path"], max_side=SCAN_SIDE)
        H, W = rgb.shape[:2]
        boxes = [[b * (W if i % 2 == 0 else H) for i, b in enumerate(m["faces"][fi]["box"])] for fi in pick]
        sc = score_candidate(rgb, boxes)
        from PIL import Image
        with Image.open(cfg.data_dir / v["path"]) as im:
            full = im.size
        rows.append({"sha": s, "path": v["path"], "folders": v.get("folders", []), "date": m.get("date"),
                     "w": full[0], "h": full[1], "mpix": round(full[0] * full[1] / 1e6, 1), **sc})
    rows = rank(rows) if rows else []
    out = cfg.work / "targets"
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates.json").write_text(json.dumps(rows, indent=1))
    imgs = [load_rgb(cfg.data_dir / r["path"], max_side=480) for r in rows[:top]]
    labels = [f"#{i+1} {r['mpix']}MP {r['w']}x{r['h']} {(r['date'] or '')[:4]}" for i, r in enumerate(rows[:top])]
    if imgs:
        contact_sheet(imgs, labels, out / "shortlist.jpg", cell=300, cols=6)
    print(f"{len(rows)} photos show all of {keys}; top {min(top, len(rows))} in {out / 'shortlist.jpg'}")
    return rows
