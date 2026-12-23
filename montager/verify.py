"""Stage 5: check the outputs and print a report."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter

import numpy as np

from . import match
from .config import Config


def run(cfg: Config) -> dict:
    import pyvips
    pr = cfg.out / "print"
    lay = json.loads((pr / "layout.json").read_text())
    rep: dict = {}
    for name in ("mosaic.tif", "mosaic.jpg", "test_print_6x6in.jpg"):
        im = pyvips.Image.new_from_file(str(pr / name))
        rep[name] = {"width": im.width, "height": im.height,
                     "dpi": round(im.xres * 25.4, 2), "dpi_y": round(im.yres * 25.4, 2),
                     "inches": [round(im.width / (im.xres * 25.4), 2), round(im.height / (im.yres * 25.4), 2)]}
    want_w = round((cfg.print.width_in + 2 * cfg.print.bleed_in) * cfg.print.dpi)
    want_h = round((cfg.print.height_in + 2 * cfg.print.bleed_in) * cfg.print.dpi)
    t = rep["mosaic.tif"]
    rep["size_ok"] = (t["width"], t["height"]) in {(want_w, want_h), (want_h, want_w)}
    rep["dpi_ok"] = abs(t["dpi"] - cfg.print.dpi) < 0.5
    with open(pr / "manifest.csv") as f:
        rows = list(csv.DictReader(f))
    cols, rows_n = lay["cols"], lay["rows"]
    cells = {(int(r["col"]), int(r["row"])) for r in rows}
    rep["cells"] = {"expected": cols * rows_n, "in_manifest": len(rows),
                    "missing": cols * rows_n - len(cells),
                    "missing_files": sum(1 for r in rows if not (cfg.data_dir / r["file"]).exists())}
    uses = Counter(r.get("tile_id") or r["sha256"] for r in rows)
    rep["usage"] = {"distinct_photos": len(uses), "max_uses": max(uses.values()),
                    "histogram": dict(sorted(Counter(uses.values()).items()))}
    assign = np.load(pr / "assign.npy")
    pos = np.array([[c, r] for r in range(rows_n) for c in range(cols)], np.float32)
    d = match.min_repeat_distance(assign, pos)
    rep["usage"]["min_repeat_distance_cells"] = None if d == math.inf else round(d, 2)
    rep["split"] = dict(Counter(r["category"] for r in rows))
    rep["decades"] = dict(sorted(Counter((r["date"][:3] + "0s") if r["date"] else "undated (album page)" for r in rows).items()))
    v = cfg.out / "viewer"
    rep["viewer"] = {"index": (v / "index.html").exists(), "dzi": (v / "mosaic.dzi").exists(),
                     "osd": (v / "openseadragon" / "openseadragon.min.js").exists(),
                     "src_photos": len(list((v / "src").glob("*.jpg"))) if (v / "src").exists() else 0}
    (cfg.out / "verify.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return rep
