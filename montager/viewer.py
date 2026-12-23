"""Stage 4b: offline deep-zoom viewer (libvips dzsave + bundled OpenSeadragon).

Clicking a tile opens a downscaled copy of its source photo with the date. Everything the page
needs lives under out/viewer/, so the folder can be opened from disk with no network.
"""
from __future__ import annotations

import csv
import json
import shutil

import cv2

from .config import Config
from .imageio import load_rgb

OSD_DIR = "vendor/openseadragon"  # relative to the code root; see README

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Mosaic</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 html,body{margin:0;height:100%;background:#111;color:#eee;font:15px system-ui,sans-serif}
 #v{position:absolute;inset:0}
 #info{position:absolute;left:12px;bottom:12px;background:#000a;padding:6px 10px;border-radius:6px}
 #pop{display:none;position:absolute;inset:0;background:#000c;align-items:center;justify-content:center;flex-direction:column}
 #pop img{max-width:90vw;max-height:80vh;box-shadow:0 4px 30px #000}
 #pop p{margin:10px 0 0}
</style></head><body>
<div id="v"></div>
<div id="info">Scroll or pinch to zoom. Click a tile to see its photo.</div>
<div id="pop" onclick="this.style.display='none'"><img id="pimg" alt=""><p id="pcap"></p></div>
<script src="openseadragon/openseadragon.min.js"></script>
<script src="tiles.js"></script>
<script>
const v = OpenSeadragon({id:"v", prefixUrl:"openseadragon/images/", tileSources:DZI,
  maxZoomPixelRatio:2, showNavigator:true, gestureSettingsMouse:{clickToZoom:false}});
v.addHandler("canvas-click", e => {
  if (!e.quick) return;
  const p = v.viewport.viewerElementToImageCoordinates(e.position);
  const c = Math.floor(p.x / LAYOUT.tile_px), r = Math.floor(p.y / LAYOUT.tile_px);
  if (c < 0 || r < 0 || c >= LAYOUT.cols || r >= LAYOUT.rows) return;
  const t = TILES[r * LAYOUT.cols + c];
  document.getElementById("pimg").src = "src/" + t.s + ".jpg";
  document.getElementById("pcap").textContent = (t.d || "date unknown") + "  ·  column " + (c+1) + ", row " + (r+1);
  document.getElementById("pop").style.display = "flex";
});
</script></body></html>
"""


def dzi_object(path) -> dict:
    """The .dzi descriptor as an inline OpenSeadragon tile source, so the page works from file://
    (browsers block XHR to local files; plain <img> tile loads are fine)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    size = next(c for c in root if c.tag.endswith("Size"))
    return {"Image": {"xmlns": "http://schemas.microsoft.com/deepzoom/2008", "Url": "mosaic_files/",
                      "Format": root.get("Format"), "Overlap": root.get("Overlap"),
                      "TileSize": root.get("TileSize"),
                      "Size": {"Width": size.get("Width"), "Height": size.get("Height")}}}


def run(cfg: Config) -> None:
    import pyvips
    pr = cfg.out / "print"
    lay = json.loads((pr / "layout.json").read_text())
    if lay.get("bleed_px"):
        raise SystemExit("viewer expects a render without bleed; set bleed_in: 0 and render again")
    out = cfg.out / "viewer"
    if out.exists():
        shutil.rmtree(out)
    (out / "src").mkdir(parents=True)
    pyvips.Image.new_from_file(str(pr / "mosaic.tif")).dzsave(str(out / "mosaic"), suffix=".jpg[Q=88]", tile_size=256, overlap=1)
    osd = cfg.root / OSD_DIR
    if not (osd / "openseadragon.min.js").exists():
        raise SystemExit(f"OpenSeadragon not found in {osd}; see README")
    shutil.copytree(osd, out / "openseadragon")
    tiles, done = [], set()
    with open(pr / "manifest.csv") as f:
        for row in csv.DictReader(f):
            s = row["sha256"][:16]
            tiles.append({"s": s, "d": row["date"] or ("from a photo album" if "#" in row.get("tile_id", "") else "")})
            if s not in done:
                rgb = load_rgb(cfg.data_dir / row["file"], max_side=2000 if "#" in row.get("tile_id", "") else 1200)
                cv2.imwrite(str(out / "src" / f"{s}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                done.add(s)
    (out / "tiles.js").write_text("const LAYOUT=" + json.dumps({k: lay[k] for k in ("cols", "rows", "tile_px")})
                                  + ";\nconst TILES=" + json.dumps(tiles, separators=(",", ":"))
                                  + ";\nconst DZI=" + json.dumps(dzi_object(out / "mosaic.dzi")) + ";\n")
    (out / "index.html").write_text(PAGE)
    print(f"viewer: open {out / 'index.html'} ({len(done)} source photos)")
