"""montager CLI: ingest | prep | preview | render | viewer | verify.

Every command reads one config file and is safe to rerun; finished work is cached under data/work.
"""
from __future__ import annotations

import argparse
import sys

from . import config as config_mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="montager")
    ap.add_argument("-c", "--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="unzip album downloads and label files by content hash")
    workers_help = "parallel processes for the face scan (default: from CPU count and memory, at most 16)"
    p = sub.add_parser("targets", help="find and rank photos showing all target people")
    p.add_argument("--top", type=int, default=24)
    p.add_argument("--workers", type=int, help=workers_help)
    p = sub.add_parser("prep", help="decode, dedupe, detect faces, crop and score tiles")
    p.add_argument("--refs-only", action="store_true", help="stop after writing reference-face sheets")
    p.add_argument("--workers", type=int, help=workers_help)
    p = sub.add_parser("preview", help="low-res mosaics at several tints")
    p.add_argument("--tints", default="0,0.15,0.25")
    p.add_argument("--small", action="store_true", help="tiny grid smoke test")
    p.add_argument("--grid", help="override grid as COLSxROWS, e.g. 48x32, to compare layouts")
    p.add_argument("--shift", type=float, default=0.0, help="colour shift 0..1 for a comparison preview")
    sub.add_parser("render", help="full-resolution print files, manifest and test-print crop")
    sub.add_parser("viewer", help="deep-zoom offline viewer")
    sub.add_parser("verify", help="check the outputs and print a report")
    a = ap.parse_args(argv)
    cfg = config_mod.load(a.config)

    if a.cmd == "ingest":
        from . import ingest
        ingest.run(cfg)
    elif a.cmd == "targets":
        from . import targets
        targets.run(cfg, cfg.target_people, top=a.top, workers=a.workers)
    elif a.cmd == "prep":
        from . import prep
        prep.run(cfg, refs_only=a.refs_only, workers=a.workers)
    elif a.cmd == "preview":
        from . import build
        grid = tuple(int(x) for x in a.grid.lower().split("x")) if a.grid else None
        build.preview(cfg, [float(t) for t in a.tints.split(",")], small=a.small, grid=grid,
                      tag_prefix=f"g{a.grid}_" if a.grid else "", shift=a.shift)
    elif a.cmd == "render":
        from . import build
        build.render(cfg)
    elif a.cmd == "viewer":
        from . import viewer
        viewer.run(cfg)
    elif a.cmd == "verify":
        from . import verify
        verify.run(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
