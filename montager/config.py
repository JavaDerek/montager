"""Load and validate the single YAML config that drives every stage."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


def default_workers() -> int:
    """Parallel processes for the face scan: one per CPU this process may use, keeping one free;
    no more than one per 2 GB of memory (a worker can peak above 1 GB on large scans); at most 16."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        n = os.cpu_count() or 1
    n = min(16, n - 1)
    try:
        n = min(n, os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2**31)
    except (AttributeError, ValueError, OSError):  # memory size not available (Windows)
        pass
    return max(1, n)


@dataclass
class Person:
    key: str          # short id used in folders and labels, e.g. "A"
    label: str        # human name, only used in local reports
    album_count: int | None = None  # item count shown by Google Photos, for verifying downloads
    skipped: int = 0                # items deliberately not downloaded (e.g. long home videos)


@dataclass
class Grid:
    cols: int = 40
    rows: int = 60
    tile_px: int = 180
    sub: int = 4      # sub-tile grid (sub x sub) used for matching


@dataclass
class Print:
    width_in: float = 24
    height_in: float = 36
    dpi: int = 300
    bleed_in: float = 0.0


@dataclass
class Reuse:
    max_uses: int = 1            # 1 = every photo at most once
    min_repeat_distance: float = 8.0  # in tiles, between two uses of one photo


@dataclass
class Weights:
    face_region: float = 3.0     # extra matching weight inside target face boxes
    both_bonus: float = 0.03     # cost discount (fraction of median cost) for photos of both people
    structure: float = 0.5       # weight of luminance-gradient term vs colour term


@dataclass
class Prep:
    min_face_px: int = 42        # smallest face height (px) inside a 180 px tile that still reads as a face
    blur_thresh: float = 35.0    # Laplacian variance of the face at 96 px; below = too blurry
    dedupe_hamming: int = 6      # pHash distance treated as a near-duplicate
    match_thresh: float = 0.40   # SFace cosine similarity needed to recognise a person
    margin: float = 0.55         # crop margin around faces, as a fraction of face height
    exclude: list = field(default_factory=list)  # sha256 prefixes or file-name substrings never to use
    pages: list = field(default_factory=list)    # file-name parts marking scanned album pages (many prints per scan)


@dataclass
class Pin:
    file: str
    col: int
    row: int


@dataclass
class Config:
    root: Path
    data_dir: Path
    target: Path | None
    people: list[Person]
    sources: list[Person] = field(default_factory=list)  # extra folders (e.g. shared albums): not face-labelled
    grid: Grid = field(default_factory=Grid)
    print: Print = field(default_factory=Print)
    tint: float = 0.15
    color_shift: float = 0.0     # 0..1: nudge each tile's mean colour toward its cell (off by default)
    tone_match: bool = True      # match the target's brightness range to the tiles' for analysis
    reuse: Reuse = field(default_factory=Reuse)
    weights: Weights = field(default_factory=Weights)
    pins: list[Pin] = field(default_factory=list)
    prep: Prep = field(default_factory=Prep)
    target_people: list[str] = field(default_factory=list)  # source keys whose faces must all be in the target
    target_faces: list[list[float]] = field(default_factory=list)  # [x0,y0,x1,y1] fractions; auto-detected if empty

    # derived folders
    @property
    def folders(self) -> list[Person]: return self.people + self.sources
    @property
    def zips(self) -> Path: return self.data_dir / "zips"
    @property
    def raw(self) -> Path: return self.data_dir / "raw"
    @property
    def manual(self) -> Path: return self.data_dir / "manual"
    @property
    def work(self) -> Path: return self.data_dir / "work"
    @property
    def out(self) -> Path: return self.data_dir / "out"


def _mk(cls, d):
    return cls(**(d or {}))


def load(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    root = path.parent
    data_dir = (root / raw.get("data_dir", "data")).resolve()
    people = [Person(key=k, **(v or {})) for k, v in (raw.get("people") or {}).items()]
    if not people:
        raise ValueError("config: at least one person is required under 'people'")
    sources = [Person(key=k, **(v or {})) for k, v in (raw.get("sources") or {}).items()]
    target = raw.get("target")
    cfg = Config(
        root=root,
        data_dir=data_dir,
        target=(data_dir / target) if target else None,
        people=people,
        sources=sources,
        grid=_mk(Grid, raw.get("grid")),
        print=_mk(Print, raw.get("print")),
        tint=float(raw.get("tint", 0.15)),
        color_shift=float(raw.get("color_shift", 0.0)),
        tone_match=bool(raw.get("tone_match", True)),
        reuse=_mk(Reuse, raw.get("reuse")),
        weights=_mk(Weights, raw.get("weights")),
        pins=[Pin(**p) for p in raw.get("pins") or []],
        prep=_mk(Prep, raw.get("prep")),
        target_faces=raw.get("target_faces") or [],
        target_people=raw.get("target_people") or [],
    )
    if not 0 <= cfg.tint <= 0.4:
        raise ValueError("config: tint must be between 0 and 0.4")
    return cfg
