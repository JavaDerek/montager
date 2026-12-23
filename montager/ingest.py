"""Stage 1: unzip album downloads into raw/<person>/ and label files by content hash.

Zips are read only; they are never modified or deleted. Each zip extracts into
its own folder (raw/<key>/<zip stem>/) so file names from different batches
never collide. Progress is kept in work/ingest_state.json so reruns skip done work.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .config import Config

MEDIA_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".gif", ".tif", ".tiff",
             ".bmp", ".dng", ".mp4", ".mov", ".m4v", ".avi", ".3gp", ".mkv", ".webm", ".mpg", ".wmv", ".flv", ".mts", ".m2ts", ".mpeg"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".3gp", ".mkv", ".webm", ".mpg", ".wmv", ".flv", ".mts", ".m2ts", ".mpeg"}


def _load(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def _save(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def _safe_members(zf: zipfile.ZipFile):
    for m in zf.infolist():
        name = Path(m.filename)
        if m.is_dir() or name.is_absolute() or ".." in name.parts:
            continue
        yield m


def unzip_all(cfg: Config) -> dict:
    state_p = cfg.work / "ingest_state.json"
    state = _load(state_p, {"zips": {}})
    for person in cfg.folders:
        for z in sorted((cfg.zips / person.key).glob("*.zip")):
            key = f"{person.key}/{z.name}"
            sig = [z.stat().st_size, int(z.stat().st_mtime)]
            if state["zips"].get(key, {}).get("sig") == sig:
                continue
            dest = cfg.raw / person.key / z.stem
            n = 0
            with zipfile.ZipFile(z) as zf:
                bad = zf.testzip()
                if bad:
                    raise RuntimeError(f"{z}: corrupt member {bad}; re-download this zip")
                for m in _safe_members(zf):
                    out = dest / Path(m.filename).name
                    if not (out.exists() and out.stat().st_size == m.file_size):
                        out.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(m) as src, open(out, "wb") as dst:
                            while chunk := src.read(1 << 20):
                                dst.write(chunk)
                        # keep the zip entry time as mtime: a date fallback for files without EXIF
                        ts = time.mktime(m.date_time + (0, 0, -1))
                        os.utime(out, (ts, ts))
                    n += 1
            state["zips"][key] = {"sig": sig, "files": n}
            _save(state_p, state)
            print(f"unzipped {key}: {n} files")
    return state


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def build_index(cfg: Config) -> dict:
    """Hash every raw file (cached by size+mtime) and label each unique hash by person set."""
    cache_p = cfg.work / "hash_cache.json"
    cache = _load(cache_p, {})
    by_hash: dict[str, dict] = {}
    person_keys = {p.key for p in cfg.people}
    for person in cfg.folders:
        for f in sorted((cfg.raw / person.key).rglob("*")):
            if not f.is_file() or f.name.startswith("."):
                continue
            rel = str(f.relative_to(cfg.data_dir))
            sig = [f.stat().st_size, int(f.stat().st_mtime)]
            c = cache.get(rel)
            if not c or c["sig"] != sig:
                c = cache[rel] = {"sig": sig, "sha": sha256(f)}
            e = by_hash.setdefault(c["sha"], {"paths": [], "people": [], "sources": []})
            e["paths"].append(rel)
            bucket = e["people"] if person.key in person_keys else e["sources"]
            if person.key not in bucket:
                bucket.append(person.key)
    _save(cache_p, cache)
    for e in by_hash.values():
        e["people"].sort()
        e["label"] = "+".join(e["people"]) or "unlabelled:" + "+".join(sorted(e["sources"]))
        ext = Path(e["paths"][0]).suffix.lower()
        e["kind"] = "video" if ext in VIDEO_EXT else ("image" if ext in MEDIA_EXT else "other")
    _save(cfg.work / "index.json", by_hash)
    return by_hash


def report(cfg: Config, by_hash: dict) -> str:
    lines = []
    for person in cfg.folders:
        files = [p for e in by_hash.values() for p in e["paths"] if p.startswith(f"raw/{person.key}/")]
        media = [p for p in files if Path(p).suffix.lower() in MEDIA_EXT]
        uniq = {h for h, e in by_hash.items() if person.key in e["people"] + e.get("sources", [])}
        exp = person.album_count
        want = None if exp is None else exp - person.skipped
        n_uniq_media = sum(1 for h in uniq if by_hash[h]["kind"] in ("image", "video"))
        status = "" if want is None else ("OK" if n_uniq_media >= want else f"SHORT by {want - n_uniq_media}")
        line = f"{person.key} ({person.label}): {len(files)} files, {len(media)} media, {len(uniq)} unique"
        if want is not None:
            line += f"; album says {exp}, {person.skipped} skipped on purpose, expect {want}: {status}"
        lines.append(line)
    labels = Counter((e["label"], e["kind"]) for e in by_hash.values())
    lines.append("by label/kind: " + ", ".join(f"{l}/{k}={n}" for (l, k), n in sorted(labels.items())))
    return "\n".join(lines)


def run(cfg: Config) -> str:
    unzip_all(cfg)
    idx = build_index(cfg)
    r = report(cfg, idx)
    print(r)
    return r
