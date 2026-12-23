"""Decode any supported photo to an sRGB, EXIF-upright numpy array. Never writes to the source."""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:  # HEIC then simply fails to decode and is reported
    pass

Image.MAX_IMAGE_PIXELS = 300_000_000
_SRGB = ImageCms.createProfile("sRGB")


def load_rgb(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Return uint8 HxWx3 sRGB, rotated per EXIF, optionally downscaled so max side <= max_side."""
    with Image.open(path) as im:
        im.load()
        if max_side and max(im.size) > max_side * 2:
            im.draft("RGB", (max_side, max_side))  # fast JPEG downscale
        im = ImageOps.exif_transpose(im)
        icc = im.info.get("icc_profile")
        if im.mode not in ("RGB", "L", "RGBA", "P", "I;16", "CMYK", "LA"):
            im = im.convert("RGB")
        if icc:
            try:
                src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
                im = ImageCms.profileToProfile(im, src, _SRGB, outputMode="RGB",
                                               renderingIntent=ImageCms.Intent.PERCEPTUAL)
            except Exception:
                im = im.convert("RGB")
        im = im.convert("RGB")
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        return np.asarray(im)


def taken_at(path: str | Path) -> str | None:
    """Best-effort capture date (ISO) from EXIF; None if absent."""
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769)
            for v in (sub.get(36867), sub.get(36868), ex.get(306)):
                if v:
                    return datetime.strptime(str(v).strip()[:19], "%Y:%m:%d %H:%M:%S").isoformat()
    except Exception:
        pass
    return None
