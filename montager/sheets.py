"""Contact sheets: small labelled thumbnail grids for human review."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def contact_sheet(images: list[np.ndarray], labels: list[str] | None, out: Path,
                  cell: int = 160, cols: int = 10) -> Path:
    n = max(1, len(images))
    rows = (n + cols - 1) // cols
    lab_h = 18 if labels else 0
    sheet = np.full((rows * (cell + lab_h), cols * cell, 3), 24, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        h, w = im.shape[:2]
        s = cell / max(h, w)
        t = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        y0 = r * (cell + lab_h) + (cell - t.shape[0]) // 2
        x0 = c * cell + (cell - t.shape[1]) // 2
        sheet[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
        if labels:
            cv2.putText(sheet, labels[i][:22], (c * cell + 3, r * (cell + lab_h) + cell + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out
