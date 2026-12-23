"""Local face detection (YuNet) and recognition (SFace) via OpenCV. Nothing leaves the machine."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SFACE_MATCH = 0.363   # OpenCV's published cosine threshold for SFace "same person"


class FaceEngine:
    def __init__(self, model_dir: Path, det_size: int = 1280):
        det = model_dir / "face_detection_yunet_2023mar.onnx"
        rec = model_dir / "face_recognition_sface_2021dec.onnx"
        for m in (det, rec):
            if not m.exists():
                raise FileNotFoundError(f"missing model {m}; run scripts/get_models.sh (see README 'Install')")
        self.det = cv2.FaceDetectorYN.create(str(det), "", (320, 320), 0.8, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(str(rec), "")
        self.det_size = det_size

    def detect(self, rgb: np.ndarray) -> list[dict]:
        """Faces in rgb (uint8 HxWx3) as dicts with box [x,y,w,h] in rgb's pixel space, score, emb."""
        h, w = rgb.shape[:2]
        s = min(1.0, self.det_size / max(h, w))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, found = self.det.detect(small)
        out = []
        if found is None:
            return out
        for f in found:
            f_full = f.copy()
            f_full[:14] /= s
            aligned = self.rec.alignCrop(bgr, f_full)
            emb = self.rec.feature(aligned).flatten()
            emb = emb / (np.linalg.norm(emb) + 1e-9)
            x, y, bw, bh = (float(v) for v in f_full[:4])
            out.append({"box": [x, y, bw, bh], "score": float(f[14]), "emb": emb.astype(np.float32)})
        return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def dominant_cluster(embs: np.ndarray, iters: int = 5, thresh: float = SFACE_MATCH) -> np.ndarray:
    """Indices of the largest mutually-similar group: seed with the medoid, refine with the mean."""
    if len(embs) == 0:
        return np.array([], dtype=int)
    sims = embs @ embs.T
    seed = int(np.argmax((sims > thresh).sum(1)))
    centre = embs[seed]
    members = np.array([seed])
    for _ in range(iters):
        members = np.where(embs @ centre > thresh)[0]
        centre = embs[members].mean(0)
        centre /= np.linalg.norm(centre) + 1e-9
    return members
