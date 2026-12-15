"""Frame sampling + face detection/cropping.

Detector priority: MTCNN (facenet-pytorch, MIT licence, general face detector) ->
OpenCV Haar cascade (ships with OpenCV) -> centre crop (logged as a fallback).
Crops are cached to disk per video so feature extraction / training is resumable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import LOG, get_device


def sample_frames(video_path: str | Path, n: int = 16) -> list[np.ndarray]:
    """Uniformly sample n RGB frames (H, W, 3, uint8)."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total <= 0:
        while True:  # some containers do not report frame count
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        if not frames:
            return []
        idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
        return [frames[i] for i in idx]
    for pos in np.linspace(0, total - 1, min(n, total)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


class FaceCropper:
    def __init__(self, size: int = 224, margin: float = 0.3, backend: str = "auto"):
        self.size, self.margin = size, margin
        self.backend = None
        self._mtcnn = None
        self._haar = None
        if backend in ("auto", "mtcnn"):
            try:
                from facenet_pytorch import MTCNN

                self._mtcnn = MTCNN(keep_all=False, select_largest=True, post_process=False, device=get_device())
                self.backend = "mtcnn"
            except Exception as e:  # pragma: no cover
                LOG.warning("MTCNN unavailable (%s); falling back to OpenCV Haar", e)
        if self.backend is None:
            import cv2

            try:
                self._haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                self.backend = "haar" if not self._haar.empty() else None
            except Exception:  # OpenCV 5 builds may ship without the cascade files
                self._haar = None
            if self.backend is None:
                LOG.warning("no face detector available: using centre crops (results must say so)")
                self.backend = "center"

    def _box(self, frame: np.ndarray):
        if self.backend == "mtcnn":
            from PIL import Image

            boxes, probs = self._mtcnn.detect(Image.fromarray(frame))
            if boxes is None or len(boxes) == 0:
                return None
            return boxes[int(np.argmax(probs))]
        if self.backend == "center":
            return None
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = self._haar.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return np.array([x, y, x + w, y + h], dtype=float)

    def crop(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return (face crop resized to size x size, found_face)."""
        import cv2

        H, W = frame.shape[:2]
        b = self._box(frame)
        found = b is not None
        if not found:
            s = min(H, W)
            b = np.array([(W - s) / 2, (H - s) / 2, (W + s) / 2, (H + s) / 2])
        x1, y1, x2, y2 = b
        w, h = x2 - x1, y2 - y1
        cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(w, h) * (1 + self.margin)
        x1, y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        x2, y2 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
        c = frame[y1:y2, x1:x2]
        if c.size == 0:
            c = frame
        return cv2.resize(c, (self.size, self.size), interpolation=cv2.INTER_AREA), found


def extract_face_crops(video_path, cropper: FaceCropper, n_frames: int = 16, cache_dir: str | Path | None = None):
    """Return (crops [N,H,W,3] uint8, face_found_rate). Cached as .npz when cache_dir is set."""
    if cache_dir:
        cache = Path(cache_dir) / (Path(video_path).stem + f"_{n_frames}.npz")
        if cache.exists():
            d = np.load(cache)
            return d["crops"], float(d["rate"])
    frames = sample_frames(video_path, n_frames)
    crops, found = [], []
    for f in frames:
        c, ok = cropper.crop(f)
        crops.append(c)
        found.append(ok)
    crops = np.stack(crops) if crops else np.zeros((0, cropper.size, cropper.size, 3), np.uint8)
    rate = float(np.mean(found)) if found else 0.0
    if cache_dir:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, crops=crops, rate=rate)
    return crops, rate
