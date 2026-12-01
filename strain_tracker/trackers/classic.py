"""Classic mode: the original method.

Each frame is turned black-and-white inside the ROI, dot-like blobs are
found, and each dot is matched to the nearest blob from the previous frame.
Kept so new results can be compared with older ones.
"""

from __future__ import annotations

import numpy as np

from ..imaging import clip_roi
from ..markers import DOT_COUNT, DetectionParams, detect_dots, find_blobs
from .base import TrackingError


class ClassicTracker:
    def __init__(self, n_frames: int, roi, detection: DetectionParams, settings: dict):
        self.roi = roi
        self.detection = detection
        self.max_jump = float(settings["max_jump"])
        self.dots = np.full((n_frames, DOT_COUNT, 2), np.nan, np.float32)
        self.notes: list[str] = []

    def _crop(self, gray):
        x, y, w, h = clip_roi(self.roi, gray.shape)
        return gray[y:y + h, x:x + w], (x, y)

    def start(self, index: int, gray: np.ndarray) -> None:
        crop, offset = self._crop(gray)
        dots = detect_dots(crop, self.detection, offset)
        if dots is None:
            raise TrackingError("Could not find the 4 dots in the first image. "
                                "Open the tuner and adjust it until 4 dots are marked.")
        self.last = dots.astype(np.float32)
        self.dots[index] = self.last

    def step(self, index: int, gray: np.ndarray) -> bool:
        crop, (ox, oy) = self._crop(gray)
        blobs = np.array([[x + ox, y + oy] for x, y, _ in find_blobs(crop, self.detection)])
        if len(blobs) == 0:
            return False
        used: set[int] = set()
        found = 0
        for d, previous in enumerate(self.last):
            distances = np.linalg.norm(blobs - previous, axis=1)
            for j in np.argsort(distances):
                if j in used or distances[j] > self.max_jump:
                    continue
                used.add(int(j))
                self.dots[index, d] = blobs[j]
                self.last[d] = blobs[j]
                found += 1
                break
        return found >= DOT_COUNT - 1
