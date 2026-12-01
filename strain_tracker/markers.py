"""Finding the four dark dots by turning the image black-and-white.

Used by Classic mode on every frame, and by the other modes to find the
dots in the first frame. The tuner calls the same functions, so what you
see while tuning is exactly what the tracker sees.

Dot order everywhere: 0 = top-left, 1 = top-right, 2 = bottom-left, 3 = bottom-right.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

DOT_COUNT = 4


@dataclass
class DetectionParams:
    block_size: int = 31      # neighbourhood used to decide "dark" vs "light"
    c_value: int = 25         # how much darker than the neighbourhood a pixel must be
    invert: bool = False      # set when dots are lighter than the background
    min_area: int = 20
    max_area: int = 2000
    min_roundness: float = 0.3
    cleanup_kernel: int = 3

    @classmethod
    def from_config(cls, tuning: dict[str, Any], settings: dict[str, Any]) -> "DetectionParams":
        block = int(tuning.get("block_size", cls.block_size))
        block = max(3, block if block % 2 else block + 1)  # OpenCV needs an odd size >= 3
        return cls(
            block_size=block,
            c_value=int(tuning.get("c_val", cls.c_value)),
            invert=bool(tuning.get("invert", 0)),
            min_area=int(tuning.get("min_area", cls.min_area)),
            max_area=int(tuning.get("max_area", cls.max_area)),
            min_roundness=float(settings.get("min_roundness", cls.min_roundness)),
            cleanup_kernel=int(settings.get("cleanup_kernel", cls.cleanup_kernel)),
        )


def binarize(gray: np.ndarray, params: DetectionParams) -> np.ndarray:
    """White where a dot might be, black elsewhere."""
    mode = cv2.THRESH_BINARY_INV if params.invert else cv2.THRESH_BINARY
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, mode,
                                   blockSize=params.block_size, C=params.c_value)
    mask = binary if params.invert else cv2.bitwise_not(binary)
    k = max(1, params.cleanup_kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def find_blobs(gray: np.ndarray, params: DetectionParams) -> list[tuple[float, float, int]]:
    """All dot-like blobs as (x, y, area), largest first."""
    mask = binarize(gray, params)
    count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    blobs = []
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if not params.min_area <= area <= params.max_area:
            continue
        if min(w, h) / max(w, h) < params.min_roundness:
            continue
        blobs.append((float(centres[i][0]), float(centres[i][1]), area))
    blobs.sort(key=lambda b: b[2], reverse=True)
    return blobs


def order_corners(points: np.ndarray) -> np.ndarray:
    """Sort 4 points into top-left, top-right, bottom-left, bottom-right."""
    by_y = points[np.argsort(points[:, 1])]
    top = by_y[:2][np.argsort(by_y[:2, 0])]
    bottom = by_y[2:][np.argsort(by_y[2:, 0])]
    return np.vstack([top, bottom])


def detect_dots(gray: np.ndarray, params: DetectionParams,
                offset: tuple[int, int] = (0, 0)) -> np.ndarray | None:
    """The 4 largest blobs, ordered, in full-image coordinates. None if fewer than 4."""
    blobs = find_blobs(gray, params)
    if len(blobs) < DOT_COUNT:
        return None
    points = np.array([[x + offset[0], y + offset[1]] for x, y, _ in blobs[:DOT_COUNT]])
    return order_corners(points)
