"""Small image helpers shared by the tuner and every tracker."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    """Rotate about the image centre, keeping the same size."""
    if not angle:
        return gray
    h, w = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def read_gray(path: Path, angle: float = 0.0) -> np.ndarray | None:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    return rotate(gray, angle)


def clip_roi(roi, shape) -> tuple[int, int, int, int]:
    """Clamp an (x, y, w, h) box to the image. A missing box means the whole image."""
    img_h, img_w = shape[:2]
    if not roi or len(roi) != 4 or roi[2] <= 0 or roi[3] <= 0:
        return 0, 0, img_w, img_h
    x, y, w, h = (int(v) for v in roi)
    x, y = max(0, min(x, img_w - 1)), max(0, min(y, img_h - 1))
    return x, y, max(1, min(w, img_w - x)), max(1, min(h, img_h - y))


def band_pass(gray: np.ndarray) -> np.ndarray:
    """Keep only fine surface pattern (removes noise and slow shading)."""
    g = gray.astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), 0.8) - cv2.GaussianBlur(g, (0, 0), 4.0)


def prepare_for_matching(gray: np.ndarray) -> np.ndarray:
    """Version of the image used for patch matching.

    Slow shading is removed and the contrast is scaled to a fixed level, so
    the light getting a little brighter or dimmer between frames does not
    show up as fake movement.
    """
    g = gray.astype(np.float32)
    detail = g - cv2.GaussianBlur(g, (0, 0), 8.0)
    spread = float(np.median(np.abs(detail))) * 1.4826
    detail /= max(spread, 1e-3)
    return np.clip(detail * 6.0 + 128.0, 0, 255).astype(np.uint8)
