"""Measuring the specimen's width from its two dark edge lines.

In the first frame, each edge line is located on every image row of the
strip (grip to grip when the region allows, otherwise between the dots).
In later frames, each row's edge profile is matched pixel-by-pixel against
its first-frame profile (sub-pixel, brightness-independent), so the width
change is measured directly. Width = right - left.

Rows are tied to the material: the tracker supplies a function that says
where a row from the first frame has moved to (using the dots, and the
grips when they are visible).
"""

from __future__ import annotations

import cv2
import numpy as np

from ..specimen import Strip
from .base import TrackingError

DOT_CLEARANCE = 8      # px kept clear of the dots when searching for an edge
TRACK_WINDOW = 8       # px either side of the last edge position searched each frame
EDGE_BLUR = 1.5        # px of smoothing before looking for the darkest point
MATCH_ITERATIONS = 8   # refinement steps when matching each row to the first frame
MAX_SHAPE_MISMATCH = 0.5  # rows whose edge profile no longer resembles the first frame are skipped


def _sample_rows(image: np.ndarray, rows: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Values at fractional x positions on whole rows (cubic interpolation).

    Done in numpy because OpenCV's remap rounds positions to 1/32 px, which
    is too coarse for strain this small.
    """
    w = image.shape[1]
    i = np.clip(np.floor(x).astype(int), 1, w - 3)
    t = np.clip(x - i, 0.0, 1.0)
    r = rows[:, None]
    p0, p1, p2, p3 = image[r, i - 1], image[r, i], image[r, i + 1], image[r, i + 2]
    return p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)))


def _normalise(profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove each row's average brightness and contrast.

    Without this, the light getting slightly brighter or dimmer shifts the
    matched edge position and shows up as fake lateral strain
    (about 0.00015 per grey level on the dbe0c images).
    """
    mean = profiles.mean(axis=1, keepdims=True)
    spread = profiles.std(axis=1)
    spread = np.where(spread > 1e-6, spread, 1.0)
    return (profiles - mean) / spread[:, None], spread


def _line_centre(profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sub-pixel centre of the dark line in each row, plus its darkest grey value.

    Uses the centre of mass of the part of the line darker than half-way
    between the line and the background. This stays steady even when the
    line is several pixels wide with a flat bottom.
    """
    darkest = profiles.min(axis=1)
    background = np.maximum(profiles[:, 0], profiles[:, -1])
    level = 0.5 * (darkest + background)
    weight = np.clip(level[:, None] - profiles, 0, None)
    total = weight.sum(axis=1)
    cols = np.arange(profiles.shape[1])
    centre = np.where(total > 0, (weight * cols).sum(axis=1) / np.where(total > 0, total, 1),
                      np.argmin(profiles, axis=1))
    return centre, darkest


class EdgeGauge:
    def __init__(self, settings: dict):
        self.search = int(settings["edge_search"])
        self.margin = int(settings["edge_margin"])
        self.min_contrast = float(settings["edge_min_contrast"])
        self.rows0: np.ndarray | None = None      # rows measured, as they were in the first frame
        self.gauge_rows: np.ndarray | None = None  # which of those lie between the dots
        self.left: np.ndarray | None = None
        self.right: np.ndarray | None = None
        self.width0: np.ndarray | None = None
        self._rows_now: np.ndarray | None = None

    @staticmethod
    def dot_rows(dots: np.ndarray) -> tuple[float, float]:
        return float(np.mean(dots[:2, 1])), float(np.mean(dots[2:, 1]))

    def start(self, gray: np.ndarray, dots: np.ndarray, strip: Strip | None,
              region: tuple[int, int]) -> None:
        """Find the edges on every row to be measured.

        strip: the detected strip (None = only measure between the dots).
        region: (first row, last row) the user's ROI allows.
        """
        top_dots, bottom_dots = self.dot_rows(dots)
        smooth = cv2.GaussianBlur(gray.astype(np.float64), (0, 0), EDGE_BLUR)
        if strip is not None:
            y0 = max(strip.top, region[0]) + self.margin
            y1 = min(strip.bottom, region[1]) - self.margin
            rows = np.arange(y0, y1)
            if len(rows) < 5:
                raise TrackingError("The region is too short to measure the specimen width.")
            self.left = np.interp(rows, strip.rows, strip.left)
            self.right = np.interp(rows, strip.rows, strip.right)
        else:
            rows = np.arange(int(np.ceil(top_dots + self.margin)), int(np.floor(bottom_dots - self.margin)))
            if len(rows) < 5:
                raise TrackingError("The dots are too close together to measure the width between them.")
            guesses = self._guess_from_dots(smooth, rows, dots)
            self.left = np.full(len(rows), float(guesses[0]))
            self.right = np.full(len(rows), float(guesses[1]))

        self.left, ok_l = self._refine(smooth, rows, self.left)
        self.right, ok_r = self._refine(smooth, rows, self.right)
        self.width0 = np.where(ok_l & ok_r, self.right - self.left, np.nan)
        if np.isfinite(self.width0).mean() < 0.5:
            raise TrackingError("The specimen edges are too faint on most rows.")
        self.rows0 = rows.astype(float)
        self.gauge_rows = (self.rows0 > top_dots + self.margin) & (self.rows0 < bottom_dots - self.margin)
        self._rows_now = self.rows0.copy()
        self._templates(smooth, rows)

    def _guess_from_dots(self, smooth, rows, dots) -> list[int]:
        mean_profile = smooth[rows[0]:rows[-1] + 1].mean(axis=0)
        width = smooth.shape[1]
        dots_left = float(min(dots[0, 0], dots[2, 0]))
        dots_right = float(max(dots[1, 0], dots[3, 0]))
        guesses = []
        for lo, hi in ((dots_left - self.search, dots_left - DOT_CLEARANCE),
                       (dots_right + DOT_CLEARANCE, dots_right + self.search)):
            lo, hi = int(max(1, lo)), int(min(width - 2, hi))
            if hi - lo < 3:
                raise TrackingError("No room beside the dots to look for the specimen edges.")
            pos = lo + int(np.argmin(mean_profile[lo:hi]))
            contrast = float(np.median(mean_profile[int(dots_left):int(dots_right)]) - mean_profile[pos])
            if contrast < self.min_contrast:
                raise TrackingError(
                    f"Could not find a clear specimen edge (contrast {contrast:.0f} < "
                    f"{self.min_contrast:.0f}). Try a larger 'Edge search distance'.")
            guesses.append(pos)
        return guesses

    def _refine(self, smooth: np.ndarray, rows: np.ndarray,
                centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = smooth.shape
        ok_rows = (rows >= 0) & (rows < h)
        safe_rows = np.clip(rows, 0, h - 1)
        start = np.clip(np.round(centres).astype(int) - TRACK_WINDOW, 0, w - 2 * TRACK_WINDOW - 1)
        cols = start[:, None] + np.arange(2 * TRACK_WINDOW + 1)[None, :]
        profiles = smooth[safe_rows[:, None], cols]
        pos, darkest = _line_centre(profiles)
        background = np.maximum(profiles[:, 0], profiles[:, -1])
        ok = ok_rows & ((background - darkest) >= self.min_contrast * 0.5)
        return np.where(ok, start + pos, centres), ok

    def _templates(self, smooth: np.ndarray, rows: np.ndarray) -> None:
        """Remember each row's edge profile in the first frame."""
        self._offsets = np.arange(-TRACK_WINDOW, TRACK_WINDOW + 1, dtype=float)
        self._templates_lr = [_normalise(_sample_rows(smooth, rows, centres[:, None] + self._offsets[None, :]))[0]
                              for centres in (self.left, self.right)]
        self._shift = [np.zeros(len(rows)), np.zeros(len(rows))]

    def _match_rows(self, smooth, grad, rows, centres, template, shift):
        """1-D Lucas-Kanade: slide each row's profile until it best matches the template."""
        rows = np.clip(rows, 0, smooth.shape[0] - 1)
        d = shift.copy()
        for _ in range(MATCH_ITERATIONS):
            x = centres[:, None] + d[:, None] + self._offsets[None, :]
            current, spread = _normalise(_sample_rows(smooth, rows, x))
            slope = _sample_rows(grad, rows, x) / spread[:, None]
            denom = (slope * slope).sum(axis=1)
            step = np.where(denom > 1e-6, ((template - current) * slope).sum(axis=1) / np.where(denom > 1e-6, denom, 1), 0)
            d += np.clip(step, -2, 2)
            if np.abs(step).max() < 1e-3:
                break
        residual = np.sqrt(((template - current) ** 2).mean(axis=1))
        ok = (residual < MAX_SHAPE_MISMATCH) & (np.abs(d - shift) < TRACK_WINDOW / 2)
        return d, ok

    def measure(self, gray: np.ndarray, rows_now: np.ndarray) -> np.ndarray:
        """Lateral strain on every measured row for this frame (NaN where unreadable).

        rows_now: where each first-frame row (self.rows0) sits in this frame.
        """
        rows = np.round(rows_now).astype(int)
        inside = (rows >= 0) & (rows < gray.shape[0])
        smooth = cv2.GaussianBlur(gray.astype(np.float64), (0, 0), EDGE_BLUR)
        grad = np.gradient(smooth, axis=1)
        found = []
        for side, centres in enumerate((self.left, self.right)):
            d, ok = self._match_rows(smooth, grad, rows, centres, self._templates_lr[side], self._shift[side])
            ok &= inside
            self._shift[side] = np.where(ok, d, self._shift[side])
            found.append((d, ok))
        (dl, ok_l), (dr, ok_r) = found
        self._rows_now = rows_now
        width = np.where(ok_l & ok_r, self.width0 + dr - dl, np.nan)
        return width / self.width0 - 1.0

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rows, left edge x, right edge x) as of the last measured frame."""
        return (self._rows_now.astype(np.float32), (self.left + self._shift[0]).astype(np.float32),
                (self.right + self._shift[1]).astype(np.float32))
