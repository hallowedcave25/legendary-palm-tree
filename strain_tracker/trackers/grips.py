"""Following the two grips, so strain outside the dots can be estimated.

The point where the strip disappears into each grip is followed with the
same pixel-patch matching as the dots. Strain between a grip and the
nearest dots then comes from how that distance changes. Any slipping of
the specimen inside the grip is counted as strain too.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..specimen import Strip
from .base import lk_params, match_points

BAND_ABOVE, BAND_BELOW = 15, 6   # rows searched for features around each grip line
SIDE_REACH = 25                  # px beyond the strip edges searched for features
MIN_POINTS = 2


class GripAnchors:
    def __init__(self, settings: dict):
        self.lk = lk_params(settings)
        self.tolerance = float(settings["match_tolerance"])
        self.lines: dict[str, dict] = {}

    def _features(self, prepared: np.ndarray, y: int, strip: Strip, inward: int) -> np.ndarray:
        h, w = prepared.shape
        left, right = strip.edges_at(y)
        mask = np.zeros_like(prepared)
        y_lo = max(0, y - (BAND_ABOVE if inward > 0 else BAND_BELOW))
        y_hi = min(h, y + (BAND_BELOW if inward > 0 else BAND_ABOVE))
        x_lo, x_hi = int(max(0, left - SIDE_REACH)), int(min(w, right + SIDE_REACH))
        mask[y_lo:y_hi, x_lo:x_hi] = 255
        points = cv2.goodFeaturesToTrack(prepared, maxCorners=12, qualityLevel=0.05, minDistance=5, mask=mask)
        if points is None or len(points) < MIN_POINTS:
            return np.array([[left, y - inward * 3], [right, y - inward * 3]], np.float32)
        return points.reshape(-1, 2).astype(np.float32)

    def start(self, prepared: np.ndarray, strip: Strip, region: tuple[int, int]) -> None:
        """Set up whichever grip lines fall inside the region."""
        self.ref = prepared
        for name, y, inward, inside in (("top", strip.top, +1, strip.top >= region[0] - 2),
                                        ("bottom", strip.bottom, -1, strip.bottom <= region[1] + 2)):
            if inside:
                pts = self._features(prepared, y, strip, inward)
                self.lines[name] = {"y0": float(y), "pts": pts, "last": pts.copy()}

    @property
    def found(self) -> bool:
        return bool(self.lines)

    def first_rows(self) -> tuple[float, float]:
        return (self.lines["top"]["y0"] if "top" in self.lines else np.nan,
                self.lines["bottom"]["y0"] if "bottom" in self.lines else np.nan)

    def step(self, prepared: np.ndarray) -> tuple[float, float]:
        """Current row of the top and bottom grip lines (NaN if lost or not visible)."""
        out = []
        for name in ("top", "bottom"):
            line = self.lines.get(name)
            if line is None:
                out.append(np.nan)
                continue
            pos, ok = match_points(self.ref, line["pts"], prepared, line["last"], self.lk, self.tolerance)
            if ok.sum() < MIN_POINTS:
                out.append(np.nan)
                continue
            line["last"][ok] = pos[ok]
            out.append(line["y0"] + float(np.median(pos[ok, 1] - line["pts"][ok, 1])))
        return out[0], out[1]
