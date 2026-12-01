"""Shared pieces for all trackers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


class TrackingError(RuntimeError):
    """Tracking cannot start or continue; the message is shown to the user."""


@dataclass
class TrackResult:
    mode: str
    frame_numbers: np.ndarray            # (n,) frame index taken from each file name
    times: np.ndarray                    # (n,) seconds
    image_paths: list[Path]
    angle: float                         # rotation applied to every image
    dots: np.ndarray | None = None       # (n, 4, 2) dot centres in pixels, NaN when lost
    lateral_profile: np.ndarray | None = None  # (n, k) lateral strain on k rows along the strip
    edge_rows0: np.ndarray | None = None  # (k,) those rows as they were in the first frame
    gauge_rows: np.ndarray | None = None  # (k,) True for rows between the dots
    edge_snapshots: dict = field(default_factory=dict)  # frame index -> (rows, left x, right x)
    anchors: np.ndarray | None = None    # (n, 4) y of: top grip, top dots, bottom dots, bottom grip
    grid_ref: np.ndarray | None = None   # (rows, cols, 2) full-field points in the first frame
    grid_pos: np.ndarray | None = None   # (n, rows, cols, 2) where those points are in each frame
    break_index: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def n_frames(self) -> int:
        return len(self.frame_numbers)

    def truncate(self, end: int) -> None:
        """Drop every frame from `end` onwards (used after a break)."""
        self.frame_numbers = self.frame_numbers[:end]
        self.times = self.times[:end]
        self.image_paths = self.image_paths[:end]
        self.edge_snapshots = {i: v for i, v in self.edge_snapshots.items() if i < end}
        for name in ("dots", "lateral_profile", "grid_pos", "anchors"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value[:end])


def lk_params(settings: dict) -> dict:
    size = int(settings["patch_size"])
    return dict(
        winSize=(size, size),
        maxLevel=int(settings["pyramid_levels"]),
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )


def match_points(ref_img: np.ndarray, ref_pts: np.ndarray, cur_img: np.ndarray,
                 guess: np.ndarray, params: dict, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Find where each reference patch went in the current image.

    Every pixel in the patch around each point is compared (Lucas-Kanade
    matching, sub-pixel). The match is then run backwards; if it does not
    land back within `tolerance` pixels of where it started, it is rejected.

    Returns (positions (m, 2), ok mask (m,)).
    """
    if len(ref_pts) == 0:
        return np.empty((0, 2), np.float32), np.zeros(0, bool)
    start = ref_pts.reshape(-1, 1, 2).astype(np.float32)
    init = np.where(np.isfinite(guess), guess, ref_pts).reshape(-1, 1, 2).astype(np.float32)
    fwd, ok_f, _ = cv2.calcOpticalFlowPyrLK(ref_img, cur_img, start, init.copy(), **params)
    back, ok_b, _ = cv2.calcOpticalFlowPyrLK(cur_img, ref_img, fwd, start.copy(), **params)
    error = np.linalg.norm((back - start).reshape(-1, 2), axis=1)
    ok = (ok_f.ravel() == 1) & (ok_b.ravel() == 1) & (error < tolerance)
    ok &= np.isfinite(fwd.reshape(-1, 2)).all(axis=1)
    return fwd.reshape(-1, 2), ok


def hold_last(values: np.ndarray) -> np.ndarray:
    """Replace NaN entries with the last finite value along axis 0."""
    out = values.copy()
    for i in range(1, len(out)):
        missing = ~np.isfinite(out[i])
        out[i][missing] = out[i - 1][missing]
    return out


def row_mapper(anchors0: np.ndarray, anchors_now: np.ndarray):
    """Function giving where first-frame rows have moved to in this frame.

    Anchors are rows that are tracked (grips, dot rows). Between anchors the
    material is assumed to stretch evenly; beyond the outermost ones, the
    nearest stretch is continued.
    """
    ok = np.isfinite(anchors0) & np.isfinite(anchors_now)
    a0, a1 = anchors0[ok], anchors_now[ok]
    order = np.argsort(a0)
    a0, a1 = a0[order], a1[order]

    def to_now(rows0: np.ndarray) -> np.ndarray:
        if len(a0) == 0:
            return rows0.copy()
        if len(a0) == 1:
            return rows0 + (a1[0] - a0[0])
        out = np.interp(rows0, a0, a1)
        lo, hi = rows0 < a0[0], rows0 > a0[-1]
        slope_lo = (a1[1] - a1[0]) / (a0[1] - a0[0])
        slope_hi = (a1[-1] - a1[-2]) / (a0[-1] - a0[-2])
        out[lo] = a1[0] + (rows0[lo] - a0[0]) * slope_lo
        out[hi] = a1[-1] + (rows0[hi] - a0[-1]) * slope_hi
        return out

    return to_now
