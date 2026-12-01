"""Full-field DIC: track a grid of pixel patches across the whole ROI.

Needs a surface with a random pattern (speckle). Patches whose pattern is
too faint are skipped up front, and the user is told how many survived.
If the 4 dots can be found, they are tracked too, and the two answers are
compared at the end as a sanity check.
"""

from __future__ import annotations

import numpy as np

from ..imaging import band_pass, clip_roi, prepare_for_matching
from ..specimen import find_strip
from ..markers import DetectionParams
from .base import TrackingError, lk_params, match_points
from .dot_patch import DotPatchTracker

REFRESH_BELOW = 0.6   # move the reference forward when fewer than this share of points match
LOW_TEXTURE_WARNING = 0.5


class FullFieldTracker:
    def __init__(self, n_frames: int, roi, detection: DetectionParams | None, settings: dict):
        self.roi = roi
        self.spacing = int(settings["grid_spacing"])
        self.half = int(settings["patch_size"]) // 2
        self.min_texture = float(settings["min_texture"])
        self.lk = lk_params(settings)
        self.tolerance = float(settings["match_tolerance"])
        self.max_jump = float(settings["max_jump"])
        self._n = n_frames
        self.notes: list[str] = []
        self.reference_updates = 0
        self.dot_checker = (DotPatchTracker(n_frames, roi, detection, settings)
                            if detection is not None else None)

    def _build_grid(self, gray: np.ndarray) -> None:
        x, y, w, h = clip_roi(self.roi, gray.shape)
        xs = np.arange(x + self.half, x + w - self.half, self.spacing, dtype=np.float32)
        ys = np.arange(y + self.half, y + h - self.half, self.spacing, dtype=np.float32)
        if len(xs) < 3 or len(ys) < 3:
            raise TrackingError("The ROI is too small for full-field DIC. Draw a bigger box "
                                "in the tuner or reduce 'Grid spacing' / 'Patch size'.")
        gx, gy = np.meshgrid(xs, ys)
        self.grid_ref = np.stack([gx, gy], axis=-1)              # (rows, cols, 2)

        pattern = band_pass(gray)
        texture = np.array([pattern[int(py) - self.half:int(py) + self.half + 1,
                                    int(px) - self.half:int(px) + self.half + 1].std()
                            for px, py in self.grid_ref.reshape(-1, 2)])
        self.active = texture >= self.min_texture                # points worth tracking
        strip = find_strip(gray, centre_x=x + w / 2)
        if strip is not None:                                    # only points fully on the specimen
            flat = self.grid_ref.reshape(-1, 2)
            left = np.interp(flat[:, 1], strip.rows, strip.left, left=np.inf, right=np.inf)
            right = np.interp(flat[:, 1], strip.rows, strip.right, left=-np.inf, right=-np.inf)
            self.active &= (flat[:, 0] - self.half > left + 3) & (flat[:, 0] + self.half < right - 3)
        share = self.active.mean()
        self.notes.append(f"Full-field DIC: {share:.0%} of grid points are on the specimen and have enough "
                          f"surface texture (min {self.min_texture:g} grey levels); the rest are left blank.")
        if share < LOW_TEXTURE_WARNING:
            self.notes.append("WARNING: most of the surface has too little pattern for full-field DIC. "
                              "Results come from a few patches only. A speckle pattern, or the "
                              "'Dot patches + edges' method, will give more reliable strain.")
        if not self.active.any():
            raise TrackingError("No part of the ROI has enough surface texture for full-field DIC. "
                                "Lower 'Min texture' or use a dot-based method.")

    def start(self, index: int, gray: np.ndarray) -> None:
        self._build_grid(gray)
        rows, cols, _ = self.grid_ref.shape
        self.grid_pos = np.full((self._n, rows, cols, 2), np.nan, np.float32)
        flat = self.grid_ref.reshape(-1, 2)
        gray_raw, gray = gray, prepare_for_matching(gray)
        self.ref_img = gray
        self.ref_ids = np.flatnonzero(self.active)
        self.ref_pts = flat[self.ref_ids].copy()
        self.last = np.full_like(flat, np.nan)
        self.last[self.ref_ids] = self.ref_pts
        self.prev_img, self.prev_pos = gray, self.last.copy()
        self.grid_pos[index].reshape(-1, 2)[self.ref_ids] = self.ref_pts
        if self.dot_checker is not None:
            try:
                self.dot_checker.start(index, gray_raw)
            except TrackingError:
                self.dot_checker = None

    def _match(self, gray):
        guess = self.last[self.ref_ids]
        points, ok = match_points(self.ref_img, self.ref_pts, gray, guess, self.lk, self.tolerance)
        ok &= ~(np.linalg.norm(points - guess, axis=1) > self.max_jump)
        return points, ok

    def step(self, index: int, gray: np.ndarray) -> bool:
        gray_raw, gray = gray, prepare_for_matching(gray)
        points, ok = self._match(gray)
        if ok.mean() < REFRESH_BELOW and self.prev_img is not self.ref_img:
            usable = np.flatnonzero(np.isfinite(self.prev_pos).all(axis=1))
            if len(usable):
                self.ref_img, self.ref_ids = self.prev_img, usable
                self.ref_pts = self.prev_pos[usable].copy()
                self.reference_updates += 1
                points, ok = self._match(gray)

        current = np.full_like(self.last, np.nan)
        current[self.ref_ids[ok]] = points[ok]
        self.last[self.ref_ids[ok]] = points[ok]
        self.grid_pos[index] = current.reshape(self.grid_pos.shape[1:])
        self.prev_img, self.prev_pos = gray, current

        dots_ok = self.dot_checker.step(index, gray_raw) if self.dot_checker is not None else True
        return bool(ok.mean() >= 0.3) and dots_ok
