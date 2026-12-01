"""Dot-patch tracking: sub-pixel matching of the pixel patch around each dot.

The dots are found once in the first frame. After that, the whole patch
around each dot (every pixel, not just a black/white outline) is matched
against the first frame. Comparing with the first frame rather than the
previous one stops small errors from piling up. If a dot's shape has
changed too much to match, the reference is moved up to the most recent
frame where all four dots were found.

Matching runs on a brightness-normalised copy of each image, so slow
lighting changes don't look like movement.

With edges switched on, the strip's width is also measured on every row
(grip to grip when the region allows), and the grips are followed so the
material rows can be mapped from frame to frame.
"""

from __future__ import annotations

import numpy as np

from ..imaging import clip_roi, prepare_for_matching
from ..markers import DOT_COUNT, DetectionParams, detect_dots
from ..specimen import find_strip
from .base import TrackingError, lk_params, match_points, row_mapper
from .edges import EdgeGauge
from .grips import GripAnchors


class DotPatchTracker:
    def __init__(self, n_frames: int, roi, detection: DetectionParams, settings: dict,
                 measure_edges: bool = False, keep: set[int] | None = None):
        self.roi = roi
        self.detection = detection
        self.settings = settings
        self.lk = lk_params(settings)
        self.tolerance = float(settings["match_tolerance"])
        self.max_jump = float(settings["max_jump"])
        self.dots = np.full((n_frames, DOT_COUNT, 2), np.nan, np.float32)
        self.anchors = np.full((n_frames, 4), np.nan, np.float32)
        self.edges = EdgeGauge(settings) if measure_edges else None
        self.grips: GripAnchors | None = None
        self.lateral_profile: np.ndarray | None = None
        self.snapshots: dict[int, tuple] = {}
        self.keep = keep or set()
        self.reference_updates = 0
        self.notes: list[str] = []
        self._n = n_frames

    def start(self, index: int, gray: np.ndarray) -> None:
        x, y, w, h = clip_roi(self.roi, gray.shape)
        dots = detect_dots(gray[y:y + h, x:x + w], self.detection, offset=(x, y))
        if dots is None:
            raise TrackingError("Could not find the 4 dots in the first image. "
                                "Open the tuner and adjust the box and sliders until 4 dots are marked.")
        dots = dots.astype(np.float32)
        prepared = prepare_for_matching(gray)
        self.ref_img, self.ref_pts = prepared, dots.copy()
        self.anchor_img, self.anchor_pts = prepared, dots.copy()
        self.last = dots.copy()
        self.dots[index] = dots
        if self.edges is not None:
            self._start_edges(index, gray, prepared, dots, (y, y + h))

    def _start_edges(self, index, gray, prepared, dots, region) -> None:
        strip = find_strip(gray, centre_x=float(dots[:, 0].mean()),
                           min_contrast=float(self.settings["edge_min_contrast"]))
        if strip is None:
            self.notes.append("Could not trace the strip edges beyond the dots; width is measured "
                              "between the dots only.")
        try:
            self.edges.start(gray, dots, strip, region)
        except TrackingError as exc:
            self.notes.append(f"Edge measurement turned off: {exc} Lateral strain uses the dots instead.")
            self.edges = None
            return
        if strip is not None:
            self.grips = GripAnchors(self.settings)
            self.grips.start(prepared, strip, region)
            if not self.grips.found:
                self.grips = None
        top_grip, bottom_grip = self.grips.first_rows() if self.grips else (np.nan, np.nan)
        self.anchors[index] = (top_grip, *EdgeGauge.dot_rows(dots), bottom_grip)
        self.anchors0 = self.anchors[index].copy()
        self.lateral_profile = np.full((self._n, len(self.edges.rows0)), np.nan, np.float32)
        self.lateral_profile[index] = 0.0
        if index in self.keep:
            self.snapshots[index] = self.edges.snapshot()

    def step(self, index: int, gray: np.ndarray) -> bool:
        prepared = prepare_for_matching(gray)
        points, ok = match_points(self.ref_img, self.ref_pts, prepared, self.last, self.lk, self.tolerance)
        if not ok.all() and self.anchor_img is not self.ref_img:
            retry, retry_ok = match_points(self.anchor_img, self.anchor_pts, prepared, self.last,
                                           self.lk, self.tolerance)
            if retry_ok.sum() > ok.sum():
                self.ref_img, self.ref_pts = self.anchor_img, self.anchor_pts.copy()
                points, ok = retry, retry_ok
                self.reference_updates += 1

        ok &= np.linalg.norm(points - self.last, axis=1) <= self.max_jump
        self.dots[index][ok] = points[ok]
        self.last[ok] = points[ok]
        if ok.all():
            self.anchor_img, self.anchor_pts = prepared, points.astype(np.float32).copy()
            if self.edges is not None:
                self._measure_edges(index, gray, prepared, points)
        return ok.sum() >= DOT_COUNT - 1

    def _measure_edges(self, index, gray, prepared, points) -> None:
        top_grip, bottom_grip = self.grips.step(prepared) if self.grips else (np.nan, np.nan)
        self.anchors[index] = (top_grip, *EdgeGauge.dot_rows(points), bottom_grip)
        to_now = row_mapper(self.anchors0, self.anchors[index])
        self.lateral_profile[index] = self.edges.measure(gray, to_now(self.edges.rows0))
        if index in self.keep:
            self.snapshots[index] = self.edges.snapshot()
