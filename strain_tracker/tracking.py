"""Runs the chosen tracker over every selected image."""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

from .dataset import Dataset, frame_number
from .contours import pick_frames
from .imaging import read_gray
from .markers import DetectionParams
from .trackers import ClassicTracker, DotPatchTracker, FullFieldTracker, TrackingError, TrackResult
from .trackers.base import hold_last

log = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None]
StopFn = Callable[[], bool]


class Cancelled(Exception):
    """The user pressed Cancel."""


def select_frames(dataset: Dataset, settings: dict) -> list:
    paths = dataset.images[:: max(1, int(settings["frame_step"]))]
    limit = int(settings["max_frames"])
    return paths[:limit] if limit > 0 else paths


def build_tracker(mode: str, n: int, dataset: Dataset, settings: dict, keep: set[int]):
    roi = dataset.tuning.get("roi")
    detection = DetectionParams.from_config(dataset.tuning, settings)
    if mode == "classic":
        return ClassicTracker(n, roi, detection, settings)
    if mode == "dot_patch":
        return DotPatchTracker(n, roi, detection, settings, measure_edges=False)
    if mode == "dot_patch_edges":
        return DotPatchTracker(n, roi, detection, settings, measure_edges=True, keep=keep)
    if mode == "full_field":
        return FullFieldTracker(n, roi, detection, settings)
    raise ValueError(f"Unknown tracking method: {mode}")


def run_tracking(dataset: Dataset, settings: dict,
                 progress: ProgressFn | None = None,
                 should_stop: StopFn | None = None) -> TrackResult:
    mode = settings["tracker_mode"]
    paths = select_frames(dataset, settings)
    n = len(paths)
    angle = float(dataset.tuning.get("rotation", 0) or 0)
    seconds = dataset.calibration.seconds_per_frame
    frames = np.array([frame_number(p) for p in paths])
    if (frames < 0).any():
        frames = np.arange(n) * max(1, int(settings["frame_step"]))

    keep = set(pick_frames(frames, int(settings["contour_interval"]))[0]) if settings["plot_contours"] else set()
    tracker = build_tracker(mode, n, dataset, settings, keep)
    break_after = int(settings["lost_frames_for_break"])
    log_every = int(settings["log_every"])

    log.info("Tracking %d frames with '%s'...", n, mode)
    started = False
    lost_streak = 0
    break_index = None
    detections = 0

    for i, path in enumerate(paths):
        if should_stop and should_stop():
            raise Cancelled()
        gray = read_gray(path, angle)
        if gray is None:
            log.warning("Could not read %s; skipping.", path.name)
            ok = False
        elif not started:
            tracker.start(i, gray)
            started, ok = True, True
        else:
            ok = tracker.step(i, gray)

        detections += int(ok)
        lost_streak = 0 if ok else lost_streak + 1
        if started and break_after and lost_streak >= break_after:
            break_index = i - lost_streak + 1
            log.info("Specimen break detected at frame %d; stopping.", frames[break_index])
            break
        if progress:
            progress(i + 1, n)
        if (i + 1) % log_every == 0:
            log.info("  %d/%d frames (tracked: %d)", i + 1, n, detections)

    if not started:
        raise TrackingError("None of the images could be read.")

    result = TrackResult(mode=mode, frame_numbers=frames, times=frames * seconds,
                         image_paths=list(paths), angle=angle)
    if isinstance(tracker, FullFieldTracker):
        result.grid_ref, result.grid_pos = tracker.grid_ref, tracker.grid_pos
        if tracker.dot_checker is not None:
            result.dots = tracker.dot_checker.dots
    else:
        result.dots = tracker.dots
        result.lateral_profile = getattr(tracker, "lateral_profile", None)
        if result.lateral_profile is not None:
            result.edge_rows0 = tracker.edges.rows0
            result.gauge_rows = tracker.edges.gauge_rows
            result.edge_snapshots = tracker.snapshots
            result.anchors = tracker.anchors
    result.notes.extend(tracker.notes)
    updates = getattr(tracker, "reference_updates", 0)
    if updates:
        result.notes.append(f"Reference image was moved forward {updates} time(s) to keep matching as the specimen deformed.")

    if break_index is not None:
        result.break_index = break_index
        result.notes.append(f"Specimen break detected at frame {frames[break_index]}; "
                            "data after it was not used.")
        result.truncate(break_index)

    if settings["hold_lost_frames"]:
        if result.dots is not None:
            result.dots = hold_last(result.dots)
        if result.lateral_profile is not None:
            result.lateral_profile = hold_last(result.lateral_profile)

    log.info("Tracking done: %d of %d frames tracked.", detections, n)
    return result
