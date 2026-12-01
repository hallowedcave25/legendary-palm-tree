"""One full analysis run: track -> strain -> plots -> files.

Results go to  <dataset>/results/<tracking method>/ :
  strain_summary.png                       chosen strain / Poisson plots
  strain_data.csv                          the numbers behind the plots
  run_settings.json                        every setting used, for repeatability
  contours_every_<N>_frames/contour_frame_<frame>.png
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .contours import render_contours
from .dataset import Dataset, load_dataset, save_tuning
from .plots import save_summary
from .settings import TRACKER_MODES
from .specimen import AutoResult, auto_detect
from .strain import PoissonFit, compute_curves, fit_poisson, smooth
from .trackers import TrackingError
from .tracking import run_tracking

log = logging.getLogger(__name__)
MODE_LABELS = dict(TRACKER_MODES)


@dataclass
class RunOutput:
    output_dir: Path
    summary_plot: Path | None = None
    data_file: Path | None = None
    contour_plots: list[Path] = field(default_factory=list)
    poisson: PoissonFit | None = None
    notes: list[str] = field(default_factory=list)


def _write_csv(path: Path, curves, window: int) -> None:
    long_s = smooth(curves.longitudinal, window)
    lat_s = smooth(curves.lateral, window)
    header = ["frame", "time_s", "longitudinal_strain", "lateral_strain"]
    columns = [curves.frames, curves.times, curves.longitudinal, curves.lateral]
    if long_s is not None and lat_s is not None:
        header += ["longitudinal_strain_smoothed", "lateral_strain_smoothed"]
        columns += [long_s, lat_s]
    if curves.longitudinal_gauge_mm is not None:
        header += ["longitudinal_gauge_mm", "lateral_gauge_mm"]
        columns += [curves.longitudinal_gauge_mm, curves.lateral_gauge_mm]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in zip(*columns):
            writer.writerow([int(v) if i == 0 else ("" if not np.isfinite(v) else f"{float(v):.6g}")
                             for i, v in enumerate(row)])


def detect_automatically(dataset: Dataset, settings: dict) -> AutoResult:
    """Run automatic specimen detection on the first image and save it to config.json."""
    gray = cv2.imread(str(dataset.images[0]), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise TrackingError(f"Could not open {dataset.images[0].name}")
    try:
        result = auto_detect(gray, float(settings["edge_min_contrast"]))
    except ValueError as exc:
        raise TrackingError(str(exc)) from None
    save_tuning(dataset.folder, result.tuning)
    return result


def needs_detection(dataset: Dataset, settings: dict) -> bool:
    return settings["roi_mode"] == "auto" and dataset.tuning.get("roi_mode") != "auto"


def run_analysis(settings: dict, progress=None, should_stop=None) -> RunOutput:
    dataset = load_dataset(settings["dataset_dir"], settings)
    if needs_detection(dataset, settings):
        result = detect_automatically(dataset, settings)
        log.info("Automatic detection: rotation %.2f deg, ROI %s", result.tuning["rotation"], result.tuning["roi"])
        dataset = load_dataset(settings["dataset_dir"], settings)
    mode = settings["tracker_mode"]
    out_dir = dataset.results_dir / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    output = RunOutput(output_dir=out_dir)
    log.info("Dataset '%s': %d images. Results -> %s", dataset.name, len(dataset.images), out_dir)
    if not dataset.calibration.from_file:
        output.notes.append("config1.dat not found: fallback calibration values were used.")

    track = run_tracking(dataset, settings, progress=progress, should_stop=should_stop)
    output.notes.extend(track.notes)

    cal = dataset.calibration
    window = int(settings["smoothing_window"])
    curves = compute_curves(track, cal.mm_per_px_x, cal.mm_per_px_y, int(settings["strain_window"]),
                            drop_spikes=bool(settings["spike_filter"]))
    output.notes.extend(curves.notes)
    output.poisson = fit_poisson(curves, float(settings["poisson_max_strain"]))
    if output.poisson is not None:
        log.info("Poisson's ratio: %.4f (R² %.3f, %d points)", output.poisson.ratio,
                 output.poisson.r_squared, output.poisson.points)

    output.data_file = out_dir / "strain_data.csv"
    _write_csv(output.data_file, curves, window)

    title = f"{dataset.name} · {MODE_LABELS.get(mode, mode)}"
    output.summary_plot = save_summary(curves, output.poisson, settings, out_dir / "strain_summary.png",
                                       title, int(settings["plot_dpi"]), window)

    if settings["plot_contours"]:
        contour_dir = out_dir / f"contours_every_{int(settings['contour_interval'])}_frames"
        output.contour_plots, notes = render_contours(track, settings, contour_dir, title, should_stop)
        output.notes.extend(notes)

    record = {
        "finished": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset.folder),
        "frames_used": int(track.n_frames),
        "poisson_ratio": None if output.poisson is None else round(output.poisson.ratio, 6),
        "notes": output.notes,
        "settings": settings,
        "tuning": dataset.tuning,
    }
    (out_dir / "run_settings.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    for note in output.notes:
        log.info("Note: %s", note)
    log.info("Done. Files saved in %s", out_dir)
    return output
