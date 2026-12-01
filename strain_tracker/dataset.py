"""Finding images and reading the config files that sit next to them.

A dataset folder may contain:
  config1.dat  - calibration written by the test rig (comma separated numbers)
  config.dat   - the image file-name prefix
  config.json  - ROI, rotation and dot-detection values saved by the tuner
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
CALIBRATION_FILE = "config1.dat"
PREFIX_FILE = "config.dat"
TUNING_FILE = "config.json"

# Positions of the values we use inside config1.dat (0-based).
# The meaning of the other columns is not known, so they are ignored.
CAL_FRAME_COUNT = 0
CAL_MM_PER_PX_X = 6
CAL_MM_PER_PX_Y = 7
CAL_SECONDS_PER_FRAME = 8


@dataclass
class Calibration:
    mm_per_px_x: float
    mm_per_px_y: float
    seconds_per_frame: float
    frame_count: int | None = None
    from_file: bool = False


@dataclass
class Dataset:
    folder: Path
    images: list[Path]
    calibration: Calibration
    tuning: dict[str, Any] = field(default_factory=dict)
    prefix: str | None = None

    @property
    def name(self) -> str:
        return self.folder.name

    @property
    def is_tuned(self) -> bool:
        roi = self.tuning.get("roi")
        return bool(roi) and len(roi) == 4 and roi[2] > 0 and roi[3] > 0

    @property
    def results_dir(self) -> Path:
        return self.folder / "results"


def frame_number(path: Path) -> int:
    """Frame index from names like 'prefix-0123.jpg' or 'prefix-0123(1).jpg'."""
    match = re.search(r"(\d+)(?:\s*\(\d+\))?$", path.stem)
    return int(match.group(1)) if match else -1


def read_prefix(folder: Path) -> str | None:
    path = folder / PREFIX_FILE
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return text.splitlines()[0].strip() if text else None


def list_images(folder: Path, prefix: str | None = None) -> list[Path]:
    """Image files in the folder, sorted by frame number."""
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if prefix:
        matching = [p for p in files if p.name.startswith(prefix)]
        if matching:
            files = matching
        else:
            log.warning("No images start with the prefix '%s' from %s; using all images.",
                        prefix, PREFIX_FILE)
    files.sort(key=lambda p: (frame_number(p), p.name))
    return files


def read_calibration(folder: Path, fallback: dict[str, Any]) -> Calibration:
    calibration = Calibration(
        mm_per_px_x=fallback["fallback_mm_per_px_x"],
        mm_per_px_y=fallback["fallback_mm_per_px_y"],
        seconds_per_frame=fallback["fallback_seconds_per_frame"],
    )
    path = folder / CALIBRATION_FILE
    if not path.is_file():
        return calibration
    try:
        values = [float(v) for v in path.read_text(encoding="utf-8").strip().split(",") if v.strip()]
        calibration.frame_count = int(values[CAL_FRAME_COUNT])
        calibration.mm_per_px_x = values[CAL_MM_PER_PX_X]
        calibration.mm_per_px_y = values[CAL_MM_PER_PX_Y]
        if len(values) > CAL_SECONDS_PER_FRAME:
            calibration.seconds_per_frame = values[CAL_SECONDS_PER_FRAME]
        calibration.from_file = True
    except (ValueError, IndexError, OSError) as exc:
        log.warning("Could not read %s (%s); using fallback calibration.", CALIBRATION_FILE, exc)
    return calibration


def read_tuning(folder: Path) -> dict[str, Any]:
    path = folder / TUNING_FILE
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("Could not read %s: %s", TUNING_FILE, exc)
        return {}


def save_tuning(folder: Path, values: dict[str, Any]) -> Path:
    """Merge values into config.json, keeping keys we don't know about."""
    merged = read_tuning(folder)
    merged.update(values)
    path = folder / TUNING_FILE
    path.write_text(json.dumps(merged, indent=4), encoding="utf-8")
    return path


def load_dataset(folder: str | Path, settings: dict[str, Any]) -> Dataset:
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    prefix = read_prefix(folder)
    images = list_images(folder, prefix)
    if not images:
        raise FileNotFoundError(f"No images ({', '.join(IMAGE_EXTENSIONS)}) found in {folder}")
    return Dataset(
        folder=folder,
        images=images,
        calibration=read_calibration(folder, settings),
        tuning=read_tuning(folder),
        prefix=prefix,
    )


def describe(dataset: Dataset) -> str:
    """One-line summary for the UI."""
    cal = dataset.calibration
    parts = [f"{len(dataset.images):,} images"]
    parts.append(f"{cal.seconds_per_frame:g} s/frame" + ("" if cal.from_file else " (fallback)"))
    parts.append("tuned" if dataset.is_tuned else "not tuned yet")
    return " · ".join(parts)
