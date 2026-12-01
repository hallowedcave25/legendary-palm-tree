"""Every user-adjustable value, with its default and a one-line explanation.

The UI, the command line and the analysis code all read from this one list,
so a value only ever has to be added or changed here.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SETTINGS_FILE = Path.home() / ".optical_strain_tracker" / "settings.json"

# Tracking methods offered to the user: (key, label shown in the UI).
TRACKER_MODES = (
    ("dot_patch_edges", "Dot patches + edges"),
    ("dot_patch", "Dot patches"),
    ("full_field", "Full-field DIC"),
    ("classic", "Classic blobs"),
)

# Strain components that can be drawn as contour maps.
CONTOUR_COMPONENTS = (
    ("eyy", "Longitudinal εyy"),
    ("exx", "Lateral εxx"),
    ("exy", "Shear εxy"),
    ("evm", "Equivalent (von Mises)"),
)

COLORMAPS = (
    ("jet", "Jet"),
    ("turbo", "Turbo"),
    ("viridis", "Viridis"),
    ("gray", "Grey"),
)

COLOR_SCALES = (
    ("shared", "Same for all frames"),
    ("per_frame", "Per frame"),
)

ROI_MODES = (
    ("manual", "Manual"),
    ("auto", "Automatic"),
)

# Group key -> heading shown in the UI.
GROUPS = {
    "basic": "Basic",
    "tracking": "Tracking",
    "full_field": "Full-field DIC",
    "edges": "Edge measurement",
    "analysis": "Analysis",
    "calibration": "Calibration fallbacks",
    "output": "Output",
}


@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    default: Any
    help: str
    group: str
    kind: str = "int"  # int | float | bool | choice | multichoice | path
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[tuple[str, str], ...] = ()
    odd: bool = False
    unit: str = ""


SETTINGS: tuple[Setting, ...] = (
    # ---- basic -------------------------------------------------------------
    Setting("dataset_dir", "Dataset folder", "",
            "Folder that holds the specimen images and its config files.",
            "basic", kind="path"),
    Setting("roi_mode", "Region", "auto",
            "Manual: draw a box in the tuner. Automatic: the app finds the strip, rotation and dots itself.",
            "basic", kind="choice", choices=ROI_MODES),
    Setting("tracker_mode", "Tracking method", "dot_patch_edges",
            "How movement is measured. Dot patches + edges suits marked specimens; "
            "full-field DIC needs a speckle pattern.",
            "basic", kind="choice", choices=TRACKER_MODES),
    Setting("plot_longitudinal", "Longitudinal strain", True,
            "Strain along the pulling direction over time.", "basic", kind="bool"),
    Setting("plot_lateral", "Lateral strain", True,
            "Sideways strain over time.", "basic", kind="bool"),
    Setting("plot_poisson", "Poisson's ratio", True,
            "Lateral vs longitudinal strain with a straight-line fit.", "basic", kind="bool"),
    Setting("plot_contours", "Strain contours", True,
            "Colour maps of strain across the specimen.", "basic", kind="bool"),
    Setting("contour_components", "Contour maps", ["eyy"],
            "Which strain to map. Longitudinal is the usual choice.",
            "basic", kind="multichoice", choices=CONTOUR_COMPONENTS),
    Setting("contour_interval", "Contour every", 1000,
            "Draw a contour map every N frames. Smaller gives more maps but takes longer.",
            "basic", minimum=1, unit="frames"),
    Setting("frame_step", "Frame step", 1,
            "Use every Nth image. Higher is faster but gives fewer points.",
            "basic", minimum=1),
    Setting("max_frames", "Max frames", 0,
            "Stop after this many images (0 = all). Handy for a quick test run.",
            "basic", minimum=0),
    Setting("smoothing_window", "Smoothing window", 51,
            "Frames used for the smoothed line (0 = off). Bigger is smoother but can blur sharp changes.",
            "basic", minimum=0, unit="frames"),

    # ---- tracking ----------------------------------------------------------
    Setting("patch_size", "Patch size", 31,
            "Width of the square pixel patch matched each frame. Bigger is steadier; smaller follows finer detail.",
            "tracking", minimum=7, maximum=151, odd=True, unit="px"),
    Setting("pyramid_levels", "Pyramid levels", 2,
            "Coarse-to-fine image levels. More levels catch faster movement.",
            "tracking", minimum=0, maximum=5),
    Setting("match_tolerance", "Match tolerance", 0.5,
            "Largest forward/backward mismatch before a point is rejected. Lower is stricter.",
            "tracking", kind="float", minimum=0.05, maximum=5.0, unit="px"),
    Setting("max_jump", "Max jump", 30.0,
            "Biggest movement allowed between frames before it is treated as an error.",
            "tracking", kind="float", minimum=1.0, unit="px"),
    Setting("lost_frames_for_break", "Break after", 25,
            "Dots lost this many frames in a row means the specimen broke; tracking stops (0 = never).",
            "tracking", minimum=0, unit="frames"),
    Setting("hold_lost_frames", "Hold last position", False,
            "On: reuse the last position when a frame fails. Off: leave a gap in the data.",
            "tracking", kind="bool"),
    Setting("min_roundness", "Min roundness", 0.3,
            "Classic mode: blobs flatter than this width/height ratio are ignored.",
            "tracking", kind="float", minimum=0.0, maximum=1.0),
    Setting("cleanup_kernel", "Cleanup kernel", 3,
            "Classic mode: size of the filter that removes specks and fills holes.",
            "tracking", minimum=1, maximum=15, odd=True, unit="px"),

    # ---- full field ----------------------------------------------------------
    Setting("grid_spacing", "Grid spacing", 10,
            "Distance between tracked points. Smaller gives a finer map but runs slower.",
            "full_field", minimum=2, maximum=100, unit="px"),
    Setting("strain_window", "Strain window", 5,
            "Neighbouring points used to work out strain. Bigger gives a smoother map.",
            "full_field", minimum=3, maximum=21, odd=True, unit="points"),
    Setting("min_texture", "Min texture", 4.0,
            "Points whose surface pattern is fainter than this are skipped (grey levels).",
            "full_field", kind="float", minimum=0.0),

    # ---- edges ---------------------------------------------------------------
    Setting("edge_search", "Edge search distance", 60,
            "How far outside the dots to look for the specimen's edges.",
            "edges", minimum=10, unit="px"),
    Setting("edge_margin", "Edge row margin", 10,
            "Rows skipped next to the grips (or the dots, if the strip can't be traced) when measuring width.",
            "edges", minimum=0, unit="px"),
    Setting("edge_min_contrast", "Edge contrast", 15.0,
            "How much darker than the surroundings an edge must be to count.",
            "edges", kind="float", minimum=1.0, unit="grey levels"),

    # ---- analysis ------------------------------------------------------------
    Setting("spike_filter", "Spike filter", True,
            "Drops single frames where strain jumps far from its neighbours (e.g. the frame before a break).",
            "analysis", kind="bool"),
    Setting("poisson_max_strain", "Poisson fit limit", 0.0,
            "Fit Poisson's ratio only up to this longitudinal strain (0 = all data). Around 0.01 keeps the elastic part.",
            "analysis", kind="float", minimum=0.0),

    # ---- calibration ---------------------------------------------------------
    Setting("fallback_mm_per_px_x", "mm per px (x)", 1.0,
            "Used only when config1.dat is missing. Affects lengths in mm, not strain.",
            "calibration", kind="float", minimum=1e-9),
    Setting("fallback_mm_per_px_y", "mm per px (y)", 1.0,
            "Used only when config1.dat is missing. Affects lengths in mm, not strain.",
            "calibration", kind="float", minimum=1e-9),
    Setting("fallback_seconds_per_frame", "Seconds per frame", 1.0,
            "Used only when config1.dat is missing. Sets the time axis.",
            "calibration", kind="float", minimum=1e-9, unit="s"),

    # ---- output --------------------------------------------------------------
    Setting("plot_dpi", "Image resolution", 150,
            "Dots per inch of the saved images. Higher is sharper but bigger files.",
            "output", minimum=50, maximum=600, unit="dpi"),
    Setting("contour_levels", "Contour levels", 20,
            "Number of colour bands in each contour map.",
            "output", minimum=3, maximum=100),
    Setting("contour_colormap", "Contour colours", "jet",
            "Colour scale for the maps. Jet is the usual blue-to-red engineering scale.",
            "output", kind="choice", choices=COLORMAPS),
    Setting("contour_scale", "Colour range", "shared",
            "Same for all frames: colours comparable between maps. Per frame: each map uses the full range.",
            "output", kind="choice", choices=COLOR_SCALES),
    Setting("log_every", "Log every", 500,
            "How often progress is written to the log.",
            "output", minimum=1, unit="frames"),
)

BY_KEY = {s.key: s for s in SETTINGS}


def defaults() -> dict[str, Any]:
    """Return a fresh copy of every default value."""
    return {s.key: (list(s.default) if isinstance(s.default, list) else s.default) for s in SETTINGS}


def coerce(setting: Setting, raw: Any) -> Any:
    """Turn a raw value (often text from a field) into the right type, or raise ValueError."""
    if setting.kind == "bool":
        if isinstance(raw, str):
            return raw.strip().lower() in ("1", "true", "yes", "on")
        return bool(raw)
    if setting.kind == "path":
        return str(raw or "").strip().strip('"').strip("'")
    if setting.kind == "choice":
        valid = [c[0] for c in setting.choices]
        if raw not in valid:
            raise ValueError(f"{setting.label}: choose one of {', '.join(valid)}")
        return raw
    if setting.kind == "multichoice":
        valid = [c[0] for c in setting.choices]
        values = [v for v in (raw or []) if v in valid]
        return values
    text = str(raw).strip() if raw is not None else ""
    if text == "":
        return setting.default
    try:
        value = float(text) if setting.kind == "float" else int(float(text))
    except ValueError:
        raise ValueError(f"{setting.label}: '{text}' is not a number") from None
    if setting.minimum is not None and value < setting.minimum:
        raise ValueError(f"{setting.label}: must be at least {setting.minimum:g}")
    if setting.maximum is not None and value > setting.maximum:
        raise ValueError(f"{setting.label}: must be at most {setting.maximum:g}")
    if setting.odd and int(value) % 2 == 0:
        value = int(value) + 1
    return value


def validate(values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Check every value. Returns (clean values, list of error messages)."""
    clean, errors = defaults(), []
    for setting in SETTINGS:
        if setting.key not in values:
            continue
        try:
            clean[setting.key] = coerce(setting, values[setting.key])
        except ValueError as exc:
            errors.append(str(exc))
    return clean, errors


def load_saved() -> dict[str, Any]:
    """Defaults overlaid with whatever the user saved last time."""
    values = defaults()
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return values
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("Could not read saved settings (%s); using defaults.", exc)
        return values
    clean, _ = validate({k: v for k, v in saved.items() if k in BY_KEY})
    values.update(clean)
    return values


def save(values: dict[str, Any]) -> None:
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(values, indent=2), encoding="utf-8")
    except OSError as exc:
        log.warning("Could not save settings: %s", exc)
