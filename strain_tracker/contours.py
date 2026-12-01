"""Strain contour maps drawn on top of the specimen image every N frames."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from .imaging import read_gray
from .plots import INK, apply_style
from .settings import CONTOUR_COMPONENTS
from .strain import StrainField, field_for_frame
from .trackers import TrackResult

log = logging.getLogger(__name__)

COMPONENT_LABELS = dict(CONTOUR_COMPONENTS)
CROP_PADDING = 30
NO_DATA_COLOUR = "#8a8a8a"


def pick_frames(frame_numbers: np.ndarray, interval: int) -> tuple[list[int], bool]:
    """Indices of the processed frames nearest to every multiple of `interval`.

    Returns (indices, fell_back) - fell_back is True when the run was shorter than
    one interval and only the last frame is used.
    """
    first, last = int(frame_numbers[0]), int(frame_numbers[-1])
    targets = range(((first // interval) + 1) * interval, last + 1, interval)
    picked: list[int] = []
    for target in targets:
        idx = int(np.argmin(np.abs(frame_numbers - target)))
        close_enough = abs(int(frame_numbers[idx]) - target) <= interval / 2
        if idx > 0 and close_enough and idx not in picked:
            picked.append(idx)
    if not picked:
        return [len(frame_numbers) - 1], True
    return picked, False


def _fill_positions(f: StrainField, track: TrackResult) -> StrainField:
    """Contour drawing needs a position for every point, even untracked ones."""
    if np.isfinite(f.x).all() and np.isfinite(f.y).all():
        return f
    ref = track.grid_ref
    shift = np.nanmedian(np.stack([f.x - ref[..., 0], f.y - ref[..., 1]]), axis=(1, 2))
    x = np.where(np.isfinite(f.x), f.x, ref[..., 0] + shift[0])
    y = np.where(np.isfinite(f.y), f.y, ref[..., 1] + shift[1])
    return StrainField(x, y, f.exx, f.eyy, f.exy)


def _limits(values: list[np.ndarray]) -> tuple[float, float]:
    """Colour range from the 1st to 99th percentile, so a few odd points don't wash it out."""
    finite = [v[np.isfinite(v)].ravel() for v in values]
    stacked = np.concatenate(finite) if finite else np.array([])
    if stacked.size == 0:
        return -1e-3, 1e-3
    lo, hi = np.percentile(stacked, [1, 99])
    if hi - lo < 1e-6:
        lo, hi = lo - 1e-4, hi + 1e-4
    return float(lo), float(hi)


def render_contours(track: TrackResult, settings: dict, out_dir: Path, title: str,
                    should_stop=None) -> tuple[list[Path], list[str]]:
    """Save one PNG per chosen frame. Returns (paths, notes)."""
    components = settings["contour_components"] or ["eyy"]
    interval = int(settings["contour_interval"])
    window = int(settings["strain_window"])
    notes: list[str] = []

    indices, fell_back = pick_frames(track.frame_numbers, interval)
    if fell_back:
        notes.append(f"The run is shorter than {interval} frames, so only the last frame was mapped.")

    fields: dict[int, StrainField] = {}
    for idx in indices:
        f = field_for_frame(track, idx, window)
        if f is not None:
            fields[idx] = _fill_positions(f, track) if track.grid_pos is not None else f
    if not fields:
        notes.append("No frame had enough tracked points to draw a contour map.")
        return [], notes

    per_frame = settings["contour_scale"] == "per_frame"
    shared = {c: _limits([f.component(c) for f in fields.values()]) for c in components}
    cmap = matplotlib.colormaps[settings["contour_colormap"]]
    xs = np.concatenate([f.x.ravel() for f in fields.values()])
    ys = np.concatenate([f.y.ravel() for f in fields.values()])

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("contour_frame_*.png"):
        old.unlink()

    apply_style()
    saved = []
    for idx, f in fields.items():
        if should_stop and should_stop():
            break
        gray = read_gray(track.image_paths[idx], track.angle)
        if gray is None:
            continue
        h, w = gray.shape
        x0 = int(max(0, np.nanmin(xs) - CROP_PADDING)); x1 = int(min(w, np.nanmax(xs) + CROP_PADDING))
        y0 = int(max(0, np.nanmin(ys) - CROP_PADDING)); y1 = int(min(h, np.nanmax(ys) + CROP_PADDING))
        aspect = (y1 - y0) / max(1, x1 - x0)
        panel_w = 2.6
        fig, axes = plt.subplots(1, len(components), squeeze=False, layout="constrained",
                                 figsize=(panel_w * len(components) + 0.8, min(9, panel_w * aspect * 0.75 + 1.2)))
        for ax, comp in zip(axes[0], components):
            values = f.component(comp)
            lo, hi = _limits([values]) if per_frame else shared[comp]
            ax.imshow(gray[y0:y1, x0:x1], cmap="gray", extent=(x0, x1, y1, y0), interpolation="bilinear")
            missing = ~np.isfinite(values)
            if missing.any():
                plt.rcParams["hatch.color"] = NO_DATA_COLOUR
                ax.contourf(f.x, f.y, missing.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
            z = np.ma.masked_invalid(values)
            levels = np.linspace(lo, hi, int(settings["contour_levels"]) + 1)
            filled = ax.contourf(f.x, f.y, z, levels=levels, cmap=cmap, alpha=0.85,
                                 extend="both", antialiased=True)
            if missing.any():
                ax.legend(handles=[Patch(facecolor="none", edgecolor=NO_DATA_COLOUR, hatch="////",
                                         label="no data")], loc="lower center", fontsize=7,
                          bbox_to_anchor=(0.5, -0.06), frameon=False)
            bar = fig.colorbar(filled, ax=ax, fraction=0.08, pad=0.03, format="%.4g")
            bar.ax.tick_params(labelsize=8)
            ax.set_title(COMPONENT_LABELS.get(comp, comp), fontsize=10)
            ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        frame = int(track.frame_numbers[idx])
        scale_note = "colour range per frame" if per_frame else "same colour range in every frame"
        fig.suptitle(f"{title}\nFrame {frame} (t = {track.times[idx]:.1f} s) · contours every {interval} frames"
                     f"\n{scale_note}",
                     x=0.02, ha="left", fontsize=10, color=INK)
        path = out_dir / f"contour_frame_{frame:05d}.png"
        fig.savefig(path, dpi=int(settings["plot_dpi"]))
        plt.close(fig)
        saved.append(path)
    log.info("Saved %d contour map(s) to %s", len(saved), out_dir)
    return saved, notes
