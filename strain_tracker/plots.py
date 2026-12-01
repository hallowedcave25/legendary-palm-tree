"""Strain-vs-time and Poisson plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only; safe from a background thread
import matplotlib.pyplot as plt
import numpy as np

from .strain import PoissonFit, StrainCurves, smooth

# Colours (validated categorical palette, slots 1 and 2) and neutral inks.
LONGITUDINAL_COLOR = "#2a78d6"
LATERAL_COLOR = "#eb6834"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "legend.frameon": False,
        "font.size": 10,
    })


def _series(ax, x, y, color, label, window):
    ax.scatter(x, y, s=4, color=color, alpha=0.25, linewidths=0, label=f"{label} (raw)")
    smoothed = smooth(y, window)
    if smoothed is not None:
        ax.plot(x, smoothed, color=color, lw=2, label=f"{label} (smoothed)")


def save_summary(curves: StrainCurves, poisson: PoissonFit | None, selection: dict,
                 path: Path, title: str, dpi: int, window: int) -> Path | None:
    """One figure with only the panels the user picked. Returns None if nothing to draw."""
    want_long, want_lat = selection["plot_longitudinal"], selection["plot_lateral"]
    panels = []
    if want_long:
        panels.append("long")
    if want_lat:
        panels.append("lat")
    if want_long and want_lat:
        panels.append("both")
    if selection["plot_poisson"]:
        panels.append("poisson")
    if not panels:
        return None

    apply_style()
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 3.4 * len(panels) + 0.6), squeeze=False)
    t = curves.times
    for ax, panel in zip(axes[:, 0], panels):
        if panel == "long":
            _series(ax, t, curves.longitudinal, LONGITUDINAL_COLOR, "Longitudinal", window)
            ax.set_title("Longitudinal strain vs time")
            ax.set_ylabel("Strain")
        elif panel == "lat":
            _series(ax, t, curves.lateral, LATERAL_COLOR, "Lateral", window)
            ax.set_title("Lateral strain vs time")
            ax.set_ylabel("Strain")
        elif panel == "both":
            for y, color, label in ((curves.longitudinal, LONGITUDINAL_COLOR, "Longitudinal"),
                                    (curves.lateral, LATERAL_COLOR, "Lateral")):
                line = smooth(y, window)
                ax.plot(t, line if line is not None else y, color=color, lw=2, label=label)
            ax.set_title("Longitudinal and lateral strain")
            ax.set_ylabel("Strain")
            ax.legend(loc="best")
        else:
            _draw_poisson(ax, curves, poisson)
        if panel != "poisson":
            ax.set_xlabel("Time (s)")
            if panel != "both":
                ax.legend(loc="best", markerscale=3)

    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _draw_poisson(ax, curves: StrainCurves, fit: PoissonFit | None) -> None:
    x, y = curves.longitudinal, curves.lateral
    ax.scatter(x, y, s=4, color=LONGITUDINAL_COLOR, alpha=0.3, linewidths=0, label="Measured")
    if fit is not None:
        mask = np.isfinite(x) & np.isfinite(y)
        if fit.max_strain > 0:
            mask &= np.abs(x) <= fit.max_strain
        xs = np.linspace(np.nanmin(x[mask]), np.nanmax(x[mask]), 50)
        ax.plot(xs, fit.slope * xs + fit.intercept, "--", color=INK, lw=1.5,
                label=f"Fit: ν = {fit.ratio:.3f}  (R² = {fit.r_squared:.3f})")
        ax.set_title(f"Poisson's ratio ν = {fit.ratio:.3f}")
    else:
        ax.set_title("Poisson's ratio: not enough data to fit")
    ax.set_xlabel("Longitudinal strain")
    ax.set_ylabel("Lateral strain")
    ax.legend(loc="best", markerscale=3)
