"""Turning tracked positions into strain.

Strain here is engineering strain: change in length divided by the
original length (0.01 = 1 %). For maps, the stretch of each small region is
worked out and any rigid rotation is removed first (Biot strain), so a
specimen that tilts slightly does not show fake strain.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .trackers import TrackResult

# Dot pairs. Dots: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right.
LONGITUDINAL_PAIRS = ((0, 2), (1, 3))
LATERAL_PAIRS = ((0, 1), (2, 3))
MIN_VALID_SHARE = 0.2   # full-field: a frame needs this share of points to give an average


@dataclass
class StrainCurves:
    frames: np.ndarray
    times: np.ndarray
    longitudinal: np.ndarray
    lateral: np.ndarray
    longitudinal_gauge_mm: np.ndarray | None = None
    lateral_gauge_mm: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class PoissonFit:
    ratio: float
    slope: float
    intercept: float
    r_squared: float
    points: int
    max_strain: float


def _nanmean(stack, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(stack, axis=axis)


def _nanmedian(stack, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(stack, axis=axis)


def pair_strain(dots: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """(length in px, strain) between two dots for every frame."""
    length = np.linalg.norm(dots[:, b] - dots[:, a], axis=1).astype(float)
    valid = np.flatnonzero(np.isfinite(length))
    if len(valid) == 0:
        return length, np.full_like(length, np.nan)
    first = length[valid[0]]
    return length, (length - first) / first


# --------------------------------------------------------------------------
# Strain fields
# --------------------------------------------------------------------------

def biot_strain(F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation-free strain from deformation gradients F (..., 2, 2)."""
    C = np.einsum("...ki,...kj->...ij", F, F)            # F^T F
    det = np.sqrt(np.clip(C[..., 0, 0] * C[..., 1, 1] - C[..., 0, 1] ** 2, 0, None))
    scale = np.sqrt(C[..., 0, 0] + C[..., 1, 1] + 2 * det)
    with np.errstate(invalid="ignore", divide="ignore"):
        U00 = (C[..., 0, 0] + det) / scale
        U11 = (C[..., 1, 1] + det) / scale
        U01 = C[..., 0, 1] / scale
    return U00 - 1.0, U11 - 1.0, U01


def equivalent_strain(exx, eyy, exy):
    """Von Mises equivalent strain, assuming the material keeps its volume."""
    return (2.0 / np.sqrt(3.0)) * np.sqrt(exx ** 2 + eyy ** 2 + exx * eyy + exy ** 2)


@dataclass
class StrainField:
    x: np.ndarray       # (rows, cols) where each value sits in the current image
    y: np.ndarray
    exx: np.ndarray
    eyy: np.ndarray
    exy: np.ndarray

    @property
    def evm(self) -> np.ndarray:
        return equivalent_strain(self.exx, self.eyy, self.exy)

    def component(self, key: str) -> np.ndarray:
        return getattr(self, key)


def quad_strain(ref: np.ndarray, cur: np.ndarray, xi: np.ndarray, eta: np.ndarray):
    """Strain at (xi, eta) inside the 4-dot box: xi 0->1 left to right, eta 0->1 top to bottom.

    With only 4 points this can show a smooth gradient, not a local hotspot.
    """
    def jacobian(p):
        d_xi = (1 - eta)[..., None] * (p[1] - p[0]) + eta[..., None] * (p[3] - p[2])
        d_eta = (1 - xi)[..., None] * (p[2] - p[0]) + xi[..., None] * (p[3] - p[1])
        return np.stack([d_xi, d_eta], axis=-1)        # (..., 2 [x,y], 2 [xi,eta])

    F = jacobian(cur.astype(float)) @ np.linalg.inv(jacobian(ref.astype(float)))
    return biot_strain(F)


def quad_field(ref: np.ndarray, cur: np.ndarray, samples: int = 41) -> StrainField:
    """Strain map over the box formed by the 4 dots."""
    s = np.linspace(0, 1, samples)
    xi, eta = np.meshgrid(s, s)
    exx, eyy, exy = quad_strain(ref, cur, xi, eta)
    weights = np.stack([(1 - xi) * (1 - eta), xi * (1 - eta), (1 - xi) * eta, xi * eta], axis=-1)
    pos = weights @ cur.astype(float)
    return StrainField(pos[..., 0], pos[..., 1], exx, eyy, exy)


def grid_field(ref: np.ndarray, cur: np.ndarray, window: int) -> StrainField:
    """Strain at every grid point from a flat-surface fit over its neighbours."""
    rows, cols, _ = ref.shape
    half = window // 2
    disp = cur.astype(float) - ref.astype(float)
    valid = np.isfinite(disp).all(axis=-1)
    du = np.where(valid, disp[..., 0], 0.0)
    dv = np.where(valid, disp[..., 1], 0.0)
    X, Y = ref[..., 0].astype(float), ref[..., 1].astype(float)

    pad = lambda a: np.pad(a, half, mode="constant")
    win = lambda a: sliding_window_view(pad(a), (window, window))
    w = win(valid.astype(float))
    dx = win(X) - X[..., None, None]
    dy = win(Y) - Y[..., None, None]
    dx, dy = dx * w, dy * w
    U, V = win(du), win(dv)

    n = w.sum((-1, -2))
    sx, sy = dx.sum((-1, -2)), dy.sum((-1, -2))
    sxx, syy, sxy = (dx * dx).sum((-1, -2)), (dy * dy).sum((-1, -2)), (dx * dy).sum((-1, -2))
    A = np.stack([np.stack([n, sx, sy], -1), np.stack([sx, sxx, sxy], -1),
                  np.stack([sy, sxy, syy], -1)], -2)

    def solve(Z):
        Zw = Z * w
        b = np.stack([Zw.sum((-1, -2)), (Zw * dx).sum((-1, -2)), (Zw * dy).sum((-1, -2))], -1)
        out = np.full(b.shape, np.nan)
        ok = (n >= max(4, window * window * 0.4)) & valid
        ok &= np.abs(np.linalg.det(np.where(ok[..., None, None], A, np.eye(3)))) > 1e-9
        out[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
        return out

    gu, gv = solve(U), solve(V)
    F = np.empty((rows, cols, 2, 2))
    F[..., 0, 0] = 1 + gu[..., 1]
    F[..., 0, 1] = gu[..., 2]
    F[..., 1, 0] = gv[..., 1]
    F[..., 1, 1] = 1 + gv[..., 2]
    exx, eyy, exy = biot_strain(F)
    return StrainField(cur[..., 0].astype(float), cur[..., 1].astype(float), exx, eyy, exy)


STRIP_COLUMNS = 13      # points across the width in a whole-strip map
PROFILE_SMOOTHING_ROWS = 9  # rows combined when drawing the lateral strain map


def zone_strain(anchors0: np.ndarray, anchors_now: np.ndarray) -> tuple[float, float]:
    """Longitudinal strain from top grip to top dots, and from bottom dots to bottom grip."""
    top = (anchors_now[1] - anchors_now[0]) / (anchors0[1] - anchors0[0]) - 1
    bottom = (anchors_now[3] - anchors_now[2]) / (anchors0[3] - anchors0[2]) - 1
    return float(top), float(bottom)


def strip_field(track: TrackResult, index: int, ref_index: int) -> StrainField:
    """Strain map over the whole measured strip (dot modes with edge measurement).

    Lateral strain: measured on every row from the edges.
    Longitudinal strain: from the dots between them; outside them, one value per
    zone from the grip lines (NaN when the grip isn't visible).
    Shear: only between the dots. Missing values show as "no data".
    """
    rows, left, right = track.edge_snapshots[index]
    rows, left, right = rows.astype(float), left.astype(float), right.astype(float)
    frac = np.linspace(0.04, 0.96, STRIP_COLUMNS)
    x = left[:, None] + (right - left)[:, None] * frac[None, :]
    y = np.repeat(rows[:, None], STRIP_COLUMNS, axis=1)

    ref, cur = track.dots[ref_index].astype(float), track.dots[index].astype(float)
    top_now, bottom_now = cur[:2, 1].mean(), cur[2:, 1].mean()
    eta = (y - top_now) / (bottom_now - top_now)
    left_dots = cur[0, 0] + (cur[2, 0] - cur[0, 0]) * np.clip(eta, 0, 1)
    right_dots = cur[1, 0] + (cur[3, 0] - cur[1, 0]) * np.clip(eta, 0, 1)
    xi = np.clip((x - left_dots) / (right_dots - left_dots), 0, 1)
    _, eyy, exy = quad_strain(ref, cur, xi, np.clip(eta, 0, 1))

    inside = (eta >= 0) & (eta <= 1)
    top_zone, bottom_zone = zone_strain(track.anchors[ref_index], track.anchors[index])
    eyy = np.where(inside, eyy, np.where(eta < 0, top_zone, bottom_zone))
    exy = np.where(inside, exy, np.nan)
    lateral = _running_median(track.lateral_profile[index].astype(float), PROFILE_SMOOTHING_ROWS)
    exx = np.repeat(lateral[:, None], STRIP_COLUMNS, axis=1)
    return StrainField(x, y, exx, eyy, exy)


def _running_median(values: np.ndarray, rows: int) -> np.ndarray:
    """Median over a few neighbouring rows, ignoring gaps (removes row-to-row noise in maps)."""
    half = rows // 2
    padded = np.pad(values, half, mode="edge")
    out = _nanmedian(sliding_window_view(padded, rows), axis=1)
    out[~np.isfinite(values)] = np.nan
    return out


def field_for_frame(track: TrackResult, index: int, window: int) -> StrainField | None:
    """The strain map for one frame, or None if that frame was not tracked."""
    if track.grid_pos is not None:
        tracked = np.isfinite(track.grid_pos[index]).all(axis=-1).sum()
        started = max(1, np.isfinite(track.grid_pos[0]).all(axis=-1).sum())
        if tracked / started < MIN_VALID_SHARE:
            return None
        return grid_field(track.grid_ref, track.grid_pos[index], window)
    if track.dots is None:
        return None
    ref_index = int(np.flatnonzero(np.isfinite(track.dots).all(axis=(1, 2)))[0])
    if not np.isfinite(track.dots[index]).all():
        return None
    if index in track.edge_snapshots and track.anchors is not None:
        return strip_field(track, index, ref_index)
    return quad_field(track.dots[ref_index], track.dots[index])


def remove_spikes(a: np.ndarray, b: np.ndarray, window: int = 31,
                  limit: float = 8.0) -> tuple[np.ndarray, np.ndarray, int]:
    """Blank frames where either curve jumps far away from its neighbours.

    A point is a spike when it is more than `limit` times the typical
    scatter away from a smooth line through its neighbours.
    Returns (a, b, how many removed).
    """
    bad = np.zeros(len(a), bool)
    for values in (a, b):
        finite = np.isfinite(values)
        if finite.sum() < window:
            continue
        trend = smooth(values, window)
        residual = values - trend
        scatter = max(1.4826 * float(np.nanmedian(np.abs(residual))), 1e-6)
        bad |= finite & (np.abs(residual) > limit * scatter)
    a, b = a.copy(), b.copy()
    a[bad] = np.nan
    b[bad] = np.nan
    return a, b, int(bad.sum())


# --------------------------------------------------------------------------
# Curves over time
# --------------------------------------------------------------------------

def compute_curves(track: TrackResult, mm_per_px_x: float, mm_per_px_y: float,
                   window: int, drop_spikes: bool = True) -> StrainCurves:
    curves = _raw_curves(track, mm_per_px_x, mm_per_px_y, window)
    if drop_spikes:
        curves.longitudinal, curves.lateral, removed = remove_spikes(curves.longitudinal, curves.lateral)
        if removed:
            curves.notes.append(f"Removed {removed} frame(s) where the strain jumped far away from "
                                "its neighbours (spike filter).")
    return curves


def _raw_curves(track: TrackResult, mm_per_px_x: float, mm_per_px_y: float, window: int) -> StrainCurves:
    notes: list[str] = []
    if track.grid_pos is not None:
        longitudinal = np.full(track.n_frames, np.nan)
        lateral = np.full(track.n_frames, np.nan)
        for i in range(track.n_frames):
            f = field_for_frame(track, i, window)
            if f is not None:
                longitudinal[i] = _nanmean(f.eyy.ravel())
                lateral[i] = _nanmean(f.exx.ravel())
        curves = StrainCurves(track.frame_numbers, track.times, longitudinal, lateral, notes=notes)
        if track.dots is not None:
            notes.extend(_cross_check(track, longitudinal))
        return curves

    long_px, long_strain = zip(*(pair_strain(track.dots, a, b) for a, b in LONGITUDINAL_PAIRS))
    lat_px, lat_strain = zip(*(pair_strain(track.dots, a, b) for a, b in LATERAL_PAIRS))
    longitudinal = _nanmean(np.array(long_strain))
    if track.lateral_profile is not None:
        lateral = _nanmedian(track.lateral_profile[:, track.gauge_rows], axis=1)
    else:
        lateral = _nanmean(np.array(lat_strain))
    return StrainCurves(
        track.frame_numbers, track.times, longitudinal, lateral,
        longitudinal_gauge_mm=_nanmean(np.array(long_px)) * mm_per_px_y,
        lateral_gauge_mm=_nanmean(np.array(lat_px)) * mm_per_px_x,
        notes=notes,
    )


def _cross_check(track: TrackResult, field_longitudinal: np.ndarray) -> list[str]:
    """Compare full-field strain with the strain between the dots."""
    _, a = pair_strain(track.dots, 0, 2)
    _, b = pair_strain(track.dots, 1, 3)
    dots_long = _nanmean(np.array([a, b]))
    both = np.flatnonzero(np.isfinite(dots_long) & np.isfinite(field_longitudinal))
    if len(both) == 0:
        return []
    last = both[-1]
    d, f = dots_long[last], field_longitudinal[last]
    note = (f"Cross-check at frame {track.frame_numbers[last]}: full-field longitudinal strain "
            f"{f:.4f} vs dots {d:.4f}.")
    if abs(f - d) > max(0.002, 0.15 * abs(d)):
        note += " These disagree, so treat the full-field result with caution."
    return [note]


def fit_poisson(curves: StrainCurves, max_strain: float = 0.0) -> PoissonFit | None:
    """Poisson's ratio = minus the slope of lateral vs longitudinal strain."""
    x, y = curves.longitudinal, curves.lateral
    mask = np.isfinite(x) & np.isfinite(y)
    if max_strain > 0:
        mask &= np.abs(x) <= max_strain
    if mask.sum() < 10 or np.ptp(x[mask]) == 0:
        return None
    slope, intercept = np.polyfit(x[mask], y[mask], 1)
    predicted = slope * x[mask] + intercept
    total = ((y[mask] - y[mask].mean()) ** 2).sum()
    r2 = 1 - ((y[mask] - predicted) ** 2).sum() / total if total > 0 else float("nan")
    return PoissonFit(-slope, slope, intercept, r2, int(mask.sum()), max_strain)


def smooth(values: np.ndarray, window: int, order: int = 2) -> np.ndarray | None:
    """Savitzky-Golay smoothing that skips gaps. None when switched off or too little data.

    Only the stretch between the first and last measured frame is smoothed,
    so missing frames at the start or end (e.g. after a break) don't bend it.
    """
    finite = np.isfinite(values)
    if window <= 0 or finite.sum() <= order + 2:
        return None
    window = min(window, int(finite.sum()))
    window -= (window + 1) % 2   # make it odd
    if window <= order:
        return None
    measured = np.flatnonzero(finite)
    lo, hi = measured[0], measured[-1] + 1
    idx = np.arange(lo, hi)
    filled = np.interp(idx, measured, values[finite])
    half = window // 2
    offsets = np.arange(-half, half + 1)
    coeffs = np.linalg.pinv(np.vander(offsets, order + 1, increasing=True))[0]
    part_out = np.convolve(filled, coeffs[::-1], mode="same")
    # Near the two ends a full window doesn't fit: fit one curve to the first /
    # last window instead of padding, which would bend the line.
    n = len(filled)
    for part, positions in ((slice(0, window), np.arange(half)),
                            (slice(n - window, n), np.arange(n - half, n))):
        x = np.arange(n)[part]
        poly = np.polyfit(x - x[0], filled[part], order)
        part_out[positions] = np.polyval(poly, positions - x[0])
    out = np.full(len(values), np.nan)
    out[lo:hi] = part_out
    out[~finite] = np.nan
    return out
