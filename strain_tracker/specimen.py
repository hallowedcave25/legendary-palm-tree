"""Finding the specimen strip in an image without user input.

Used in two ways:
  * every run: locate the strip's two edge lines and where it meets the
    grips, so lateral strain and contours can cover the whole strip;
  * "Automatic" region mode: also work out the rotation and the 4 dots,
    replacing the manual tuner.

The strip is assumed to run roughly up-and-down, with two dark edge lines.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .imaging import rotate
from .markers import DOT_COUNT, DetectionParams, find_blobs, order_corners

log = logging.getLogger(__name__)

BLUR = 1.5             # px smoothing before looking for dark lines
FOLLOW_WINDOW = 6      # px either side of the previous row's edge position
BACKGROUND_REACH = 14  # px either side used to judge how dark a line is
GAP_ROWS = 6           # rows of weak edge allowed before the strip is said to end
EDGE_ROW_MARGIN = 6    # rows trimmed at each end of the strip
ROI_SIDE_MARGIN = 12   # px added outside each edge line for the automatic ROI
GRIP_CLEARANCE = 20    # rows next to the grips ignored when looking for dots


@dataclass
class Strip:
    rows: np.ndarray        # image rows covered by the strip (top to bottom)
    left: np.ndarray        # left edge line x for each row
    right: np.ndarray       # right edge line x for each row

    @property
    def top(self) -> int:
        return int(self.rows[0])

    @property
    def bottom(self) -> int:
        return int(self.rows[-1])

    def edges_at(self, y: float) -> tuple[float, float]:
        return float(np.interp(y, self.rows, self.left)), float(np.interp(y, self.rows, self.right))


def _dark_lines(profile: np.ndarray, min_contrast: float) -> list[tuple[int, float]]:
    """Local minima in a column profile that are clearly darker than their surroundings."""
    found = []
    n = len(profile)
    for x in range(BACKGROUND_REACH, n - BACKGROUND_REACH):
        window = profile[x - 3:x + 4]
        if profile[x] != window.min():
            continue
        around = max(profile[x - BACKGROUND_REACH:x - 3].max(), profile[x + 4:x + BACKGROUND_REACH + 1].max())
        depth = around - profile[x]
        if depth >= min_contrast:
            found.append((x, float(depth)))
    return found


def _follow(smooth: np.ndarray, start_row: int, start_x: float, step: int,
            min_contrast: float) -> tuple[list[int], list[float]]:
    """Follow one edge line row by row until it fades (into a grip, or off the image)."""
    h, w = smooth.shape
    rows, xs = [], []
    x, weak = start_x, 0
    y = start_row
    while 0 <= y < h:
        lo, hi = int(max(0, round(x) - FOLLOW_WINDOW)), int(min(w, round(x) + FOLLOW_WINDOW + 1))
        segment = smooth[y, lo:hi]
        pos = lo + int(np.argmin(segment))
        bg_lo, bg_hi = max(0, pos - BACKGROUND_REACH), min(w, pos + BACKGROUND_REACH + 1)
        depth = max(smooth[y, bg_lo:max(bg_lo + 1, pos - 3)].max(),
                    smooth[y, min(bg_hi - 1, pos + 4):bg_hi].max()) - smooth[y, pos]
        if depth < min_contrast:
            weak += 1
            if weak > GAP_ROWS:
                break
        else:
            weak = 0
            x = float(pos)
            rows.append(y)
            xs.append(x)
        y += step
    return rows, xs


def find_strip(gray: np.ndarray, centre_x: float | None = None,
               min_contrast: float = 15.0) -> Strip | None:
    """Locate the strip's two edge lines in an (already rotated) image.

    centre_x: a point known to be inside the strip (e.g. the middle of the dots).
    Returns None if two clear edge lines can't be found.
    """
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), BLUR)
    h, w = smooth.shape
    band = smooth[int(h * 0.25):int(h * 0.6)]
    profile = np.median(band, axis=0)
    lines = _dark_lines(profile, min_contrast)
    if len(lines) < 2:
        return None

    if centre_x is not None:
        left = [l for l in lines if l[0] < centre_x]
        right = [l for l in lines if l[0] > centre_x]
        if not left or not right:
            return None
        left_x = max(left, key=lambda l: l[1])[0]      # darkest line on each side
        right_x = max(right, key=lambda l: l[1])[0]
    else:
        strongest = sorted(lines, key=lambda l: l[1], reverse=True)[:2]
        left_x, right_x = sorted(l[0] for l in strongest)
    if right_x - left_x < 10:
        return None

    mid = int(h * 0.42)
    tracks = []
    for x0 in (left_x, right_x):
        up_rows, up_xs = _follow(smooth, mid, x0, -1, min_contrast)
        down_rows, down_xs = _follow(smooth, mid + 1, x0, +1, min_contrast)
        rows = np.array(up_rows[::-1] + down_rows)
        xs = np.array(up_xs[::-1] + down_xs)
        if len(rows) < 20:
            return None
        tracks.append((rows, xs))

    top = max(tracks[0][0][0], tracks[1][0][0]) + EDGE_ROW_MARGIN
    bottom = min(tracks[0][0][-1], tracks[1][0][-1]) - EDGE_ROW_MARGIN
    if bottom - top < 20:
        return None
    rows = np.arange(top, bottom + 1)
    left = np.interp(rows, *tracks[0])
    right = np.interp(rows, *tracks[1])
    return Strip(rows=rows, left=left, right=right)


def estimate_rotation(gray: np.ndarray, min_contrast: float = 15.0) -> float:
    """Rotation (degrees, for imaging.rotate) that makes the strip edges vertical."""
    angle = 0.0
    for _ in range(2):                      # second pass refines the first
        strip = find_strip(rotate(gray, angle), min_contrast=min_contrast)
        if strip is None:
            return angle
        keep = slice(len(strip.rows) // 5, len(strip.rows) * 4 // 5)
        slopes = [np.polyfit(strip.rows[keep], xs[keep], 1)[0] for xs in (strip.left, strip.right)]
        angle -= float(np.degrees(np.arctan(np.mean(slopes))))
    return round(angle, 2)


@dataclass
class AutoResult:
    tuning: dict
    strip: Strip
    dots: np.ndarray
    rotated: np.ndarray


def auto_detect(gray: np.ndarray, min_contrast: float = 15.0) -> AutoResult:
    """Find rotation, the strip and the 4 dots. Raises ValueError with a plain message on failure."""
    angle = estimate_rotation(gray, min_contrast)
    rotated = rotate(gray, angle)
    strip = find_strip(rotated, min_contrast=min_contrast)
    if strip is None:
        raise ValueError("Could not find the specimen's two edge lines. Use Manual mode instead.")

    x0 = int(max(0, np.min(strip.left) - ROI_SIDE_MARGIN))
    x1 = int(min(rotated.shape[1], np.max(strip.right) + ROI_SIDE_MARGIN))
    roi = [x0, strip.top, x1 - x0, strip.bottom - strip.top]

    # Dots: try a few sensitivities until exactly two-on-top, two-below blobs show up.
    inner_lo = int(np.median(strip.left)) + 4
    inner_hi = int(np.median(strip.right)) - 4
    row_lo, row_hi = strip.top + GRIP_CLEARANCE, strip.bottom - GRIP_CLEARANCE
    crop = rotated[row_lo:row_hi, inner_lo:inner_hi]
    for c_value in (25, 20, 30, 15, 35, 10, 40):
        params = DetectionParams(block_size=31, c_value=c_value, min_area=15, max_area=3000)
        blobs = find_blobs(crop, params)
        if len(blobs) < DOT_COUNT:
            continue
        top4 = blobs[:DOT_COUNT]
        areas = [b[2] for b in top4]
        if max(areas) > 3 * min(areas):
            continue
        points = order_corners(np.array([[x + inner_lo, y + row_lo] for x, y, _ in top4]))
        if abs(points[0, 1] - points[1, 1]) > 15 or abs(points[2, 1] - points[3, 1]) > 15:
            continue
        if points[2, 1] - points[0, 1] < 30:
            continue
        tuning = {
            "roi": [int(v) for v in roi], "rotation": angle, "block_size": 31, "c_val": c_value,
            "invert": 0, "min_area": int(min(areas) * 0.5), "max_area": int(max(areas) * 2),
            "roi_mode": "auto",
        }
        return AutoResult(tuning=tuning, strip=strip, dots=points, rotated=rotated)
    raise ValueError("Found the specimen but not its 4 dots. Use Manual mode instead.")


def render_preview(result: AutoResult, max_height: int = 640) -> bytes:
    """PNG showing what was detected: strip edges (green), ROI box (blue), dots (red)."""
    image = cv2.cvtColor(result.rotated, cv2.COLOR_GRAY2BGR)
    pts = lambda xs: np.stack([xs, result.strip.rows], axis=1).astype(np.int32)
    cv2.polylines(image, [pts(result.strip.left), pts(result.strip.right)], False, (90, 200, 90), 2)
    x, y, w, h = result.tuning["roi"]
    cv2.rectangle(image, (x, y), (x + w, y + h), (230, 140, 40), 2)
    for px, py in result.dots:
        cv2.circle(image, (int(px), int(py)), 6, (60, 60, 230), 2)
    if image.shape[0] > max_height:
        scale = max_height / image.shape[0]
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", image)
    return png.tobytes() if ok else b""
