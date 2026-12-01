"""Tuning window: choose rotation, the region of interest and dot-detection values.

Run from the app's "Tune detection" button, or directly:
    python -m strain_tracker.tuner <dataset folder>

Left panel: drag a box (the ROI) around the dots.
Middle panel: the ROI with detected dots marked (red) - aim for exactly 4.
Right panel: the black-and-white image the detector works on.
Keys: S = save to config.json, Q or Esc = close without saving.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .dataset import list_images, read_prefix, read_tuning, save_tuning
from .imaging import clip_roi, rotate
from .markers import DOT_COUNT, DetectionParams, binarize, find_blobs

WINDOW = "Strain tracker - tuning   (S: save   Q: quit)"
PANEL_H, PANEL_W = 600, 420
GREEN, RED, WHITE, AMBER = (90, 200, 90), (60, 60, 230), (240, 240, 240), (40, 170, 240)


class RoiDrawer:
    """Mouse handling for dragging the ROI on the left panel."""

    def __init__(self, roi, scale: float, panel_width: int):
        self.roi = list(roi) if roi else [0, 0, 0, 0]
        self.scale = scale
        self.panel_width = panel_width
        self.dragging = False
        self.anchor = (0, 0)

    def _to_image(self, x, y):
        x = min(max(x, 0), self.panel_width)
        return int(x / self.scale), int(y / self.scale)

    def on_mouse(self, event, x, y, _flags, _param):
        if not self.dragging and x > self.panel_width:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.anchor = self._to_image(x, y)
            self.roi = [*self.anchor, 1, 1]
        elif event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP) and self.dragging:
            cx, cy = self._to_image(x, y)
            ax, ay = self.anchor
            self.roi = [min(ax, cx), min(ay, cy), abs(cx - ax), abs(cy - ay)]
            if event == cv2.EVENT_LBUTTONUP:
                self.dragging = False


def fit_to_panel(img: np.ndarray, width: int, height: int) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    ratio = min(width / w, height / h)
    resized = cv2.resize(img, (max(1, int(w * ratio)), max(1, int(h * ratio))),
                         interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_NEAREST)
    canvas = np.zeros((height, width, 3), np.uint8)
    y0, x0 = (height - resized.shape[0]) // 2, (width - resized.shape[1]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    return canvas


def message_panel(text: str) -> np.ndarray:
    panel = np.full((PANEL_H, PANEL_W, 3), 30, np.uint8)
    cv2.putText(panel, text, (30, PANEL_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    return panel


def draw_dashboard(first, drawer, params, angle, scale, left_w) -> np.ndarray:
    """The three side-by-side panels shown in the tuning window."""
    rotated = rotate(first, angle)
    left = cv2.cvtColor(cv2.resize(rotated, (left_w, PANEL_H), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_GRAY2BGR)
    rx, ry, rw, rh = drawer.roi
    if rw > 1 and rh > 1:
        cv2.rectangle(left, (int(rx * scale), int(ry * scale)),
                      (int((rx + rw) * scale), int((ry + rh) * scale)), GREEN, 2)
    else:
        cv2.putText(left, "Drag a box around the dots", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, AMBER, 2)

    if rw > 1 and rh > 1 and not drawer.dragging:
        x, y, cw, ch = clip_roi(drawer.roi, rotated.shape)
        crop = rotated[y:y + ch, x:x + cw]
        blobs = find_blobs(crop, params)
        marked = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        for i, (bx, by, _area) in enumerate(blobs):
            colour = RED if i < DOT_COUNT else AMBER
            cv2.circle(marked, (int(bx), int(by)), 4, colour, -1)
        middle = fit_to_panel(marked, PANEL_W, PANEL_H)
        right = fit_to_panel(binarize(crop, params), PANEL_W, PANEL_H)
        status = (f"{len(blobs)} dots found - good" if len(blobs) == DOT_COUNT
                  else f"{len(blobs)} found - need exactly {DOT_COUNT}")
        cv2.putText(middle, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    GREEN if len(blobs) == DOT_COUNT else AMBER, 2)
    else:
        middle = right = message_panel("Release to preview" if drawer.dragging else "No ROI yet")

    divider = np.full((PANEL_H, 5, 3), 50, np.uint8)
    return np.hstack([left, divider, middle, divider, right])


def tune(folder: Path) -> bool:
    """Open the tuning window. Returns True if values were saved."""
    images = list_images(folder, read_prefix(folder))
    if not images:
        print(f"No images found in {folder}")
        return False
    first = cv2.imread(str(images[0]), cv2.IMREAD_GRAYSCALE)
    if first is None:
        print(f"Could not open {images[0]}")
        return False

    config = read_tuning(folder)
    defaults = DetectionParams()
    h, w = first.shape
    scale = PANEL_H / h
    left_w = int(w * scale)
    drawer = RoiDrawer(config.get("roi"), scale, left_w)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, left_w + 2 * PANEL_W + 10, PANEL_H + 220)
    cv2.setMouseCallback(WINDOW, drawer.on_mouse)
    noop = lambda _v: None
    cv2.createTrackbar("Rotation (+180)", WINDOW, int(config.get("rotation", 0)) + 180, 360, noop)
    cv2.createTrackbar("Block size", WINDOW, int(config.get("block_size", defaults.block_size)), 255, noop)
    cv2.createTrackbar("Sensitivity C", WINDOW, int(config.get("c_val", defaults.c_value)), 100, noop)
    cv2.createTrackbar("Invert", WINDOW, int(config.get("invert", 0)), 1, noop)
    cv2.createTrackbar("Min area", WINDOW, int(config.get("min_area", defaults.min_area)), 2000, noop)
    cv2.createTrackbar("Max area", WINDOW, int(config.get("max_area", defaults.max_area)), 5000, noop)

    print(__doc__)
    saved = False
    while True:
        angle = cv2.getTrackbarPos("Rotation (+180)", WINDOW) - 180
        block = max(3, cv2.getTrackbarPos("Block size", WINDOW) | 1)
        params = DetectionParams(
            block_size=block,
            c_value=cv2.getTrackbarPos("Sensitivity C", WINDOW),
            invert=bool(cv2.getTrackbarPos("Invert", WINDOW)),
            min_area=cv2.getTrackbarPos("Min area", WINDOW),
            max_area=cv2.getTrackbarPos("Max area", WINDOW),
        )
        cv2.imshow(WINDOW, draw_dashboard(first, drawer, params, angle, scale, left_w))

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("s"), ord("S")):
            path = save_tuning(folder, {
                "roi": [int(v) for v in drawer.roi], "block_size": block, "c_val": params.c_value,
                "invert": int(params.invert), "min_area": params.min_area,
                "max_area": params.max_area, "rotation": angle, "roi_mode": "manual",
            })
            print(f"Saved: {path}")
            saved = True
            break
        if key in (ord("q"), ord("Q"), 27):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # window closed with X
            break
    cv2.destroyAllWindows()
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune ROI and dot detection for a dataset.")
    parser.add_argument("folder", help="Dataset folder")
    args = parser.parse_args()
    folder = Path(args.folder).expanduser()
    if not folder.is_dir():
        print(f"Folder not found: {folder}")
        return 2
    try:
        return 0 if tune(folder) else 1
    except cv2.error as exc:
        print("OpenCV could not open a window. If 'opencv-python-headless' is installed, "
              f"replace it with 'opencv-python'.\nDetails: {exc}")
        return 3


if __name__ == "__main__":
    sys.exit(main())
