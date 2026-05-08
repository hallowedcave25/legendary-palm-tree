"""
Interactive Tuning Tool for Optical Strain Tracker.
"""

import cv2
import numpy as np
import os
import json
import argparse
from tracker import get_image_files

def nothing(x):
    pass

class TuningState:
    def __init__(self, roi=None, scale=1.0, full_w=0):
        self.roi = list(roi) if roi else [0, 0, 0, 0]
        self.scale = scale
        self.full_w = full_w  # Scaled width of the selection area
        self.drawing = False
        self.start_pt = (0, 0)

def on_mouse(event, x, y, flags, param):
    state = param
    # Only allow interaction within the first image (Full Image)
    if not state.drawing and x > state.full_w:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        state.drawing = True
        state.start_pt = (int(x / state.scale), int(y / state.scale))
        state.roi = [state.start_pt[0], state.start_pt[1], 1, 1]
    elif event == cv2.EVENT_MOUSEMOVE:
        if state.drawing:
            # Clamp x to full_w
            curr_x = min(x, state.full_w)
            curr_x_orig, curr_y_orig = int(curr_x / state.scale), int(y / state.scale)
            x0 = min(state.start_pt[0], curr_x_orig)
            y0 = min(state.start_pt[1], curr_y_orig)
            w = abs(curr_x_orig - state.start_pt[0])
            h = abs(curr_y_orig - state.start_pt[1])
            state.roi = [x0, y0, w, h]
    elif event == cv2.EVENT_LBUTTONUP:
        state.drawing = False
        curr_x = min(x, state.full_w)
        curr_x_orig, curr_y_orig = int(curr_x / state.scale), int(y / state.scale)
        x0 = min(state.start_pt[0], curr_x_orig)
        y0 = min(state.start_pt[1], curr_y_orig)
        w = abs(curr_x_orig - state.start_pt[0])
        h = abs(curr_y_orig - state.start_pt[1])
        state.roi = [x0, y0, w, h]

def fit_to_panel(img, target_w, target_h):
    """Resize image to fit in target dimensions while preserving aspect ratio."""
    h, w = img.shape[:2]
    ratio = min(target_w / w, target_h / h)
    new_w, new_h = int(w * ratio), int(h * ratio)
    
    # Use INTER_AREA for downscaling (better quality)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Create black canvas and center the resized image
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    if len(img.shape) == 2: # Gray to BGR
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        
    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    return canvas

def tune_dataset(name, image_dir):
    from tracker import load_config
    files = get_image_files(image_dir)
    if not files:
        print(f"No images found in {image_dir}")
        return

    img_raw = cv2.imread(files[0])
    if img_raw is None:
        print(f"Could not load image: {files[0]}")
        return

    h_orig, w_orig = img_raw.shape[:2]
    
    # Dashboard configuration
    PANEL_H = 600
    PANEL_W = 500
    scale = PANEL_H / h_orig
    
    # Load existing config
    config = load_config(image_dir) or {}
    initial_roi = config.get("roi")
    if not initial_roi or len(initial_roi) != 4 or initial_roi[2] == 0 or initial_roi[3] == 0:
        initial_roi = [0, 0, 0, 0]
    
    # Calculate initial window width
    full_w_scaled = int(w_orig * scale)
    total_w = full_w_scaled + 10 + (PANEL_W * 2)

    state = TuningState(roi=initial_roi, scale=scale, full_w=full_w_scaled)

    WIN_NAME = "Optical Strain Tuner Dashboard"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, total_w, PANEL_H + 50)
    cv2.setMouseCallback(WIN_NAME, on_mouse, state)
    
    # Initialize trackbars
    cv2.createTrackbar("BlockSize", WIN_NAME, config.get("block_size", 31), 255, nothing)
    cv2.createTrackbar("C (Sens)", WIN_NAME, config.get("c_val", 25), 100, nothing)
    cv2.createTrackbar("Invert", WIN_NAME, config.get("invert", 0), 1, nothing)
    cv2.createTrackbar("MinArea", WIN_NAME, config.get("min_area", 100), 2000, nothing)
    cv2.createTrackbar("MaxArea", WIN_NAME, config.get("max_area", 1000), 5000, nothing)
    cv2.createTrackbar("Rotation", WIN_NAME, config.get("rotation", 0) + 180, 360, nothing)

    print("\n--- Dashboard Controls ---")
    print("1. ADJUST ROTATION: Use slider to align specimen vertically.")
    print("2. DRAW ROI: Click and drag on the LEFT panel.")
    print("3. TUNE: Adjust detection sliders.")
    print("\nKeys: 's' to Save, 'q' to Quit.")

    while True:
        bs = cv2.getTrackbarPos("BlockSize", WIN_NAME)
        c_val = cv2.getTrackbarPos("C (Sens)", WIN_NAME)
        inv = cv2.getTrackbarPos("Invert", WIN_NAME)
        min_a = cv2.getTrackbarPos("MinArea", WIN_NAME)
        max_a = cv2.getTrackbarPos("MaxArea", WIN_NAME)
        rot_val = cv2.getTrackbarPos("Rotation", WIN_NAME) - 180

        if bs % 2 == 0: bs += 1
        if bs < 3: bs = 3

        # Apply Global Rotation to the raw image for live feedback
        center = (w_orig // 2, h_orig // 2)
        rot_matrix = cv2.getRotationMatrix2D(center, rot_val, 1.0)
        rotated_full_bgr = cv2.warpAffine(img_raw, rot_matrix, (w_orig, h_orig))
        rotated_full_gray = cv2.cvtColor(rotated_full_bgr, cv2.COLOR_BGR2GRAY)
        
        display_full = cv2.resize(rotated_full_bgr, (full_w_scaled, PANEL_H), interpolation=cv2.INTER_AREA)

        # 1. Left Panel
        left_panel = display_full.copy()
        rx, ry, rw, rh = state.roi
        if rw > 0 and rh > 0:
            cv2.rectangle(left_panel, (int(rx*scale), int(ry*scale)), 
                          (int((rx+rw)*scale), int((ry+rh)*scale)), (0, 255, 0), 2)
        else:
            cv2.putText(left_panel, "DRAG ROI", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # 2. Middle and Right Panels
        if rw > 0 and rh > 0 and not state.drawing:
            rx_c = max(0, min(rx, w_orig - 1))
            ry_c = max(0, min(ry, h_orig - 1))
            rw_c = max(1, min(rw, w_orig - rx_c))
            rh_c = max(1, min(rh, h_orig - ry_c))
            
            # Crop from already rotated full image
            crop_gray = rotated_full_gray[ry_c:ry_c+rh_c, rx_c:rx_c+rw_c]

            thresh_type = cv2.THRESH_BINARY_INV if inv == 1 else cv2.THRESH_BINARY
            binary = cv2.adaptiveThreshold(
                crop_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, thresh_type,
                blockSize=bs, C=c_val
            )

            algo_binary = binary if inv == 1 else cv2.bitwise_not(binary)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            algo_binary = cv2.morphologyEx(algo_binary, cv2.MORPH_OPEN, kernel)

            n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(algo_binary)
            mid_raw = cv2.cvtColor(crop_gray, cv2.COLOR_GRAY2BGR)
            
            for i in range(1, n_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if min_a <= area <= max_a:
                    cx, cy = centroids[i]
                    cv2.circle(mid_raw, (int(cx), int(cy)), 6, (0, 0, 255), -1)
            
            mid_panel = fit_to_panel(mid_raw, PANEL_W, PANEL_H)
            right_panel = fit_to_panel(binary, PANEL_W, PANEL_H)
        else:
            mid_panel = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
            right_panel = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
            msg = "RELEASING..." if state.drawing else "NO ROI"
            cv2.putText(mid_panel, msg, (int(PANEL_W/4), int(PANEL_H/2)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Combine
        divider = np.zeros((PANEL_H, 5, 3), dtype=np.uint8)
        divider[:] = (50, 50, 50)
        
        dashboard = np.hstack([left_panel, divider, mid_panel, divider, right_panel])
        cv2.imshow(WIN_NAME, dashboard)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('s'):
            params = {
                "roi": [int(rx), int(ry), int(rw), int(rh)],
                "block_size": bs,
                "c_val": c_val,
                "invert": inv,
                "min_area": min_a,
                "max_area": max_a,
                "rotation": rot_val
            }
            config_path = os.path.join(image_dir, "config.json")
            with open(config_path, 'w') as f:
                json.dump(params, f, indent=4)
            print(f"Success: Configuration saved to {config_path}")
            break
        elif key == ord('q'):
            print("Quitting...")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    args = parser.parse_args()
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    image_dir = os.path.join(BASE, "data", "raw", args.dataset)
    tune_dataset(args.dataset, image_dir)
