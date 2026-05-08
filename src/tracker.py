"""
Optical Tracking of Gauge Length Using Binary Image Analysis.
"""

import cv2
import numpy as np
import os
import glob
import json
import re


def load_config(directory):
    """
    Read config1.dat calibration file AND config.json tuning file.
    Returns dict with merged fields.
    """
    # 1. Physical Calibration (from experiment)
    dat_path = os.path.join(directory, "config1.dat")
    config = {}
    if os.path.exists(dat_path):
        try:
            with open(dat_path) as f:
                content = f.read().strip()
                if content:
                    vals = [float(x) for x in content.split(",")]
                    config.update({
                        "n_frames": int(vals[0]),
                        "start_frame": int(vals[1]),
                        "mm_per_pixel_x": vals[6],
                        "mm_per_pixel_y": vals[7],
                        "seconds_per_frame": vals[8] if len(vals) > 8 else 1.0,
                    })
        except Exception as e:
            print(f"Error reading config1.dat: {e}")

    # 2. Tuning Parameters (from tune.py)
    json_path = os.path.join(directory, "config.json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            tuning = json.load(f)
        config.update(tuning)

    return config if config else None


def get_image_files(directory):
    """Get numerically sorted list of .jpg files."""
    pattern = os.path.join(directory, "*.jpg")
    files = glob.glob(pattern)
    files.sort(key=frame_index_from_filename)
    return files


def frame_index_from_filename(filepath):
    """Extract frame number from filename like prefix-NNNN.jpg"""
    base = os.path.splitext(os.path.basename(filepath))[0]
    match = re.search(r'-(\d+)(?:\(\d+\))?$', base)
    return int(match.group(1)) if match else 0


def detect_markers(gray, n_markers=4, params=None):
    """
    Detect circular markers.
    """
    if params is None:
        params = {"block_size": 31, "c_val": 25, "invert": 0, "min_area": 20, "max_area": 2000}

    thresh_type = cv2.THRESH_BINARY_INV if params.get("invert", 0) == 1 else cv2.THRESH_BINARY

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, thresh_type,
        blockSize=params["block_size"], C=params["c_val"]
    )

    algo_binary = binary if params.get("invert", 0) == 1 else cv2.bitwise_not(binary)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    algo_binary = cv2.morphologyEx(algo_binary, cv2.MORPH_OPEN, kernel, iterations=1)
    algo_binary = cv2.morphologyEx(algo_binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(algo_binary)

    candidates = []
    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]

        if area < params["min_area"] or area > params["max_area"]:
            continue

        aspect = min(w, h) / max(w, h) if max(w, h) > 0 else 0
        if aspect < 0.3:
            continue

        cx, cy = centroids[i]
        candidates.append((cx, cy, area))

    if not candidates:
        return None

    candidates.sort(key=lambda c: c[2], reverse=True)
    markers = candidates[:n_markers]
    markers.sort(key=lambda c: (round(c[1] / 50), c[0]))

    return [(m[0], m[1]) for m in markers]


def match_markers(prev, curr, max_dist=50):
    """
    Match current markers to previous frame by nearest neighbor.
    """
    if curr is None:
        return [None] * len(prev)

    prev_arr = np.array(prev)
    curr_arr = np.array(curr)
    matched = [None] * len(prev)
    used = set()

    for i, p in enumerate(prev_arr):
        dists = np.sqrt(np.sum((curr_arr - p) ** 2, axis=1))
        for j in np.argsort(dists):
            if j not in used and dists[j] < max_dist:
                matched[i] = (curr_arr[j][0], curr_arr[j][1])
                used.add(j)
                break

    return matched


def track_markers(image_dir, frame_step=1, max_frames=None):
    """
    Track 4 markers with sorting and jump protection.
    """
    files = get_image_files(image_dir)
    config = load_config(image_dir)
    spf = config.get("seconds_per_frame", 1.0) if config else 1.0

    roi = config.get("roi") if config else None
    params = config if config and "block_size" in config else None

    files = files[::frame_step]
    if max_frames:
        files = files[:max_frames]

    n = len(files)
    centroids = np.full((n, 4, 2), np.nan)
    frames = []
    times = []
    prev_markers = None
    
    # Max allowed movement between frames (in pixels)
    MAX_JUMP = 30 

    print(f"Tracking 4 markers across {n} frames (Chronological)...")
    
    found_count = 0
    for i, path in enumerate(files):
        idx = frame_index_from_filename(path)
        frames.append(idx)
        times.append(idx * spf)

        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None: continue

        # 1. Apply Global Rotation first
        rotation = params.get("rotation", 0) if params else 0
        if rotation != 0:
            img_h, img_w = gray.shape[:2]
            center = (img_w // 2, img_h // 2)
            rot_matrix = cv2.getRotationMatrix2D(center, rotation, 1.0)
            gray = cv2.warpAffine(gray, rot_matrix, (img_w, img_h))

        # 2. Crop the ROI from the rotated image
        if roi and roi[2] > 0 and roi[3] > 0:
            x0, y0, w, h = roi
            img_h, img_w = gray.shape[:2]
            x0, y0 = max(0, x0), max(0, y0)
            w = min(w, img_w - x0)
            h = min(h, img_h - y0)
            crop = gray[y0:y0+h, x0:x0+w]
            offset_x, offset_y = x0, y0
        else:
            crop = gray
            offset_x, offset_y = 0, 0

        detected = detect_markers(crop, params=params)
        det_count = len(detected) if detected else 0

        if detected is not None and det_count == 4:
            if prev_markers is None:
                prev_markers = list(detected)
                for j, (cx, cy) in enumerate(detected):
                    centroids[i, j] = [cx + offset_x, cy + offset_y]
                found_count += 1
            else:
                matched = match_markers(prev_markers, detected)
                
                # Check for "Teleportation" (Sudden jumps)
                all_good = True
                for j, m in enumerate(matched):
                    if m is None:
                        all_good = False
                        break
                    dist = np.sqrt((m[0] - prev_markers[j][0])**2 + (m[1] - prev_markers[j][1])**2)
                    if dist > MAX_JUMP:
                        all_good = False
                        break
                
                if all_good:
                    for j, m in enumerate(matched):
                        centroids[i, j] = [m[0] + offset_x, m[1] + offset_y]
                        prev_markers[j] = m
                    found_count += 1
                else:
                    if i > 0: centroids[i] = centroids[i-1]
        else:
            if i > 0: centroids[i] = centroids[i-1]

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n} frames processed (Detections: {found_count})")

    print(f"  Done. {n} frames processed. Total successful detections: {found_count}")
    return {"frames": frames, "times": times, "centroids": centroids, "config": config}


def compute_gauge_and_strain(centroids, pair_a, pair_b, mm_per_pixel=1.0, direction='vertical'):
    """
    Compute gauge length and engineering strain for one marker pair.
    """
    dx = centroids[:, pair_b, 0] - centroids[:, pair_a, 0]
    dy = centroids[:, pair_b, 1] - centroids[:, pair_a, 1]
    
    gauge_px = np.sqrt(dx ** 2 + dy ** 2)
    gauge_mm = gauge_px * mm_per_pixel

    valid_indices = np.where(~np.isnan(gauge_px))[0]
    if len(valid_indices) == 0:
        return gauge_px, gauge_mm, np.full_like(gauge_px, np.nan)

    d0 = gauge_px[valid_indices[0]]
    strain = (gauge_px - d0) / d0

    return gauge_px, gauge_mm, strain
