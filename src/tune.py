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

def tune_dataset(name, image_dir):
    files = get_image_files(image_dir)
    if not files:
        print(f"No images found in {image_dir}")
        return

    img = cv2.imread(files[0])
    if img is None:
        print(f"Could not load image: {files[0]}")
        return

    # Resize for ROI selection if huge, but keep track of scale
    h_orig, w_orig = img.shape[:2]
    screen_h = 800
    scale = 1.0
    if h_orig > screen_h:
        scale = screen_h / h_orig
        
    display_img = cv2.resize(img, (int(w_orig * scale), int(h_orig * scale)))

    # 1. Manual ROI Selection
    print("\n--- ROI Selection ---")
    print("1. Drag a rectangle over the markers.")
    print("2. Press ENTER or SPACE to confirm.")
    print("3. Press 'c' to cancel and use full image.")
    
    cv2.namedWindow("Select ROI", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Select ROI", int(w_orig * scale), int(h_orig * scale))
    
    roi = cv2.selectROI("Select ROI", display_img, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select ROI")

    # Rescale ROI back to original coordinates
    x, y, w, h = [int(v / scale) for v in roi]
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if w == 0 or h == 0:
        crop_gray = gray
        offset = (0, 0)
    else:
        crop_gray = gray[y:y+h, x:x+w]
        offset = (x, y)

    # 2. Interactive Parameter Tuning
    cv2.namedWindow("Tuning", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Binary", cv2.WINDOW_NORMAL)
    
    # Resize windows to be visible
    cv2.resizeWindow("Tuning", 800, 800)
    cv2.resizeWindow("Binary", 800, 800)

    cv2.createTrackbar("BlockSize", "Tuning", 31, 255, nothing)
    cv2.createTrackbar("C (Sens)", "Tuning", 25, 100, nothing)
    cv2.createTrackbar("Invert", "Tuning", 0, 1, nothing) # 1 = THRESH_BINARY_INV, 0 = THRESH_BINARY
    cv2.createTrackbar("MinArea", "Tuning", 100, 2000, nothing)
    cv2.createTrackbar("MaxArea", "Tuning", 1000, 5000, nothing)
    cv2.createTrackbar("Rotation", "Tuning", 180, 360, nothing)

    print("\n--- Parameter Tuning ---")
    print("Adjust sliders until markers are red dots on the 'Tuning' window.")
    print("IMPORTANT: In the 'Binary' window, markers should be WHITE on BLACK background.")
    print("Press 's' to SAVE and exit.")
    print("Press 'q' to QUIT without saving.")

    params = {}

    while True:
        bs = cv2.getTrackbarPos("BlockSize", "Tuning")
        c_val = cv2.getTrackbarPos("C (Sens)", "Tuning")
        inv = cv2.getTrackbarPos("Invert", "Tuning")
        min_a = cv2.getTrackbarPos("MinArea", "Tuning")
        max_a = cv2.getTrackbarPos("MaxArea", "Tuning")
        rot_val = cv2.getTrackbarPos("Rotation", "Tuning") - 180

        if bs % 2 == 0: bs += 1
        if bs < 3: bs = 3

        # Apply Rotation
        h_crop, w_crop = crop_gray.shape[:2]
        center = (w_crop // 2, h_crop // 2)
        rot_matrix = cv2.getRotationMatrix2D(center, rot_val, 1.0)
        rotated_crop = cv2.warpAffine(crop_gray, rot_matrix, (w_crop, h_crop))

        thresh_type = cv2.THRESH_BINARY_INV if inv == 1 else cv2.THRESH_BINARY

        # Process
        binary = cv2.adaptiveThreshold(
            rotated_crop, 255, cv2.ADAPTIVE_THRESH_MEAN_C, thresh_type,
            blockSize=bs, C=c_val
        )

        # Internal inversion for detection
        algo_binary = binary if inv == 1 else cv2.bitwise_not(binary)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        algo_binary = cv2.morphologyEx(algo_binary, cv2.MORPH_OPEN, kernel)

        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(algo_binary)
        preview = cv2.cvtColor(rotated_crop, cv2.COLOR_GRAY2BGR)
        
        detected_count = 0
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if min_a <= area <= max_a:
                cx, cy = centroids[i]
                cv2.circle(preview, (int(cx), int(cy)), 10, (0, 0, 255), -1)
                detected_count += 1
        
        cv2.imshow("Tuning", preview)
        cv2.imshow("Binary", binary)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('s'):
            params = {
                "roi": [int(x), int(y), int(w), int(h)],
                "block_size": bs,
                "c_val": c_val,
                "invert": inv,
                "min_area": min_a,
                "max_area": max_a,
                "rotation": rot_val
            }
            print("Saving configuration...")
            break
        elif key == ord('q'):
            print("Quitting...")
            break

    cv2.destroyAllWindows()

    if params:
        config_path = os.path.join(image_dir, "config.json")
        with open(config_path, 'w') as f:
            json.dump(params, f, indent=4)
        print(f"Success: Configuration saved to {config_path}")
        return params
    return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    args = parser.parse_args()
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    image_dir = os.path.join(BASE, "data", "raw", args.dataset)
    tune_dataset(args.dataset, image_dir)
