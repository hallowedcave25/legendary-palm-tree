"""
Optical Tracking of Gauge Length — Main Script.
"""

import os
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from tracker import (
    track_markers, compute_gauge_and_strain, get_image_files, load_config
)


BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = {
    "dbe0b": os.path.join(BASE, "data", "raw", "dbe0b"),
    "dbe0c": os.path.join(BASE, "data", "raw", "dbe0c"),
}

# Marker pairs that define gauge lengths
# Markers sorted: 0=top-left, 1=top-right, 2=bottom-left, 3=bottom-right
LONGITUDINAL_PAIRS = [(0, 2), (1, 3)] # Vertical
LATERAL_PAIRS = [(0, 1), (2, 3)]      # Horizontal


def analyze(name, image_dir, frame_step=1, max_frames=None):
    """Run tracking on one dataset and plot results."""
    print(f"\n{'='*50}")
    print(f"Dataset: {name}")
    print(f"{'='*50}")

    config = load_config(image_dir)
    if not config or "block_size" not in config:
        print(f"WARNING: No tuning config found for {name}.")
        print(f"Please run: python3 src/tune.py {name}")
        return None

    n_files = len(get_image_files(image_dir))
    print(f"Total images: {n_files}")

    results = track_markers(image_dir, frame_step=frame_step,
                            max_frames=max_frames)

    times = np.array(results["times"])
    centroids = results["centroids"]
    config = results["config"]

    # Calibration factors
    mm_px_x = config.get("mm_per_pixel_x", 1.0)
    mm_px_y = config.get("mm_per_pixel_y", 1.0)

    # Compute Long. and Lat. data
    long_data = {}
    for a, b in LONGITUDINAL_PAIRS:
        long_data[(a, b)] = compute_gauge_and_strain(centroids, a, b, mm_px_y, 'vertical')
    
    lat_data = {}
    for a, b in LATERAL_PAIRS:
        lat_data[(a, b)] = compute_gauge_and_strain(centroids, a, b, mm_px_x, 'horizontal')

    # Average strains
    avg_long_strain = np.nanmean([d[2] for d in long_data.values()], axis=0)
    avg_lat_strain = np.nanmean([d[2] for d in lat_data.values()], axis=0)
    
    # --- Plot ---
    fig, axes = plt.subplots(4, 1, figsize=(12, 18))

    # 1. Longitudinal Strain vs Time
    axes[0].scatter(times, avg_long_strain, s=2, alpha=0.5, label="Raw Avg")
    axes[0].set_ylabel("Long. Strain")
    axes[0].set_title(f"{name} — Longitudinal Strain vs Time")
    axes[0].grid(True, alpha=0.3)

    # 2. Lateral Strain vs Time
    axes[1].scatter(times, avg_lat_strain, s=2, alpha=0.5, color='orange', label="Raw Avg")
    axes[1].set_ylabel("Lateral Strain")
    axes[1].set_title("Lateral Strain vs Time")
    axes[1].grid(True, alpha=0.3)

    # 3. Longitudinal vs Lateral Comparison
    axes[2].plot(times, avg_long_strain, label="Longitudinal Strain")
    axes[2].plot(times, avg_lat_strain, label="Lateral Strain")
    axes[2].set_ylabel("Strain")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Strain Comparison vs Time")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    # 4. LATERAL VS LONGITUDINAL (The Poisson Slope Plot)
    mask = (~np.isnan(avg_long_strain)) & (~np.isnan(avg_lat_strain))
    if np.any(mask):
        x_data = avg_long_strain[mask]
        y_data = avg_lat_strain[mask]
        axes[3].scatter(x_data, y_data, s=2, alpha=0.5, color='purple')
        
        # Simple Linear Fit for Poisson's Ratio
        if len(x_data) > 1:
            m, b = np.polyfit(x_data, y_data, 1)
            axes[3].plot(x_data, (m * x_data + b), 'r--', 
                         label=f"Fit (Slope: {m:.3f})")
            print(f"Calculated Poisson's Ratio (Slope): {-m:.3f}")

    axes[3].set_xlabel("Longitudinal Strain")
    axes[3].set_ylabel("Lateral Strain")
    axes[3].set_title("Poisson Analysis: Lateral vs Longitudinal Strain")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(BASE, "results", f"{name}_scientific_analysis.png")
    plt.savefig(out_path, dpi=150)
    
    print(f"Scientific Plot saved: {out_path}")
    plt.show()

    return results


def main():
    parser = argparse.ArgumentParser(description="Gauge Length Optical Tracker")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    targets = {args.dataset: DATASETS[args.dataset]} if args.dataset else DATASETS
    for name, path in targets.items():
        if os.path.isdir(path):
            analyze(name, path, frame_step=args.step, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
