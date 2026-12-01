"""Optical Strain Tracker - start here.

    python main.py                         open the app
    python main.py --no-gui --dataset DIR  run once from the terminal with saved/default settings
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from strain_tracker.dependencies import ensure_dependencies  # noqa: E402  (standard library only)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optical strain tracker")
    parser.add_argument("--no-gui", action="store_true", help="run in the terminal without the window")
    parser.add_argument("--dataset", help="dataset folder (terminal mode)")
    parser.add_argument("--mode", help="tracking method: dot_patch_edges, dot_patch, full_field or classic")
    parser.add_argument("--max-frames", type=int, help="stop after this many images")
    parser.add_argument("--step", type=int, help="use every Nth image")
    parser.add_argument("--tune", action="store_true", help="open the tuning window for --dataset first")
    return parser.parse_args()


def run_in_terminal(args: argparse.Namespace) -> int:
    from strain_tracker import settings as cfg
    from strain_tracker.pipeline import run_analysis
    from strain_tracker.trackers import TrackingError

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    values = cfg.load_saved()
    overrides = {"dataset_dir": args.dataset, "tracker_mode": args.mode,
                 "max_frames": args.max_frames, "frame_step": args.step}
    values.update({k: v for k, v in overrides.items() if v is not None})
    values, errors = cfg.validate(values)
    if errors:
        print("\n".join(f"ERROR: {e}" for e in errors), file=sys.stderr)
        return 2
    if not values["dataset_dir"]:
        print("ERROR: give a dataset folder with --dataset", file=sys.stderr)
        return 2
    if args.tune:
        from strain_tracker.tuner import tune
        tune(Path(values["dataset_dir"]))
    try:
        output = run_analysis(values)
    except (TrackingError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if output.poisson is not None:
        print(f"\nPoisson's ratio: {output.poisson.ratio:.4f}")
    print(f"Results: {output.output_dir}")
    return 0


def main() -> int:
    args = parse_args()
    ensure_dependencies(include_gui=not args.no_gui)
    if args.no_gui:
        return run_in_terminal(args)
    from strain_tracker.ui.app import launch
    launch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
