# Optical Strain Tracker

Measures strain in a tensile specimen from a folder of camera images. It produces:

- longitudinal strain vs time
- lateral strain vs time
- Poisson's ratio
- strain contour maps every N frames

## Quick start

```
python main.py
```

That is the only file you need to run.

1. **Missing packages.** If any are missing, the script lists them and asks whether to install them. If you answer "no", it stops and prints the exact `pip` command to run yourself.
2. **Pick your dataset folder** in the window that opens.
3. **Choose the region:**
   - **Automatic** (default): the app finds the strip's edges, its rotation, the grips and the 4 dots, and shows a preview for you to accept. The whole strip, grip to grip, is analysed.
   - **Manual**: press **Tune detection**, drag a box in the tuning window, adjust the sliders until it says "4 dots found", and press **S** to save. Only the box you draw is analysed.
4. **Press Run analysis.** Every setting already has a default, so you can run without changing anything.

Hover over any **ⓘ** icon to see what that setting does.

The first time the app opens, Flet (the UI library) may download its desktop window component. This happens once.

## What goes in a dataset folder

| File | What it is |
|---|---|
| `*.jpg` / `*.png` / `*.tif` | The image sequence. The frame number is read from the end of each file name, e.g. `...-00123.jpg` |
| `config1.dat` | Calibration from the test rig: mm per pixel (columns 7 and 8) and seconds per frame (column 9) |
| `config.dat` | Image file-name prefix (optional). When present, only matching images are used |
| `config.json` | ROI, rotation and dot-detection values, written by the tuner or by automatic detection (`roi_mode` says which) |

## Tracking methods

| Method | How it works | Use it when |
|---|---|---|
| **Dot patches + edges** (default) | The pixel patch around each dot is matched against the first frame to a fraction of a pixel. The specimen's two edge lines are matched the same way on every row between the dots, which gives the width | Specimens with 4 dots and visible edges |
| **Dot patches** | Same dot matching. Lateral strain comes from the two dot pairs | The edges aren't visible |
| **Full-field DIC** | A grid of patches across the whole ROI is tracked, which gives a real strain map | The surface has a **speckle pattern**. On a plain surface the app warns you and cross-checks the result against the dots |
| **Classic blobs** | The original method: black-and-white blobs, nearest-neighbour matching | Comparing with older results |

Patch matching works on a brightness-normalised copy of each image, so small lighting changes
between frames don't show up as fake strain (before this fix, 1 grey level of brightening gave
-0.00015 of fake lateral strain on the dbe0c images; now ~0).

Test on generated images with known strain (truth ν = 0.35):

| Method | Longitudinal error | Lateral error | ν |
|---|---|---|---|
| Classic | 3.1e-4 | 2.7e-3 | 0.45 |
| Dot patches | 8.9e-5 | 3.8e-4 | 0.352 |
| Dot patches + edges | 8.9e-5 | 1.9e-4 | 0.347 |
| Full-field (speckled images) | 3.2e-4 | 4.7e-4 | 0.358 |

These are synthetic images. Check against your own data before relying on the numbers.

## Output

Everything is saved in `<dataset>/results/<method>/`:

```
strain_summary.png                    only the plots you ticked
strain_data.csv                       the numbers behind them (raw + smoothed)
run_settings.json                     every setting used, so a run can be repeated
contours_every_1000_frames/
    contour_frame_01000.png ...
```

## Contour maps

- Colours: **jet** by default (turbo, viridis and grey available). The colour range is either the
  **same for all frames** (default, so maps can be compared) or **per frame** (setting "Colour range").
- In "Dot patches + edges" mode the map covers the **whole measured strip**:

| Strain | Between the dots | Between the dots and the grips |
|---|---|---|
| Lateral εxx | measured on every row from the edges | measured on every row from the edges |
| Longitudinal εyy | from the 4 dots | one value per zone, from the grip line to the dots (grip slip counts as strain) |
| Shear εxy, von Mises | from the 4 dots | no data (hatched) |

- Areas without a measurement are **hatched grey ("no data")**, never filled with guesses.
- The lateral map combines 9 neighbouring rows to remove row-to-row noise; the curves use every row.
- Other modes map the box between the dots (dot modes) or the tracked grid (full-field).

## Spike filter

Single frames where the strain jumps far away from its neighbours (more than 8× the normal scatter)
are dropped, e.g. the frame just before the break. Turn it off under Advanced → Analysis.

## Terminal mode (no window)

```
python main.py --no-gui --dataset "D:/data/dbe0c" --mode dot_patch_edges
```

Any setting you don't pass on the command line comes from your last saved settings, or the defaults.

## Project layout

```
main.py                     entry point (dependency check, then app or terminal mode)
strain_tracker/
  settings.py               every adjustable value: default, limits, tooltip text
  dependencies.py           package check / optional install (standard library only)
  dataset.py                image listing, config1.dat / config.dat / config.json
  specimen.py               automatic detection: strip edges, rotation, grips, dots, preview
  imaging.py                rotation, ROI clipping, texture filter
  markers.py                black-and-white dot detection (shared with the tuner)
  trackers/                 classic, dot_patch, edges, grips, full_field
  tracking.py               runs a tracker over all frames, detects a specimen break
  strain.py                 strain curves, strain fields, Poisson fit, smoothing
  plots.py / contours.py    figures
  pipeline.py               one full run: track -> strain -> files
  tuner.py                  OpenCV tuning window
  ui/                       Flet (Material 3) app
```

## Limits and unchecked assumptions

- **config1.dat columns.** Only columns 1 and 7–9 are used, and their meaning was never confirmed. The two mm/px values in the sample files differ by about 2.4× even though the dots look round. **This does not affect strain or Poisson's ratio**, only lengths reported in mm.
- **Longitudinal strain between the dots** is blended between the 4 dots, so it shows a smooth gradient, not a local hotspot. Lateral strain is measured row by row, so it can show local narrowing.
- **Zone strain near the grips** uses the grip line as the outer marker, so any slipping of the specimen in the grip counts as strain.
- **Automatic detection** expects a roughly vertical strip with two dark edge lines and 4 dark dots. Always check the preview; switch to Manual if it picked the wrong thing.
- **Shear and von Mises maps** assume square pixels. This matches the round dots in the images.
- **Specimen break.** When the dots are lost for 25 frames in a row (configurable), tracking stops at the first lost frame.
