# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Baranyai Dániel
"""
Rohbau3D station (.npy arrays) -> structured E57 + ground-truth label image.

Rohbau3D (https://doi.org/10.60776/ZWJFI4) ships each station as flat arrays
(coord.npy, color.npy, intensity.npy, class.npy) without grid indices. The
points are, however, stored in the scanner's own raster order: one vertical
scan line after another, each running from the top down, with the no-return
points left out. This script recovers the grid from that order - column =
scan line, row = elevation step within the line - so every point keeps its
own cell: no binning, no depth test, no points dropped.

    python benchmarks/rohbau3d_to_e57.py path/to/site_03/scene_03008 out_dir/ [--gt-decimation 2]

Writes out_dir/<scene>.e57, <scene>_gt.png (one pixel per grid cell at
--gt-decimation, in the frame of `evaluate.py`; 0 = none of the evaluated
classes) and <scene>_gt_classes.json, ready for:

    pcseg run --input out_dir/<scene>.e57 --decimation 2 --prompt "ceiling, floor, wall, column" ... --out result.e57
    python benchmarks/evaluate.py score --scan out_dir/<scene>.e57 --decimation 2 \\
        --ground-truth out_dir/<scene>_gt.png --gt-classes out_dir/<scene>_gt_classes.json --prediction result.e57
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pye57

# Rohbau3D class numbers (class.npy) -> evaluated class. Registry: 0 None, 1 Ceiling,
# 2 Slanted Ceiling, 3 Ceiling Cutout, 4 Floor, 5 Wall, 6 Drywall, 7 Wall Cutout,
# 8 Parapet, 9 Beam, 10 Column, 11 Staircase, 12 Window Cutout, 13 Window,
# 14 Door Rough Opening, 15 Facade Element, 16 Elevator Doors, 17 TGA.
DEFAULT_CLASSES = {
    "ceiling": [1, 2, 3],
    "floor": [4],
    "wall": [5, 6, 7],
    "column": [10],
}

LINE_BREAK_DEG = 20.0  # elevation jump that starts a new scan line


def recover_grid(coord: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """(row, column) of every point from the raster order; rows count up from the lowest elevation."""
    rng = np.linalg.norm(coord, axis=1)
    el = np.arcsin(np.clip(coord[:, 2] / np.maximum(rng, 1e-12), -1.0, 1.0))

    starts = np.r_[0, np.flatnonzero(np.diff(el) > np.radians(LINE_BREAK_DEG)) + 1]
    line = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(el)]))

    # Elevation step and top row from the complete (longest) lines.
    lengths = np.diff(np.r_[starts, len(el)])
    full = np.flatnonzero(lengths == lengths.max())
    steps = np.concatenate([np.diff(el[starts[i]:starts[i] + lengths[i]]) for i in full[:200]])
    d_el = -float(np.median(steps))
    el_top = float(np.median(el[starts[full]]))

    # Row counted down from the top: a line's first point from its elevation, every
    # later one from the previous point's row plus the (rounded, at least one) number
    # of steps in between - so dropped points leave gaps but two points never share a cell.
    step = np.maximum(np.rint(-np.diff(el) / d_el), 1).astype(np.int64)
    step = np.r_[0, step]
    step[starts] = np.rint((el_top - el[starts]) / d_el).astype(np.int64)
    k = np.cumsum(step)
    k -= np.repeat(np.r_[0, k[starts[1:] - 1]], np.diff(np.r_[starts, len(el)]))
    k -= min(k.min(), 0)
    row = k.max() - k

    # Columns follow the line order; flip them if needed so that azimuth decreases to
    # the right, i.e. the panorama reads like a photo taken from the scanner.
    az_mid = np.unwrap(np.arctan2(coord[starts, 1], coord[starts, 0]))
    col = line if az_mid[-1] < az_mid[0] else (line.max() - line)

    flat = row * (col.max() + 1) + col
    stats = {
        "points": int(len(coord)),
        "rows": int(row.max() + 1),
        "columns": int(col.max() + 1),
        "elevation_step_deg": float(np.degrees(d_el)),
        "duplicate_cells": int(len(flat) - len(np.unique(flat))),
    }
    return row.astype(np.int32), col.astype(np.int32), stats


def convert(scene_dir: Path, out_dir: Path, gt_decimation: int = 1, classes: dict | None = None) -> dict:
    classes = classes or DEFAULT_CLASSES
    coord = np.load(scene_dir / "coord.npy").astype(np.float64)
    row, col, stats = recover_grid(coord)

    data = {"cartesianX": coord[:, 0], "cartesianY": coord[:, 1], "cartesianZ": coord[:, 2],
            "rowIndex": row, "columnIndex": col}
    if (scene_dir / "color.npy").exists():
        color = np.load(scene_dir / "color.npy")
        data.update(colorRed=color[:, 0].astype(np.uint8), colorGreen=color[:, 1].astype(np.uint8),
                    colorBlue=color[:, 2].astype(np.uint8))
    if (scene_dir / "intensity.npy").exists():
        data["intensity"] = np.load(scene_dir / "intensity.npy").astype(np.float64).ravel()

    out_dir.mkdir(parents=True, exist_ok=True)
    name = scene_dir.name
    e57 = pye57.E57(str(out_dir / f"{name}.e57"), mode="w")
    try:
        e57.write_scan_raw(data, name=name)
    finally:
        e57.close()

    # Ground truth in evaluate.py's frame: the decimated grid, rows flipped (raw row 0 = bottom).
    source = np.load(scene_dir / "class.npy").ravel()
    label = np.zeros(len(source), dtype=np.uint8)
    for class_id, (class_name, numbers) in enumerate(classes.items(), start=1):
        label[np.isin(source, numbers)] = class_id
    d = gt_decimation
    h, w = row.max() // d + 1, col.max() // d + 1
    keep = (row % d == 0) & (col % d == 0)
    gt = np.zeros((h, w), dtype=np.uint8)
    gt[(h - 1) - row[keep] // d, col[keep] // d] = label[keep]
    cv2.imwrite(str(out_dir / f"{name}_gt.png"), gt)
    (out_dir / f"{name}_gt_classes.json").write_text(
        json.dumps({str(i): n for i, n in enumerate(classes, start=1)}, indent=2), encoding="utf-8")

    stats["gt_points"] = {n: int((label == i).sum()) for i, n in enumerate(classes, start=1)}
    stats["none_points"] = int((label == 0).sum())
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--gt-decimation", type=int, default=1,
                   help="Write the label image for this pcseg --decimation (default: 1).")
    p.add_argument("--classes", type=Path,
                   help='JSON {"class name": [Rohbau3D class numbers], ...} (default: ceiling, floor, wall, column).')
    args = p.parse_args()
    classes = json.loads(args.classes.read_text(encoding="utf-8")) if args.classes else None
    print(json.dumps(convert(args.scene_dir, args.out_dir, args.gt_decimation, classes), indent=2))


if __name__ == "__main__":
    main()
