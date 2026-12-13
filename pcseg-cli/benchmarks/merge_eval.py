# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Baranyai Dániel
"""
Instance-level check of auto-segment's multi-view merging, on hand-annotated
windows: every window of the scan is boxed on its panorama (one id per
window; a window cut by the panorama seam gets two boxes with the same id),
then auto-segment is run with its merge rules switched on one by one, and
every window is classified by the objects that cover it:

- correct:    exactly one object lies (mostly) inside the window
- duplicated: two or more objects lie inside it - fragments left unmerged
- fused:      none does, because one object spans this and other windows -
              distinct objects merged into one ("fused objects" counts those)
- absorbed:   none does, but most of the window belongs to a larger object
- missed:     neither

    python benchmarks/merge_eval.py --scan ../examples/outdoor_demo.e57 --decimation 1 \\
        --windows windows_gt.json --work-dir merge_eval/

windows_gt.json is written by the annotation page (one pixel per grid cell of
the panorama exported by `evaluate.py panorama` at the same decimation):
{"width": W, "height": H, "windows": [{"id": 1, "rects": [[x0, y0, x1, y1], ...]}, ...]}
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLI = HERE.parent / "cli.py"

# Merge rules switched on one at a time; thresholds above 1 disable a rule.
CONFIGS = {
    "no merge": ["--merge-iou", "1.01", "--border-merge-overlap", "1.01", "--surface-merge-distance", "0"],
    "IoU": ["--border-merge-overlap", "1.01", "--surface-merge-distance", "0"],
    "IoU + border overlap": ["--surface-merge-distance", "0"],
    "all rules (default)": [],
    "all rules, no view gating": ["--no-view-gating"],
}

MIN_POINTS = 20          # ignore slivers smaller than this inside a window
INSIDE = 0.5             # an object "lies inside" a window if this share of its points does
ABSORBED = 0.5           # ... a window is absorbed if one larger object holds this share of it
FUSED_COVER = 0.3        # a fused object covers at least this share of each of 2+ windows


def window_grid(windows_json: Path, shape: tuple[int, int]) -> np.ndarray:
    spec = json.loads(windows_json.read_text(encoding="utf-8"))
    if (spec["height"], spec["width"]) != shape:
        raise ValueError(f"Annotation is {spec['height']}x{spec['width']}, panorama is {shape[0]}x{shape[1]}.")
    grid = np.zeros(shape, dtype=np.int32)
    for w in spec["windows"]:
        for x0, y0, x1, y1 in w["rects"]:
            grid[y0:y1 + 1, x0:x1 + 1] = w["id"]
    return grid


def score(gt: np.ndarray, pred: np.ndarray, valid: np.ndarray) -> dict:
    gt, pred = gt[valid], pred[valid]
    windows = np.unique(gt[gt > 0])
    obj_size = np.bincount(pred, minlength=pred.max() + 1)
    in_windows = np.bincount(pred[gt > 0], minlength=len(obj_size))

    overlaps = {}  # window -> (object ids, points shared, window size)
    cover = {}     # object -> number of windows it covers >= FUSED_COVER
    for w in windows:
        sel = gt == w
        ids, inter = np.unique(pred[sel], return_counts=True)
        keep = ids > 0
        overlaps[w] = (ids[keep], inter[keep], int(sel.sum()))
        for i in ids[keep][inter[keep] >= FUSED_COVER * sel.sum()]:
            cover[i] = cover.get(i, 0) + 1
    fused = {i for i, n in cover.items() if n >= 2 and in_windows[i] >= INSIDE * obj_size[i]}

    counts = {"correct": 0, "duplicated": 0, "fused": 0, "absorbed": 0, "missed": 0}
    for w, (ids, inter, size) in overlaps.items():
        inside = (inter >= MIN_POINTS) & (inter >= INSIDE * obj_size[ids])
        if inside.sum() == 1:
            counts["correct"] += 1
        elif inside.sum() > 1:
            counts["duplicated"] += 1
        elif any(i in fused for i in ids[inter >= FUSED_COVER * size]):
            counts["fused"] += 1
        elif len(ids) and inter.max() >= ABSORBED * size:
            counts["absorbed"] += 1
        else:
            counts["missed"] += 1
    return {"objects": int((obj_size[1:] > 0).sum()), "windows": int(len(windows)), **counts,
            "fused_objects": len(fused)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", type=Path, required=True)
    p.add_argument("--decimation", type=int, default=1)
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    args = p.parse_args()

    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(CLI.parent))
    from evaluate import predicted_label_grid
    from core.projection import real_point_mask
    from fileio.e57_loader import ScanData

    args.work_dir.mkdir(parents=True, exist_ok=True)
    node = ScanData(args.scan, decimation_step=args.decimation).load()
    shape = (node.index_mapper.h, node.index_mapper.w)
    pano_map = node.index_mapper.pano_map
    valid = pano_map >= 0
    valid[valid] = real_point_mask(node)[pano_map[valid]]
    gt = window_grid(args.windows, shape)

    results = {}
    for name, extra in CONFIGS.items():
        pred_path = args.work_dir / (name.replace(" ", "_").replace(",", "").replace("+", "plus") + ".e57")
        if not pred_path.exists():
            with open(pred_path.with_suffix(".log"), "w") as log:
                subprocess.run([sys.executable, str(CLI), "auto-segment", "--input", str(args.scan),
                                "--decimation", str(args.decimation), "--auto-coverage", *extra,
                                "--out", str(pred_path)], stdout=log, stderr=subprocess.STDOUT,
                               cwd=CLI.parent, check=True)
        pred, _ = predicted_label_grid(str(pred_path), args.decimation, shape)
        results[name] = score(gt, pred, valid)

    (args.work_dir / "merge_eval.json").write_text(json.dumps(results, indent=2))
    cols = ["objects", "windows", "correct", "duplicated", "fused", "absorbed", "missed", "fused_objects"]
    print(f"{'configuration':<28}" + "".join(f"{c:>14}" for c in cols))
    for name, r in results.items():
        print(f"{name:<28}" + "".join(f"{r[c]:>14}" for c in cols))


if __name__ == "__main__":
    main()
