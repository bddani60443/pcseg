# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Baranyai Dániel
"""
Accuracy of `pcseg run` on a random sample of Rohbau3D stations, fixed in
advance by a seed (the stations are listed in sorted order, then sampled).

For every sampled station: convert it (rohbau3d_to_e57.py), run pcseg once
per --backprojection mode, score with evaluate.py, and append one row per
station, mode and class to <work-dir>/per_station.csv. Already scored
station/mode pairs are skipped, so the run can be resumed. A summary (mean
and standard deviation over stations) goes to <work-dir>/summary.json.

    python benchmarks/rohbau3d_eval.py --root path/to/rohbau3d --work-dir /tmp/r3d_eval
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLI = HERE.parent / "cli.py"

# The settings of the article's outdoor example (Section 3.1), not tuned on Rohbau3D,
# plus the vote rule for labels that compete for the same surfaces.
PCSEG_ARGS = ["--prompt", "ceiling, floor, wall, column", "--auto-coverage",
              "--dino-box-threshold", "0.35", "--dino-text-threshold", "0.35",
              "--sam-score-threshold", "0.90", "--overlap-rule", "vote"]


def sample_stations(root: Path, n: int, seed: int) -> list[Path]:
    stations = sorted(p.parent for p in root.glob("site_*/scene_*/coord.npy") if (p.parent / "class.npy").exists())
    return sorted(random.Random(seed).sample(stations, n))


def run_station(station: Path, work: Path, decimation: int, modes: list[str]) -> list[dict]:
    from evaluate import score
    from rohbau3d_to_e57 import convert

    name = station.name
    out = work / name
    rows = []
    todo = [m for m in modes if not (out / f"scores_{m}.json").exists()]
    if todo:
        out.mkdir(parents=True, exist_ok=True)
        stats = convert(station, out, gt_decimation=decimation)
        (out / "conversion.json").write_text(json.dumps(stats, indent=2))
        for mode in todo:
            pred = out / f"pred_{mode}.e57"
            t0 = time.time()
            with open(out / f"run_{mode}.log", "w") as log:
                code = subprocess.run([sys.executable, str(CLI), "run", "--input", str(out / f"{name}.e57"),
                                       "--decimation", str(decimation), *PCSEG_ARGS, "--backprojection", mode,
                                       "--out", str(pred)], stdout=log, stderr=subprocess.STDOUT,
                                      cwd=CLI.parent).returncode
            seconds = time.time() - t0
            if code != 0 or not pred.exists():
                scores = {"error": f"pcseg exited with {code}"}
            else:
                scores = score(str(out / f"{name}.e57"), decimation, str(out / f"{name}_gt.png"),
                               str(out / f"{name}_gt_classes.json"), str(pred))
                pred.unlink()
            scores["seconds"] = seconds
            (out / f"scores_{mode}.json").write_text(json.dumps(scores, indent=2))
        (out / f"{name}.e57").unlink(missing_ok=True)

    for mode in modes:
        scores = json.loads((out / f"scores_{mode}.json").read_text())
        for cls, s in scores.items():
            if isinstance(s, dict):
                rows.append({"station": name, "mode": mode, "class": cls, **s})
    return rows


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for mode in sorted({r["mode"] for r in rows}):
        by_class = {}
        per_station_miou = {}
        for r in rows:
            if r["mode"] != mode or r["class"] == "none":
                continue
            by_class.setdefault(r["class"], []).append(r["iou"])
            per_station_miou.setdefault(r["station"], []).append(r["iou"])
        miou = [np.nanmean(v) for v in per_station_miou.values()]
        none = {r["station"]: r for r in rows if r["mode"] == mode and r["class"] == "none"}
        total = {}
        for r in rows:
            if r["mode"] == mode:
                total[r["station"]] = total.get(r["station"], 0) + r["gt_points"]
        summary[mode] = {
            "stations": len(miou),
            "miou_mean": float(np.mean(miou)), "miou_std": float(np.std(miou)),
            "miou_median": float(np.median(miou)),
            "iou_per_class": {c: {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))}
                              for c, v in by_class.items()},
            # Share of evaluated points in no class, and the fraction of those given a class.
            "none_share_mean": float(np.mean([r["gt_points"] / total[s] for s, r in none.items()])),
            "none_false_positive_rate_mean": float(np.mean(
                [r["predicted_points"] / max(r["gt_points"], 1) for r in none.values()])),
        }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="Extracted Rohbau3D tree (site_XX/scene_XXXXX/*.npy).")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--decimation", type=int, default=2)
    p.add_argument("--modes", nargs="+", default=["index", "exact", "zbuffer"],
                   choices=["index", "exact", "zbuffer"])
    args = p.parse_args()

    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(CLI.parent))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    stations = sample_stations(args.root, args.n, args.seed)
    (args.work_dir / "stations.txt").write_text("\n".join(str(s.relative_to(args.root)) for s in stations) + "\n")

    rows = []
    for i, station in enumerate(stations, 1):
        print(f"[{i}/{len(stations)}] {station.name}", flush=True)
        try:
            rows.extend(run_station(station, args.work_dir, args.decimation, args.modes))
        except Exception as e:  # a corrupt station is reported, not replaced
            print(f"  failed: {e!r}", flush=True)
            (args.work_dir / "failed.txt").open("a").write(f"{station.name}\t{e!r}\n")

    with open(args.work_dir / "per_station.csv", "w", newline="") as f:
        fields = ["station", "mode", "class", "iou", "precision", "recall", "gt_points", "predicted_points"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    (args.work_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
