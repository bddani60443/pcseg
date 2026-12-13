"""benchmarks/merge_eval.py's per-window classification on hand-made label grids."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "pcseg_benchmark_merge_eval", Path(__file__).parents[1] / "benchmarks" / "merge_eval.py")
merge_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(merge_eval)


def test_windows_are_classified_correct_duplicated_absorbed_missed_and_fused():
    gt = np.zeros((40, 100), dtype=np.int32)
    gt[0:10, 0:10] = 1     # one object                 -> correct
    gt[0:10, 20:30] = 2    # two halves                 -> duplicated
    gt[0:10, 40:50] = 3    # part of a big facade       -> absorbed
    gt[0:10, 60:70] = 4    # nothing                    -> missed
    gt[20:30, 0:10] = 5    # one object over 5 and 6    -> both fused
    gt[20:30, 12:22] = 6

    pred = np.zeros_like(gt)
    pred[0:10, 0:10] = 1
    pred[0:10, 20:25] = 2
    pred[0:10, 25:30] = 3
    pred[0:20, 35:58] = 4  # facade, mostly outside window 3
    pred[20:30, 0:22] = 5

    r = merge_eval.score(gt, pred, np.ones_like(gt, dtype=bool))

    assert r["windows"] == 6
    assert r["correct"] == 1
    assert r["duplicated"] == 1
    assert r["absorbed"] == 1
    assert r["missed"] == 1
    assert r["fused"] == 2
    assert r["fused_objects"] == 1
