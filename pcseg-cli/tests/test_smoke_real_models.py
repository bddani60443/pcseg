"""
Install smoke test with the REAL Grounding DINO and SAM 2 checkpoints: runs
`pcseg run` on the published demo scan (examples/outdoor_demo.e57) at a coarse
decimation and checks that objects are found and exported.

Skipped unless the default checkpoints installed by
scripts/install_segmentation_backends.sh are present, so the ordinary test
suite still needs neither weights nor a GPU. Run it on its own after a fresh
install with:  pytest tests/test_smoke_real_models.py
"""
from __future__ import annotations

import json
from pathlib import Path

import laspy
import numpy as np
import pytest

DEMO_SCAN = Path(__file__).resolve().parents[2] / "examples" / "outdoor_demo.e57"


def _weights_missing() -> str | None:
    try:
        from services import dino_service, sam_service
    except ImportError as e:
        return f"segmentation backends not installed ({e})"
    for path in (dino_service.DEFAULT_CHECKPOINT_PATH, sam_service.DEFAULT_CHECKPOINT_PATH):
        if not Path(path).exists():
            return f"checkpoint not found: {path}"
    if not DEMO_SCAN.exists():
        return f"demo scan not found: {DEMO_SCAN}"
    return None


@pytest.mark.skipif(_weights_missing() is not None, reason=str(_weights_missing()))
def test_prompted_run_on_demo_scan_with_real_models(tmp_path):
    from cli import main

    out_las = tmp_path / "result.las"
    code = main(["run", "--input", str(DEMO_SCAN), "--decimation", "4",
                 "--prompt", "window, building", "--auto-coverage",
                 "--out", str(out_las), "--out", str(tmp_path / "preview.png")])

    assert code == 0
    las = laspy.read(str(out_las))
    classes = json.loads(out_las.with_name("result_classes.json").read_text())
    found = {classes[str(c)] for c in np.unique(np.asarray(las.classification)) if c > 0}
    assert found == {"window", "building"}
    assert len(las.points) > 10_000
    assert (tmp_path / "preview.png").stat().st_size > 0
