"""
Regression tests for defects reported in the SoftwareX review of v0.1.1:
no-return points under a translated scanner pose, E57 invalid-state flags,
LAS instance ids above 255, and version strings drifting apart.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import laspy
import numpy as np
import pytest

from core.projection import real_point_mask
from fileio.e57_loader import ScanData
from fileio.exporters import export_to_las
from test_exporters import _make_flat_node

CLI_ROOT = Path(__file__).resolve().parents[1]


def _write_grid_e57(path, translation=None, invalid_state=None):
    """4x8 grid on a 5 m sphere; cell (0, 0) is a no-return placeholder at the scanner origin."""
    import pye57

    rows, cols = 4, 8
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    r, c = r.ravel(), c.ravel()
    el = np.radians(-60.0 + r * 40.0)
    az = np.radians(c * 45.0)
    x, y, z = 5 * np.cos(el) * np.cos(az), 5 * np.cos(el) * np.sin(az), 5 * np.sin(el)
    x[0] = y[0] = z[0] = 0.0
    data = {"cartesianX": x, "cartesianY": y, "cartesianZ": z,
            "rowIndex": r.astype(np.int32), "columnIndex": c.astype(np.int32)}
    if invalid_state is not None:
        data["cartesianInvalidState"] = invalid_state.astype(np.int8)
    e57 = pye57.E57(str(path), mode="w")
    try:
        e57.write_scan_raw(data, name="grid",
                           translation=None if translation is None else np.asarray(translation, dtype=float))
    finally:
        e57.close()


@pytest.mark.parametrize("translation", [None, [100.0, 0.0, 0.0], [-250.0, 80.0, 12.0]])
def test_no_return_point_is_invalid_regardless_of_scanner_pose(tmp_path, translation):
    path = tmp_path / "grid.e57"
    _write_grid_e57(path, translation=translation)
    node = ScanData(path, decimation_step=1).load()

    valid = real_point_mask(node)
    assert node.point_count == 32
    assert not valid[0]
    assert valid[1:].all()


def test_e57_invalid_state_cells_are_dropped_at_load(tmp_path):
    invalid = np.zeros(32, dtype=np.int8)
    invalid[[3, 17]] = 2  # E57: 2 = "no valid coordinates"
    path = tmp_path / "grid.e57"
    _write_grid_e57(path, invalid_state=invalid)
    node = ScanData(path, decimation_step=1).load()

    assert node.point_count == 30


def test_las_export_keeps_instance_ids_above_255(tmp_path):
    n_instances = 270
    node = _make_flat_node(n_instances * 2)
    node.point_classes = np.repeat(np.arange(1, n_instances + 1), 2).astype(np.uint32)
    node.class_mapping = {i: f"object_{i:04d}" for i in range(n_instances + 1)}

    out_path = tmp_path / "instances.las"
    export_to_las(node, str(out_path))

    read_back = laspy.read(str(out_path))
    ids = np.asarray(read_back.instance_id)
    assert np.array_equal(ids, node.point_classes)
    assert len(np.unique(ids)) == n_instances
    assert np.asarray(read_back.classification).max() == 255


def test_version_strings_match():
    def toml_version(p):
        with open(p, "rb") as f:
            return tomllib.load(f)["project"]["version"]

    import cli
    version = toml_version(CLI_ROOT / "pyproject.toml")
    assert cli.__version__ == version
    assert toml_version(CLI_ROOT.parent / "pcseg-gui" / "pyproject.toml") == version
    gui_main = (CLI_ROOT.parent / "pcseg-gui" / "main.py").read_text(encoding="utf-8")
    assert f'__version__ = "{version}"' in gui_main
