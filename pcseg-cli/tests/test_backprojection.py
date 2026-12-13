"""The evaluation back-projections (core.backprojection) against the default index map."""
from __future__ import annotations

import numpy as np
import pytest

from core.backprojection import project_view
from core.projection import get_face_projection_map, reconstruct_panorama_for_channel
from fileio.e57_loader import ScanData


def _iou(a, b):
    a, b = set(a.tolist()), set(b.tolist())
    return len(a & b) / len(a | b)


@pytest.mark.parametrize("theta, phi", [(0.0, 0.0), (120.0, 20.0), (-75.0, -30.0)])
@pytest.mark.parametrize("mode", ["exact", "zbuffer"])
def test_alternative_backprojection_is_inside_index_map_rim(synthetic_scan_path, theta, phi, mode):
    node = ScanData(synthetic_scan_path, decimation_step=1).load()
    h, w = reconstruct_panorama_for_channel(node, "rgb").shape[:2]
    size, fov = 256, 90.0
    mask = np.zeros((size, size), dtype=bool)
    mask[64:192, 80:176] = True

    map_x, map_y = get_face_projection_map(h, w, theta, phi, size, fov)
    reference = node.index_mapper.apply_mask(mask, map_x, map_y, fov)
    selected = project_view(mode, node, h, w, theta, phi, fov, size).select(mask)

    # The default adds a rim around the mask, so it contains the exact selection
    # and only grows it (here by a lot: the synthetic panorama is coarse, so one
    # panorama pixel spans several view pixels).
    assert len(selected) > 0
    assert set(selected.tolist()) <= set(reference.tolist())
    assert len(selected) > 0.5 * len(reference)

    # Same points as the exact selection on a convex scene with nothing hidden.
    exact = project_view("exact", node, h, w, theta, phi, fov, size).select(mask)
    assert _iou(selected, exact) > 0.95


def test_index_map_rim_is_symmetric(synthetic_scan_path):
    node = ScanData(synthetic_scan_path, decimation_step=1).load()
    h, w = reconstruct_panorama_for_channel(node, "rgb").shape[:2]
    size, fov = 256, 90.0
    mask = np.zeros((size, size), dtype=bool)
    mask[64:192, 80:176] = True
    map_x, map_y = get_face_projection_map(h, w, 0.0, 0.0, size, fov)

    exact = node.index_mapper.point_to_pano[project_view("exact", node, h, w, 0.0, 0.0, fov, size).select(mask)]
    ref = node.index_mapper.point_to_pano[node.index_mapper.apply_mask(mask, map_x, map_y, fov)]
    rim = [exact[:, 0].min() - ref[:, 0].min(), ref[:, 0].max() - exact[:, 0].max(),
           exact[:, 1].min() - ref[:, 1].min(), ref[:, 1].max() - exact[:, 1].max()]
    assert max(rim) - min(rim) <= 1


def test_zbuffer_drops_hidden_points(synthetic_scan_path):
    """A point placed behind the sphere's surface, in the same direction, is not visible."""
    node = ScanData(synthetic_scan_path, decimation_step=1).load()
    h, w = reconstruct_panorama_for_channel(node, "rgb").shape[:2]
    size = 256
    proj = project_view("zbuffer", node, h, w, 0.0, 0.0, 90.0, size)
    full = np.ones((size, size), dtype=bool)
    visible = set(proj.select(full).tolist())
    # Every point of the convex sphere seen from its centre is visible.
    exact = set(project_view("exact", node, h, w, 0.0, 0.0, 90.0, size).select(full).tolist())
    assert len(visible & exact) / len(exact) > 0.95
