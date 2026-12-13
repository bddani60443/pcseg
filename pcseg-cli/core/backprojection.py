"""
Alternative mask back-projections, for evaluating the default one.

The default (`IndexMapper.apply_mask`) maps a view mask onto the panorama and
closes the sampling gaps morphologically, which adds a thin rim of a few
panorama pixels. Two alternatives, selected with `--backprojection`:

- "exact": every scan point is projected into the view through its own
  panorama pixel (the exact inverse of `get_face_projection_map`) and kept if
  its pixel is in the mask. Same grid, no morphology, no rim.
- "zbuffer": a rendering baseline as in LASER-style tools. Points are
  projected into the view from their 3D coordinates alone (the scanner grid is
  not used), splatted one pixel each into a depth buffer, and kept if they are
  in the mask and within `depth_tol` of the nearest depth at their pixel.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from core.projection import _view_rotation, real_point_mask
from core.scan_node import ScanNode

BACKPROJECTION_MODES = ("index", "exact", "zbuffer")


@dataclass
class ViewProjection:
    """Pixel position of the points that land in one view (and, for zbuffer, are visible)."""
    point_indices: NDArray
    px: NDArray
    py: NDArray

    def select(self, mask_2d: NDArray) -> NDArray:
        return np.unique(self.point_indices[mask_2d[self.py, self.px]])


def _directions(lon: NDArray, lat: NDArray) -> NDArray:
    """Unit vectors in the panorama frame, same convention as get_face_projection_map."""
    cos_lat = np.cos(lat)
    return np.stack([cos_lat * np.sin(lon), np.sin(lat), cos_lat * np.cos(lon)], axis=1)


def _to_pixels(vec_pano: NDArray, theta: float, phi: float, fov: float, size: int):
    """Panorama-frame vectors -> (px, py, depth, in_view) for a view; inverse of get_face_projection_map."""
    local = vec_pano @ _view_rotation(theta, phi)
    depth = local[:, 2]
    in_front = depth > 1e-6
    step = np.tan(np.radians(fov) / 2.0)
    safe_depth = np.where(in_front, depth, 1.0)
    x = np.where(in_front, local[:, 0] / safe_depth / step, 2.0)
    y = np.where(in_front, local[:, 1] / safe_depth / step, 2.0)
    px = np.rint((x + 1.0) / 2.0 * (size - 1))
    py = np.rint((1.0 - y) / 2.0 * (size - 1))
    in_view = in_front & (px >= 0) & (px < size) & (py >= 0) & (py < size)
    return px.astype(np.int64), py.astype(np.int64), depth, in_view


def project_exact(node: ScanNode, h: int, w: int, theta: float, phi: float, fov: float,
                  size: int) -> ViewProjection:
    idx = np.flatnonzero((node.index_mapper.point_to_pano[:, 0] >= 0) & real_point_mask(node))
    pano_y, pano_x = node.index_mapper.point_to_pano[idx].T
    lon = (pano_x / w - 0.5) * 2 * np.pi
    lat = (0.5 - pano_y / h) * np.pi
    px, py, _, in_view = _to_pixels(_directions(lon, lat), theta, phi, fov, size)
    return ViewProjection(idx[in_view], px[in_view], py[in_view])


def _geometric_frame(node: ScanNode, h: int, w: int) -> tuple[NDArray, NDArray]:
    """
    Scan points as 3D vectors in the panorama frame, derived from their XYZ
    coordinates only (in the scanner's own frame, i.e. with the E57 pose
    undone). The panorama's azimuth zero and direction differ per scanner, so
    they are fitted once against the grid (a constant offset, and the sign of
    the azimuth); everything after that uses geometry alone.
    Cached on the node.
    """
    cached = getattr(node, "_zbuffer_frame", None)
    if cached is not None and cached[0] == (h, w):
        return cached[1], cached[2]

    idx = np.flatnonzero((node.index_mapper.point_to_pano[:, 0] >= 0) & real_point_mask(node))
    pts = node.points_quantized[idx].astype(np.float64) * node.quant_scale + node.quant_center - node.scanner_origin
    pts = pts @ node.scanner_rotation  # back into the scanner's own frame, where its grid was laid out
    rng = np.linalg.norm(pts, axis=1)
    az = np.arctan2(pts[:, 1], pts[:, 0])
    el = np.arcsin(np.clip(pts[:, 2] / rng, -1.0, 1.0))

    pano_y, pano_x = node.index_mapper.point_to_pano[idx].T
    lon_grid = (pano_x / w - 0.5) * 2 * np.pi
    lat_grid = (0.5 - pano_y / h) * np.pi

    best = None
    for sign in (1.0, -1.0):
        d = np.angle(np.exp(1j * (lon_grid - sign * az)))
        offset = np.angle(np.mean(np.exp(1j * d)))
        resid = np.median(np.abs(np.angle(np.exp(1j * (d - offset)))))
        if best is None or resid < best[2]:
            best = (sign, offset, resid)
    sign, offset, resid = best
    lat_offset = float(np.median(lat_grid - el))
    logging.info(f"zbuffer frame: azimuth sign {sign:+.0f}, offset {np.degrees(offset):.2f} deg, "
                 f"elevation offset {np.degrees(lat_offset):.2f} deg, median residual "
                 f"{np.degrees(resid):.3f} deg")

    vec = _directions(sign * az + offset, el + lat_offset) * rng[:, None]
    node._zbuffer_frame = ((h, w), idx, vec)
    return idx, vec


def project_zbuffer(node: ScanNode, h: int, w: int, theta: float, phi: float, fov: float,
                    size: int, depth_tol: float = 0.05, depth_tol_rel: float = 0.01) -> ViewProjection:
    idx, vec = _geometric_frame(node, h, w)
    px, py, depth, in_view = _to_pixels(vec, theta, phi, fov, size)
    idx, px, py, depth = idx[in_view], px[in_view], py[in_view], depth[in_view]

    flat = py * size + px
    zbuf = np.full(size * size, np.inf)
    np.minimum.at(zbuf, flat, depth)
    visible = depth <= zbuf[flat] + depth_tol + depth_tol_rel * zbuf[flat]
    return ViewProjection(idx[visible], px[visible], py[visible])


def project_view(mode: str, node: ScanNode, h: int, w: int, theta: float, phi: float, fov: float,
                 size: int) -> ViewProjection:
    if mode == "exact":
        return project_exact(node, h, w, theta, phi, fov, size)
    if mode == "zbuffer":
        return project_zbuffer(node, h, w, theta, phi, fov, size)
    raise ValueError(f"unknown back-projection mode: {mode}")
