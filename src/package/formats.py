"""Shared data schemas for geometry packages."""

from pathlib import Path

import numpy as np
from plyfile import PlyData

from src.cameras import Frame


PLY_FIELDS = (
    "x", "y", "z", "nx", "ny", "nz",
    *(f"f_dc_{i}" for i in range(3)),
    *(f"f_rest_{i}" for i in range(45)),
    "opacity",
    *(f"scale_{i}" for i in range(3)),
    *(f"rot_{i}" for i in range(4)),
)


def read_depth(path: Path, frame: Frame) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if "depth" not in archive:
            raise ValueError(f"Missing depth array in {path}")
        depth = archive["depth"]
    if depth.dtype != np.float32 or depth.shape != (frame.height, frame.width):
        raise ValueError(f"Expected calibrated float32 depth in {path}")
    if np.isinf(depth).any() or (depth <= 0).any():
        raise ValueError(f"Expected positive depth or NaN in {path}")
    return depth

def read_gaussians(path: Path) -> np.ndarray:
    ply = PlyData.read(str(path))
    if [element.name for element in ply.elements] != ["vertex"]:
        raise ValueError(f"{path}: expected one vertex element")
    vertices = ply["vertex"].data
    if not len(vertices) or vertices.dtype.names != PLY_FIELDS:
        raise ValueError(f"{path}: expected nonempty vertices with the ordered INRIA fields")
    for field in PLY_FIELDS:
        values = vertices[field]
        if values.dtype.kind != "f" or values.dtype.itemsize != 4 or not np.isfinite(values).all():
            raise ValueError(f"{path}: {field} must contain finite float32 values")
    if np.logical_and.reduce([vertices[f"rot_{i}"] == 0 for i in range(4)]).any():
        raise ValueError(f"{path}: found an all-zero quaternion")
    return vertices

