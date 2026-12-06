"""Project a sparse COLMAP cloud into held-out cameras for inspection."""

from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image

from src.cameras import Frame
from src.datasets.colmap import registered_frames


def project_points(frame: Frame, xyz: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    rotation = frame.world_to_camera[:3, :3]
    translation = frame.world_to_camera[:3, 3]
    camera_xyz = xyz @ rotation.T + translation
    front = np.isfinite(camera_xyz).all(axis=1) & (camera_xyz[:, 2] > 0)
    homogeneous = camera_xyz[front] @ frame.intrinsics.T
    xy = np.rint(homogeneous[:, :2] / homogeneous[:, 2, None])
    x, y = xy.T
    inside = (x >= 0) & (x < frame.width) & (y >= 0) & (y < frame.height)
    x, y = x[inside].astype(np.int64), y[inside].astype(np.int64)
    z, colors = homogeneous[inside, 2], rgb[front][inside]

    canvas = np.full((frame.height, frame.width, 3), 20, dtype=np.uint8)
    # Draw each point as a small cross. Keep only the closest sample at shared pixels.
    offsets = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    draw_x = x[:, None] + offsets[:, 0]
    draw_y = y[:, None] + offsets[:, 1]
    valid = (draw_x >= 0) & (draw_x < frame.width) & (draw_y >= 0) & (draw_y < frame.height)
    point_indices = valid.nonzero()[0]
    pixels = (draw_y * frame.width + draw_x)[valid]
    order = np.lexsort((z[point_indices], pixels))
    unique_pixels, first = np.unique(pixels[order], return_index=True)
    canvas.reshape(-1, 3)[unique_pixels] = colors[point_indices[order[first]]]
    return canvas


def render_sparse_views(model_dir: Path, test: list[str], output: Path) -> None:
    model = pycolmap.Reconstruction(str(model_dir))
    frames = registered_frames(model)
    points = list(model.points3D.values())
    xyz = np.asarray([point.xyz for point in points])
    rgb = np.asarray([point.color for point in points], dtype=np.uint8)
    output.mkdir(parents=True, exist_ok=True)
    for name in test:
        pixels = project_points(frames[name], xyz, rgb)
        Image.fromarray(pixels).save(output / f"{Path(name).stem}.png")
