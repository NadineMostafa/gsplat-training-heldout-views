"""Load calibrated frames from the staged COLMAP reconstruction."""

from math import isfinite
from pathlib import Path

import numpy as np
import pycolmap

from src.cameras import Frame


def read_frames(model_dir: Path) -> dict[str, Frame]:
    return registered_frames(pycolmap.Reconstruction(str(model_dir)))


def registered_frames(reconstruction: pycolmap.Reconstruction) -> dict[str, Frame]:
    frames = {}
    for image_id in reconstruction.reg_image_ids():
        image = reconstruction.images[image_id]
        if Path(image.name).name != image.name or image.name in frames:
            raise ValueError(f"Expected a unique image basename: {image.name}")
        camera = reconstruction.cameras[image.camera_id]
        if camera.model.name not in {"PINHOLE", "SIMPLE_PINHOLE"}:
            raise ValueError(f"Expected undistorted pinhole calibration: {image.name}")
        pose = image.cam_from_world().matrix()
        if (
            min(camera.width, camera.height) <= 0
            or min(camera.focal_length_x, camera.focal_length_y) <= 0
            or not all(map(isfinite, camera.params))
            or not all(map(isfinite, pose.flat))
        ):
            raise ValueError(f"Invalid camera or pose: {image.name}")
        world_to_camera = np.eye(4, dtype=np.float32)
        world_to_camera[:3] = pose
        intrinsics = np.array(
            [
                [camera.focal_length_x, 0, camera.principal_point_x],
                [0, camera.focal_length_y, camera.principal_point_y],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
        frames[image.name] = Frame(camera.width, camera.height, intrinsics, world_to_camera)

    if not frames or not reconstruction.points3D:
        raise ValueError("No registered frames or sparse points in the COLMAP model")
    return frames
