"""Calibrated frame data and camera geometry."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    width: int
    height: int
    intrinsics: np.ndarray
    world_to_camera: np.ndarray


def camera_center(frame: Frame) -> np.ndarray:
    pose = frame.world_to_camera.astype(np.float64)
    return -(pose[:3, :3].T @ pose[:3, 3])


def rotation_distance_degrees(first: Frame, second: Frame) -> float:
    a = first.world_to_camera[:3, :3].astype(np.float64)
    b = second.world_to_camera[:3, :3].astype(np.float64)
    relative = a @ b.T
    skew = relative - relative.T
    sine = 0.5 * np.linalg.norm([skew[2, 1], skew[0, 2], skew[1, 0]])
    cosine = 0.5 * (np.trace(relative) - 1)
    return float(np.degrees(np.arctan2(sine, cosine)))

