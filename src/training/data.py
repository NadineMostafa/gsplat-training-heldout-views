"""Select calibrated views by manifest and load RGB only for training views."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image

from src.cameras import Frame
from src.datasets.colmap import registered_frames
from src.datasets.splits import read_split


@dataclass(frozen=True)
class SparseDepth:
    pixels: np.ndarray
    depths: np.ndarray


class TrainingData:
    def __init__(self, scene: Path, manifest: Path) -> None:
        reconstruction = pycolmap.Reconstruction(str(scene / "sparse" / "0"))
        frames = registered_frames(reconstruction)
        split = read_split(manifest, frames)

        self.images = scene / "images"
        self.train = {name: frames[name] for name in split["train"]}
        self.test = {name: frames[name] for name in split["test"]}
        self._reconstruction = reconstruction
        self._image_ids = {
            reconstruction.images[image_id].name: image_id
            for image_id in reconstruction.reg_image_ids()
        }
        for name, frame in frames.items():
            if not (self.images / name).is_file():
                raise ValueError(f"Missing calibrated image: {name}")
            if frame.height > 1080:
                raise ValueError(f"{name} requires preprocessing to meet the height limit")
        points = list(reconstruction.points3D.values())
        self.xyz = np.array([point.xyz for point in points], dtype=np.float32)
        self.rgb = np.array([point.color for point in points], dtype=np.float32) / 255
        if len(points) < 4 or not np.isfinite(self.xyz).all():
            raise ValueError("Expected at least four finite COLMAP points")

    def sparse_depth(self, name: str, frame: Frame) -> SparseDepth:
        image = self._reconstruction.images[self._image_ids[name]]
        pixels = []
        depths = []
        axis = frame.world_to_camera[2]
        for observation in image.points2D:
            if not observation.has_point3D():
                continue
            x, y = observation.xy
            if not (0 <= x < frame.width and 0 <= y < frame.height):
                continue
            point = self._reconstruction.points3D[observation.point3D_id]
            depth = point.xyz @ axis[:3] + axis[3]
            if np.isfinite(depth) and depth > 0:
                pixels.append((int(x), int(y)))
                depths.append(depth)
        return SparseDepth(
            np.asarray(pixels, dtype=np.int64).reshape(-1, 2),
            np.asarray(depths, dtype=np.float32),
        )

    def training_image(self, name: str) -> np.ndarray:
        frame: Frame = self.train[name]
        with Image.open(self.images / name) as image:
            if image.mode != "RGB" or image.size != (frame.width, frame.height):
                raise ValueError(f"RGB mode or calibrated dimensions mismatch: {name}")
            return np.array(image)
