"""Project and back-project calibrated pixels and test depth agreement."""

from dataclasses import dataclass

import torch

from src.cameras import Frame

DEPTH_TOLERANCE = 0.01


@dataclass(frozen=True)
class Projection:
    rotation: torch.Tensor
    translation: torch.Tensor
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_frame(cls, frame: Frame, device: torch.device) -> "Projection":
        pose = torch.as_tensor(frame.world_to_camera, device=device)
        k = frame.intrinsics
        return cls(
            pose[:3, :3], pose[:3, 3],
            float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]),
        )

    def project(self, world: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y, z = (world @ self.rotation.T + self.translation).unbind(dim=1)
        return self.fx * (x / z) + self.cx, self.fy * (y / z) + self.cy, z

    def backproject(self, u: torch.Tensor, v: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x = (u - self.cx) / self.fx * z
        y = (v - self.cy) / self.fy * z
        xyz = torch.stack((x, y, z), dim=1)
        return (xyz - self.translation) @ self.rotation


def match_depth(world: torch.Tensor, camera: Projection, depth: torch.Tensor) -> torch.Tensor:
    """Return the indices of points supported by a training depth map."""
    height, width = depth.shape
    u, v, z = camera.project(world)
    inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    indices = inside.nonzero(as_tuple=True)[0]
    # gsplat samples at (column + 0.5, row + 0.5), so floor selects the nearest center.
    sampled = depth[v[indices].long(), u[indices].long()]
    projected = z[indices]
    agrees = torch.isfinite(sampled) & (sampled > 0) & (
        (sampled - projected).abs() <= DEPTH_TOLERANCE * projected
    )
    return indices[agrees]

