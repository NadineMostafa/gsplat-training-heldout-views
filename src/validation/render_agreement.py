"""Compare the checkpoint and INRIA export with the same calibrated cameras."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from src.package.formats import read_gaussians
from src.validation.package import GeometryPackage

from src.cameras import Frame, camera_center
from src.provenance import sha256
from src.training.checkpoints import load_completed_run


INRIA_NEAR_PLANE = 0.2  # Fixed near culling in the original diff-gaussian-rasterization.


def inria_settings(frame: Frame, device: torch.device):
    from diff_gaussian_rasterization import GaussianRasterizationSettings

    width, height = frame.width, frame.height
    fx, fy = float(frame.intrinsics[0, 0]), float(frame.intrinsics[1, 1])
    cx, cy = float(frame.intrinsics[0, 2]), float(frame.intrinsics[1, 2])
    view = torch.as_tensor(frame.world_to_camera, device=device)
    projection = torch.zeros((4, 4), device=device, dtype=view.dtype)
    projection[0, 0] = 2 * fx / width
    projection[1, 1] = 2 * fy / height
    projection[0, 2] = 2 * cx / width - 1
    projection[1, 2] = 2 * cy / height - 1
    far = 1e10  # Matches gsplat's default far plane.
    projection[2, 2] = far / (far - INRIA_NEAR_PLANE)
    projection[2, 3] = -far * INRIA_NEAR_PLANE / (far - INRIA_NEAR_PLANE)
    projection[3, 2] = 1
    return GaussianRasterizationSettings(
        image_height=height, image_width=width, tanfovx=width / (2 * fx), tanfovy=height / (2 * fy),
        bg=torch.zeros(3, device=device), scale_modifier=1.0,
        viewmatrix=view.T.contiguous(), projmatrix=(projection @ view).T.contiguous(),
        sh_degree=3, campos=torch.as_tensor(camera_center(frame), device=device, dtype=view.dtype),
        prefiltered=False, debug=False,
    )


@torch.no_grad()
def compare_renderers(
    package: Path, geometry: GeometryPackage, scene: Path, run_dir: Path,
) -> list[dict]:
    from diff_gaussian_rasterization import GaussianRasterizer
    from src.rendering.rasterize import render

    if not torch.cuda.is_available():
        raise RuntimeError("Renderer comparison requires a CUDA device")
    provenance = json.loads((package / "export.json").read_text(encoding="utf-8"))
    if provenance["sha256"]["checkpoint"] != sha256(run_dir / "checkpoint.pt"):
        raise ValueError("The checkpoint differs from the one recorded in export.json")
    _, saved = load_completed_run(run_dir, scene, geometry.train, geometry.test)
    if saved["sh_degree"] != 3:
        raise ValueError("Renderer comparison expects SH degree 3")
    raw = saved["splats"]
    del saved
    device = torch.device("cuda")
    vertices = read_gaussians(package / "point_cloud.ply")

    groups = {
        "means": (list("xyz"), raw["means"]),
        "sh0": ([f"f_dc_{i}" for i in range(3)], raw["sh0"][:, 0]),
        "shN": ([f"f_rest_{i}" for i in range(45)], raw["shN"].transpose(1, 2).flatten(1)),
        "opacities": (["opacity"], raw["opacities"][:, None]),
        "scales": ([f"scale_{i}" for i in range(3)], raw["scales"]),
        "quats": ([f"rot_{i}" for i in range(4)], raw["quats"]),
    }
    exported = {}
    for key, (names, reference) in groups.items():
        for i, name in enumerate(names):
            if not np.array_equal(vertices[name], reference[:, i].numpy()):
                raise ValueError(f"Exported PLY values differ from the checkpoint in {name}")
        exported[key] = torch.as_tensor(np.column_stack([vertices[name] for name in names]), device=device)
    count = len(vertices)
    del groups, vertices
    splats = {key: value.to(device) for key, value in raw.items()}
    del raw
    colors = torch.cat((
        exported["sh0"][:, None, :], exported["shN"].reshape(count, 3, 15).transpose(1, 2),
    ), dim=1)
    means = exported["means"]
    screen = torch.zeros_like(means)
    scales = exported["scales"].exp()
    opacity = exported["opacities"].sigmoid()
    rotation = normalize(exported["quats"])
    results = []
    for index in sorted({0, len(geometry.test) // 2, len(geometry.test) - 1}):
        name = geometry.test[index]
        frame = geometry.frames[name]
        rasterizer = GaussianRasterizer(raster_settings=inria_settings(frame, device))
        inria = rasterizer(
            means3D=means, means2D=screen, opacities=opacity, shs=colors,
            scales=scales, rotations=rotation,
        )[0].permute(1, 2, 0)
        gsplat, _, _ = render(splats, frame, 3, near_plane=INRIA_NEAR_PLANE)
        error = inria.clamp(0, 1) - gsplat[0].clamp(0, 1)
        if not torch.isfinite(error).all():
            raise ValueError(f"Non-finite renderer comparison for {name}")
        mse = error.square().mean().item()
        results.append({
            "filename": name,
            "psnr_db": -10 * np.log10(mse) if mse else "inf",
            "mean_absolute_error": error.abs().mean().item(),
        })
    return results
