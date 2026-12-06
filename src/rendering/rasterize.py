"""Rasterize calibrated views and save a checked RGB and depth preview."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization
from PIL import Image

from src.cameras import Frame
from src.training.data import SparseDepth


DEFAULT_NEAR_PLANE = 0.01
MIN_DEPTH_ALPHA = 0.5


class InvalidPreview(RuntimeError):
    """A single camera produced unusable output."""


@dataclass(frozen=True)
class PreviewStats:
    near_plane: float
    valid_depth_pixels: int
    coverage: float
    sparse_tracks: int
    foreground_fraction: float | None
    sparse_depth_error: float | None
    clipped_pixel_fraction: float
    warnings: list[str]


def render(
    splats, frame: Frame, degree: int, mode: str = "RGB", *,
    near_plane: float = DEFAULT_NEAR_PLANE,
):
    device = splats["means"].device
    return rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"].exp(),
        opacities=splats["opacities"].sigmoid(),
        colors=torch.cat((splats["sh0"], splats["shN"]), dim=1),
        viewmats=torch.as_tensor(frame.world_to_camera, device=device)[None],
        Ks=torch.as_tensor(frame.intrinsics, device=device)[None],
        width=frame.width,
        height=frame.height,
        near_plane=near_plane,
        sh_degree=degree,
        packed=True,
        render_mode=mode,
    )


def preview_stats(
    rgb: torch.Tensor, depth: torch.Tensor, alpha: torch.Tensor, visible: torch.Tensor,
    xy: torch.Tensor, reference: torch.Tensor, near_plane: float,
) -> PreviewStats:
    valid_pixels = int(visible.sum().item())
    coverage = valid_pixels / depth.numel()
    clipped_fraction = (rgb > 1).any(dim=-1).float().mean().item()
    warnings = []
    if coverage < 0.5:
        warnings.append("low_depth_coverage")
    if ((alpha >= MIN_DEPTH_ALPHA) & ~visible).any():
        warnings.append("invalid_opaque_depth")
    if clipped_fraction > 0.1:
        warnings.append("rgb_saturation")
    if rgb.clamp(0, 1).flatten(0, 1).std(dim=0, unbiased=False).mean() < 5 / 255:
        warnings.append("low_rgb_contrast")
    foreground_fraction = depth_error = None
    if reference.numel() >= 32:
        x, y = xy.unbind(dim=-1)
        valid = visible[y, x]
        ratio = depth[y, x] / reference
        foreground_fraction = (valid & (ratio < 0.25)).float().mean().item()
        # Count missing track coverage as a large error so clipping everything cannot win.
        error = torch.where(valid, ratio.log().abs().clamp(max=4), 4.0)
        depth_error = error.mean().item()
        if foreground_fraction > 0.5:
            warnings.append("near_camera_occlusion")
    return PreviewStats(
        near_plane, valid_pixels, coverage, reference.numel(), foreground_fraction,
        depth_error, clipped_fraction, warnings,
    )


def render_rgb_depth(splats, frame: Frame, degree: int, near_plane: float):
    pixels, alpha, _ = render(splats, frame, degree, "RGB+ED", near_plane=near_plane)
    if pixels.shape != (1, frame.height, frame.width, 4) or alpha.shape != (
        1, frame.height, frame.width, 1
    ):
        raise InvalidPreview("Preview dimensions do not match calibration")
    rgb, depth, alpha = pixels[0, ..., :3], pixels[0, ..., 3], alpha[0, ..., 0]
    if not rgb.isfinite().all() or not alpha.isfinite().all():
        raise InvalidPreview("Preview contains non-finite RGB or alpha")
    visible = (alpha >= MIN_DEPTH_ALPHA) & depth.isfinite() & (depth > 0)
    return rgb, depth, alpha, visible


def render_preview(
    splats, frame: Frame, degree: int, near_plane: float, xy: torch.Tensor, reference: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, PreviewStats]:
    rgb, depth, alpha, visible = render_rgb_depth(splats, frame, degree, near_plane)
    stats = preview_stats(rgb, depth, alpha, visible, xy, reference, near_plane)
    return rgb, depth, visible, stats


@torch.no_grad()
def save_training_depth(splats, frame: Frame, degree: int, path: Path) -> None:
    _, depth, _, visible = render_rgb_depth(splats, frame, degree, DEFAULT_NEAR_PLANE)
    np.savez_compressed(path, depth=depth.masked_fill(~visible, torch.nan).cpu().numpy())


@torch.no_grad()
def save_preview(
    splats, name: str, frame: Frame, degree: int, output_dir: Path, samples: SparseDepth,
    *, recover_occlusion: bool = False,
) -> tuple[PreviewStats, PreviewStats]:
    device = splats["means"].device
    xy = torch.as_tensor(samples.pixels, device=device)
    reference = torch.as_tensor(samples.depths, device=device)
    rgb, depth, visible, baseline = render_preview(
        splats, frame, degree, DEFAULT_NEAR_PLANE, xy, reference,
    )
    selected = baseline
    if (
        recover_occlusion
        and "near_camera_occlusion" in baseline.warnings
        and baseline.sparse_depth_error is not None
    ):
        best_error = 0.9 * baseline.sparse_depth_error
        close_depth = float(np.quantile(samples.depths, 0.1))
        for fraction in (0.125, 0.25, 0.5):
            near = fraction * close_depth
            if near <= DEFAULT_NEAR_PLANE:
                continue
            try:
                candidate = render_preview(splats, frame, degree, near, xy, reference)
            except InvalidPreview:
                continue
            stats = candidate[-1]
            if (
                stats.coverage >= 0.9 * baseline.coverage
                and stats.sparse_depth_error is not None
                and stats.sparse_depth_error < best_error
            ):
                rgb, depth, visible, selected = candidate
                best_error = stats.sparse_depth_error
    stem = Path(name).stem
    rgb_path = output_dir / "renders" / f"{stem}.png"
    depth_path = output_dir / "depth" / f"{stem}.npz"
    rgb_path.parent.mkdir(exist_ok=True)
    depth_path.parent.mkdir(exist_ok=True)
    Image.fromarray((rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()).save(rgb_path)
    np.savez_compressed(depth_path, depth=depth.masked_fill(~visible, torch.nan).cpu().numpy())
    return baseline, selected
