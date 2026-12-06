"""Run geometry acceptance controls and score held-out RGB reconstruction."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from src.validation.package import GeometryPackage, validate_package

from src.cameras import camera_center
from src.visibility.coverage import check_depth_inputs, coverage_mask, load_depth
from src.visibility.reprojection import Projection, match_depth
from src.validation.image_quality import open_rgb, rgb_quality

SAMPLE_STRIDE = 4
MIN_SELF_COVERAGE = 0.99


def coverage_controls(
    geometry: GeometryPackage, cache: Path, device: torch.device,
) -> dict:
    filename = geometry.train[0]
    frame = geometry.frames[filename]
    center = camera_center(frame)
    distance, nearest = min(
        (float(np.linalg.norm(center - camera_center(geometry.frames[name]))), name)
        for name in geometry.train
    )
    camera = Projection.from_frame(frame, device)
    depth = load_depth(cache, filename, frame, device)
    valid = int(depth.isfinite().sum().item())
    covered = int(coverage_mask(depth, camera, [(camera, depth)]).sum().item())

    # Two one-pixel cameras looking at a wall, with a closer surface in one of them.
    origin = torch.zeros(3, device=device)
    wall = Projection(torch.eye(3, device=device), origin, 1, 1, 0.5, 0.5)
    front = Projection(wall.rotation, torch.tensor([0, 0, 0.25], device=device), 1, 1, 0.5, 0.5)
    sample = torch.tensor([[10.0]], device=device)
    hidden = torch.tensor([[6.0]], device=device)
    visible = torch.tensor([[10.25]], device=device)
    occlusion_rejected = not bool(coverage_mask(sample, wall, [(front, hidden)]).item())
    visible_accepted = bool(coverage_mask(sample, wall, [(front, visible)]).item())
    fraction = covered / valid if valid else None
    return {
        "training_view": filename,
        "nearest_training_view": nearest,
        "nearest_training_distance": distance,
        "valid_pixels": valid,
        "covered_pixels": covered,
        "covered_fraction": fraction,
        "minimum_covered_fraction": MIN_SELF_COVERAGE,
        "occlusion_rejected": occlusion_rejected,
        "visible_control_accepted": visible_accepted,
        "passed": (
            distance == 0 and fraction is not None and fraction >= MIN_SELF_COVERAGE
            and occlusion_rejected and visible_accepted
        ),
    }


@torch.no_grad()
def round_trip_errors(
    source: tuple[Projection, torch.Tensor], neighbor: tuple[Projection, torch.Tensor],
) -> tuple[np.ndarray, int]:
    camera, depth = source
    other_camera, other_depth = neighbor
    valid = depth[::SAMPLE_STRIDE, ::SAMPLE_STRIDE].isfinite()
    row, col = valid.nonzero(as_tuple=True)
    row, col = row * SAMPLE_STRIDE, col * SAMPLE_STRIDE
    u, v = col + 0.5, row + 0.5
    world = camera.backproject(u, v, depth[row, col])
    forward = match_depth(world, other_camera, other_depth)
    other_u, other_v, _ = other_camera.project(world[forward])
    other_z = other_depth[other_v.long(), other_u.long()]
    # Use the neighbor's measured depth to reconstruct a different world point.
    returned = other_camera.backproject(other_u, other_v, other_z)
    backward = match_depth(returned, camera, depth)
    return_u, return_v, _ = camera.project(returned[backward])
    original = forward[backward]
    errors = torch.hypot(return_u - u[original], return_v - v[original])
    return errors.cpu().numpy(), len(row)


def reprojection_report(package: Path, geometry: GeometryPackage, device: torch.device) -> dict:
    frames = geometry.frames
    centers = {name: camera_center(frames[name]) for name in geometry.test}
    views = {
        name: (
            Projection.from_frame(frames[name], device),
            load_depth(package / "depth", name, frames[name], device),
        )
        for name in geometry.test
    }
    rows = []
    errors = []
    for name, center in centers.items():
        neighbors = sorted(
            (np.linalg.norm(center - other), key) for key, other in centers.items() if key != name
        )
        if not neighbors:
            break
        attempted = []
        for _, neighbor in neighbors:
            attempted.append(neighbor)
            values, sampled = round_trip_errors(views[name], views[neighbor])
            if len(values):
                break
        rows.append({
            "filename": name, "neighbor": neighbor if len(values) else None,
            "candidate_neighbors": attempted, "valid_source_samples": sampled,
            "mutual_correspondences": len(values),
            "median_error_px": float(np.median(values)) if len(values) else None,
        })
        if len(values):
            errors.append(values)
    median = float(np.median(np.concatenate(errors))) if errors else None
    observed = {row["filename"] for row in rows if row["mutual_correspondences"]}
    return {
        "sample_stride_px": SAMPLE_STRIDE,
        "median_error_px": median,
        "mutual_correspondences": sum(row["mutual_correspondences"] for row in rows),
        "valid_source_samples": sum(row["valid_source_samples"] for row in rows),
        "views_without_correspondences": [name for name in geometry.test if name not in observed],
        "views": rows,
        "passed": median is not None and median < 1.0,
    }


def write_report(
    output: Path, report: dict, package: Path, images: Path, geometry: GeometryPackage,
) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Report destination already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".acceptance-", dir=output.parent) as temp:
        staged = Path(temp) / "report"
        staged.mkdir()
        ranked = sorted(report["rgb_against_real"]["views"], key=lambda row: row["lpips"])
        choices = {"lowest_lpips": ranked[0], "median_lpips": ranked[len(ranked) // 2], "highest_lpips": ranked[-1]}
        report["representative_pairs"] = {label: row["filename"] for label, row in choices.items()}
        for label, row in choices.items():
            name = row["filename"]
            frame = geometry.frames[name]
            view = Path(name).stem
            real = open_rgb(images / name, frame.width, frame.height)
            render = open_rgb(package / "renders" / f"{view}.png", frame.width, frame.height)
            pair = Image.new("RGB", (2 * frame.width, frame.height))
            pair.paste(real, (0, 0))
            pair.paste(render, (frame.width, 0))
            pair.save(staged / f"{label}-{view}.png")
        (staged / "acceptance.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Report destination already exists: {output}")
        staged.rename(output)


def run_acceptance(
    package: Path, manifest: Path, scene: Path, training_depth: Path, output: Path,
    device: torch.device, run_dir: Path | None = None, lift_views: Path | None = None,
) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Report destination already exists: {output}")
    geometry = validate_package(package, manifest, lift_views)
    check_depth_inputs(package, training_depth, {"train": geometry.train, "test": geometry.test})
    controls = coverage_controls(geometry, training_depth, device)
    reprojection = reprojection_report(package, geometry, device)
    rgb = rgb_quality(package, scene / "images", geometry, device)
    agreement = None
    if run_dir is not None:
        from src.validation.render_agreement import compare_renderers

        agreement = compare_renderers(package, geometry, scene, run_dir)
    report = {
        "package": str(package.resolve()),
        "training_run_split_checked": geometry.training_run_checked,
        "lift_views_checked": geometry.lift_views_checked,
        "coverage_controls": controls,
        "reprojection": reprojection,
        "rgb_against_real": rgb,
        "gsplat_vs_inria": agreement,
    }
    write_report(output, report, package, scene / "images", geometry)
    print(
        f"Depth: {reprojection['median_error_px']} px median over "
        f"{reprojection['mutual_correspondences']:,} correspondences"
    )
    print(f"Scene RGB: {rgb['mean_psnr_db']} dB PSNR, {rgb['mean_lpips']:.4f} LPIPS")
    if agreement is None:
        print("Renderer agreement unverified: no gsplat run requested")
    if geometry.lift_views_checked is None:
        print("LIFT split unverified: no input-view log supplied")
    print(f"Report: {output / 'acceptance.json'}")
    if not controls["passed"] or not reprojection["passed"]:
        raise ValueError("Coverage or sub-pixel reprojection acceptance check failed")
