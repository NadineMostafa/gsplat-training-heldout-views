"""Derive training-view coverage masks and camera distances from calibrated depth."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from src.package.formats import read_depth
from src.cameras import Frame, camera_center, rotation_distance_degrees
from src.datasets.colmap import read_frames
from src.datasets.splits import read_split
from src.visibility.reprojection import Projection, match_depth


BATCH_PIXELS = 262_144


@torch.no_grad()
def coverage_mask(
    depth: torch.Tensor, camera: Projection,
    training: list[tuple[Projection, torch.Tensor]],
) -> torch.Tensor:
    """Mark a test pixel when at least one training depth map sees its surface."""
    height, width = depth.shape
    flat = depth.reshape(-1)
    valid = (torch.isfinite(flat) & (flat > 0)).nonzero(as_tuple=True)[0]
    mask = torch.zeros(height * width, dtype=torch.uint8, device=depth.device)
    for batch in valid.split(BATCH_PIXELS):
        z = flat[batch]
        u = batch % width + 0.5
        v = batch // width + 0.5
        world = camera.backproject(u, v, z)
        pending = torch.arange(len(batch), device=depth.device)
        for train_camera, train_depth in training:
            if pending.numel() == 0:
                break
            matches = match_depth(world[pending], train_camera, train_depth)
            mask[batch[pending[matches]]] = 1
            keep = torch.ones_like(pending, dtype=torch.bool)
            keep[matches] = False
            pending = pending[keep]
    return mask.reshape(height, width)


def load_depth(folder: Path, name: str, frame: Frame, device: torch.device) -> torch.Tensor:
    path = folder / f"{Path(name).stem}.npz"
    return torch.from_numpy(read_depth(path, frame)).to(device)


def check_depth_inputs(package: Path, cache: Path, split: dict[str, list[str]]) -> None:
    for names, path in ((split["train"], cache), (split["test"], package / "depth")):
        expected = {f"{Path(name).stem}.npz" for name in names}
        if {file.name for file in path.glob("*.npz")} != expected:
            raise ValueError(f"Depth inventory does not match the manifest: {path}")
    cache_metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    if cache_metadata["views"] != split["train"]:
        raise ValueError("Training depth cache was made with a different manifest")
    render_metadata = package / "render_metadata.json"
    if render_metadata.is_file():
        heldout = json.loads(render_metadata.read_text(encoding="utf-8"))
        if any(heldout[key] != cache_metadata[key] for key in ("checkpoint", "checkpoint_step")):
            raise ValueError("Training and held-out depth came from different checkpoints")
        if heldout["views"] != split["test"] or heldout["recover_occlusion"] or heldout["failed_views"]:
            raise ValueError("Expected a successful standard render of the held-out views")
    report_path = package / "render_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if set(report) != set(split["test"]) or any(
            entry["status"] == "failed" or entry["recovered"]
            or entry["output"]["near_plane"] != cache_metadata["near_plane"]
            for entry in report.values()
        ):
            raise ValueError("Held-out renders must use the same fixed near plane as the cache")


def derive_coverage(package: Path, manifest: Path, cache: Path, device: torch.device) -> None:
    sparse = package / "sparse" / "0"
    frames = read_frames(sparse)
    split = read_split(manifest, frames)
    view_ids = {name: Path(name).stem for name in frames}
    if len(set(view_ids.values())) != len(frames):
        raise ValueError("Registered filenames must have unique stems")
    if (sparse / "test.txt").read_text(encoding="utf-8").splitlines() != split["test"]:
        raise ValueError("Staged test.txt does not match the manifest")
    check_depth_inputs(package, cache, split)

    masks = package / "coverage"
    distance_file = package / "distance.json"
    if any(path.exists() or path.is_symlink() for path in (masks, distance_file)):
        raise FileExistsError("Package already has coverage or distance outputs")

    train_names = sorted(split["train"])
    centers = np.stack([camera_center(frames[name]) for name in train_names])
    print(f"Loading {len(train_names)} training depth maps on {device}", flush=True)
    training = {
        name: (Projection.from_frame(frames[name], device), load_depth(cache, name, frames[name], device))
        for name in train_names
    }
    distances = {}
    with TemporaryDirectory(prefix=".coverage-", dir=package) as temp:
        staged = Path(temp)
        (staged / "coverage").mkdir()
        for name in split["test"]:
            frame = frames[name]
            offsets = np.linalg.norm(centers - camera_center(frame), axis=1)
            ranked = np.argsort(offsets, kind="stable")
            closest = train_names[ranked[0]]
            view = view_ids[name]
            distances[view] = {
                "nearest_train_view": view_ids[closest],
                "nearest_train_filename": closest,
                "translation": float(offsets[ranked[0]]),
                "rotation_deg": rotation_distance_degrees(frame, frames[closest]),
            }
            depth = load_depth(package / "depth", name, frame, device)
            camera = Projection.from_frame(frame, device)
            mask = coverage_mask(depth, camera, [training[train_names[i]] for i in ranked])
            pixels = mask.cpu().numpy()
            # Save as a 1-bit PNG (mode "1") so viewers show crisp black/white while
            # np.asarray(Image.open(...)) still loads exact binary 0/1 values.
            Image.fromarray(pixels.astype(bool)).save(staged / "coverage" / f"{view}.png")
            print(f"{view}: {pixels.sum():,} covered pixels", flush=True)
        (staged / "distance.json").write_text(
            json.dumps(distances, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        if any(path.exists() or path.is_symlink() for path in (masks, distance_file)):
            raise FileExistsError("Package already has coverage or distance outputs")
        (staged / "coverage").rename(masks)
        try:
            (staged / "distance.json").rename(distance_file)
        except OSError:
            masks.rename(staged / "coverage")
            raise
