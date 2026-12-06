"""Validate a Gaussian geometry package against the shared handoff contract."""

import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image
from plyfile import PlyParseError

from src.package.formats import read_depth, read_gaussians
from src.cameras import Frame, camera_center, rotation_distance_degrees
from src.datasets.colmap import read_frames
from src.datasets.splits import read_split
from src.provenance import sha256


@dataclass(frozen=True)
class GeometryPackage:
    frames: dict[str, Frame]
    train: list[str]
    test: list[str]
    gaussian_count: int
    training_run_checked: bool
    lift_views_checked: int | None


def check_inventory(
    folder: Path, test: list[str], extension: str, *, sidecars: set[str] | None = None,
) -> None:
    expected = {Path(name).stem + extension for name in test} | (sidecars or set())
    actual = {path.name for path in folder.iterdir() if path.is_file()}
    if expected != actual:
        raise ValueError(
            f"{folder}: missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}"
        )


def check_cameras(path: Path, frames: dict[str, Frame]) -> None:
    records = json.loads(path.read_text(encoding="utf-8"))
    by_stem = {Path(name).stem: frame for name, frame in frames.items()}
    if not isinstance(records, list) or len(records) != len(frames):
        raise ValueError(f"{path}: expected one camera per registered view")
    seen_ids = set()
    seen_views = set()
    for record in records:
        view = record["img_name"]
        camera_id = record["id"]
        if view not in by_stem or view in seen_views:
            raise ValueError(f"{path}: duplicate or unknown camera {view!r}")
        if type(camera_id) is not int or camera_id < 0 or camera_id in seen_ids:
            raise ValueError(f"{path}: invalid or duplicate camera ID for {view}")
        seen_ids.add(camera_id)
        seen_views.add(view)
        frame = by_stem[view]
        if any(type(record[key]) is not int for key in ("width", "height")) or (
            record["width"], record["height"]
        ) != (frame.width, frame.height):
            raise ValueError(f"{path}: camera dimensions mismatch for {view}")
        checks = {
            "position": camera_center(frame),
            "rotation": frame.world_to_camera[:3, :3].T,
            "fx": frame.intrinsics[0, 0],
            "fy": frame.intrinsics[1, 1],
        }
        for key, expected in checks.items():
            actual = np.asarray(record[key])
            if actual.dtype.kind not in "iuf" or actual.shape != np.shape(expected) or not np.allclose(
                actual, expected, atol=1e-5, rtol=1e-6,
            ):
                raise ValueError(f"{path}: {key} disagrees with COLMAP for {view}")


def check_lift_views(path: Path, train: list[str]) -> int:
    views = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(views, list) or not views or not all(isinstance(name, str) for name in views):
        raise ValueError(f"{path}: expected a nonempty JSON list of LIFT input filenames")
    unexpected = set(views) - set(train)
    if unexpected:
        raise ValueError(f"{path}: LIFT used non-training filenames: {sorted(unexpected)}")
    return len(set(views))


def validate_package(
    package: Path, manifest: Path | None = None, lift_views: Path | None = None,
) -> GeometryPackage:
    sparse = package / "sparse" / "0"
    frames = read_frames(sparse)
    if len({Path(name).stem for name in frames}) != len(frames):
        raise ValueError("Registered filenames must have unique stems")
    test = (sparse / "test.txt").read_text(encoding="utf-8").splitlines()
    test_set = set(test)
    if not test or len(test_set) != len(test) or not test_set < frames.keys():
        raise ValueError("test.txt must contain unique registered filenames and leave training views")
    train = sorted(set(frames) - test_set)
    if manifest is not None:
        split = read_split(manifest, frames)
        if split["test"] != test:
            raise ValueError("Staged test.txt differs from the ordered manifest")
        train = split["train"]

    metadata = package / "export.json"
    if metadata.is_file():
        export = json.loads(metadata.read_text(encoding="utf-8"))
        run = export["run"]
        recorded_train = run["train"]
        if len(recorded_train) != len(train) or set(recorded_train) != set(train) or run["test"] != test:
            raise ValueError("Export's training run used a different view split")
        if manifest is not None and (
            recorded_train != train or export["sha256"]["manifest"] != sha256(manifest)
        ):
            raise ValueError("Manifest does not match the export's recorded training run")
        train = recorded_train
    train_centers = {name: camera_center(frames[name]) for name in train}
    lift_count = check_lift_views(lift_views, train) if lift_views is not None else None

    for folder, extension in (("renders", ".png"), ("depth", ".npz"), ("coverage", ".png")):
        check_inventory(package / folder, test, extension)
    distances = json.loads((package / "distance.json").read_text(encoding="utf-8"))
    if not isinstance(distances, dict) or set(distances) != {Path(name).stem for name in test}:
        raise ValueError("distance.json must have exactly one record per held-out view")

    check_cameras(package / "cameras.json", frames)
    gaussian_count = len(read_gaussians(package / "point_cloud.ply"))
    if metadata.is_file() and export["gaussian_count"] != gaussian_count:
        raise ValueError("PLY vertex count differs from export.json")

    coverage_dir = package / "coverage"
    for name in test:
        view = Path(name).stem
        frame = frames[name]
        with Image.open(package / "renders" / f"{view}.png") as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != (frame.width, frame.height):
                raise ValueError(f"renders/{view}.png: expected calibrated RGB PNG")
            image.load()
        depth = read_depth(package / "depth" / f"{view}.npz", frame)
        with Image.open(coverage_dir / f"{view}.png") as image:
            if image.format != "PNG" or image.mode not in {"1", "L"}:
                raise ValueError(f"coverage/{view}.png: expected a grayscale PNG")
            mask = np.asarray(image)
        if mask.shape != depth.shape or np.any((mask != 0) & (mask != 1)):
            raise ValueError(f"coverage/{view}.png: expected a calibrated binary mask")
        if np.any((mask == 1) & ~np.isfinite(depth)):
            raise ValueError(f"coverage/{view}.png: invalid depth is marked covered")

        center = camera_center(frame)
        offset, nearest = min((np.linalg.norm(center - other), key) for key, other in train_centers.items())
        record = distances[view]
        expected = {
            "translation": offset,
            "rotation_deg": rotation_distance_degrees(frame, frames[nearest]),
        }
        if record["nearest_train_filename"] != nearest or record["nearest_train_view"] != Path(nearest).stem:
            raise ValueError(f"distance.json: incorrect nearest training camera for {view}")
        for key, value in expected.items():
            if type(record[key]) not in (int, float) or not np.isclose(record[key], value, atol=1e-6, rtol=1e-6):
                raise ValueError(f"distance.json: incorrect {key} for {view}")
    return GeometryPackage(frames, train, test, gaussian_count, metadata.is_file(), lift_count)


DATA_ERRORS = (BadZipFile, KeyError, OSError, PlyParseError, RuntimeError, TypeError, ValueError)
