"""Triangulate a split's training images with the original camera calibration and poses."""

import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pycolmap

from src.provenance import git_provenance, sha256
from src.config import ExtrapolationReview
from src.datasets.colmap import registered_frames
from src.datasets.splits import read_reviewed_split, read_split


def model_fingerprints(model_dir: Path) -> dict[str, str]:
    names = ("cameras", "images", "points3D")
    for ext in (".bin", ".txt"):
        paths = [model_dir / (name + ext) for name in names]
        if all(path.is_file() for path in paths):
            paths.extend(
                path for name in ("rigs", "frames")
                if (path := model_dir / (name + ext)).is_file()
            )
            return {path.name: sha256(path) for path in paths}
    raise ValueError(f"No complete COLMAP model in {model_dir}")


def check_rebuilt_model(
    reconstruction: pycolmap.Reconstruction, original: dict[str, pycolmap.Image],
    train: list[str], test: list[str],
) -> dict:
    registered = {image_id: reconstruction.images[image_id] for image_id in reconstruction.reg_image_ids()}
    if len(registered) != len(train) + len(test) or {im.name for im in registered.values()} != set(train + test):
        raise ValueError("Rebuilt model must contain every calibrated train and held-out camera exactly once")

    training_names = set(train)
    training_ids = set()
    counts = {}
    for image_id, image in registered.items():
        reference = original[image.name]
        actual_camera, source_camera = image.camera, reference.camera
        if (
            actual_camera.model != source_camera.model
            or (actual_camera.width, actual_camera.height) != (source_camera.width, source_camera.height)
            or not np.allclose(actual_camera.params, source_camera.params, atol=1e-9, rtol=0)
            or not np.allclose(image.cam_from_world().matrix(), reference.cam_from_world().matrix(),
                               atol=1e-9, rtol=0)
        ):
            raise ValueError(f"Camera calibration or pose changed for {image.name}")
        if image.name in training_names:
            training_ids.add(image_id)
            counts[image.name] = image.num_points3D
        elif image.num_points2D():
            raise ValueError(f"Held-out camera has feature observations: {image.name}")

    if reconstruction.num_points3D() < 4:
        raise ValueError("Triangulation produced fewer than four 3D points")
    for point in reconstruction.points3D.values():
        if not np.isfinite(point.xyz).all():
            raise ValueError("Triangulation produced a non-finite point")
        observation_images = {item.image_id for item in point.track.elements}
        if len(observation_images) < 2 or not observation_images <= training_ids:
            raise ValueError("A rebuilt point lacks a valid training-only track")

    return {
        "points3d": reconstruction.num_points3D(),
        "observations": reconstruction.compute_num_observations(),
        "mean_reprojection_error_px": reconstruction.compute_mean_reprojection_error(),
        "training_views_without_points": [name for name in train if not counts[name]],
        "training_observations_per_view": counts,
    }


def train_model(
    original: dict[str, pycolmap.Image], train: list[str], images: Path, scratch: Path,
    matcher: str, threads: int, overlap: int, resume_db: Path | None = None,
) -> pycolmap.Reconstruction:
    train_rgb = scratch / "training_images"
    train_rgb.mkdir()
    groups = defaultdict(list)
    for name in train:
        path = images / name
        if not path.is_file():
            raise ValueError(f"Missing training image: {path}")
        (train_rgb / name).symlink_to(path.resolve())
        groups[original[name].camera_id].append(name)

    database = scratch / "database.db"
    if resume_db is not None:
        # SQLite backup includes committed changes that are still in the write-ahead log.
        with closing(sqlite3.connect(f"{resume_db.resolve().as_uri()}?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(database)) as target:
                source.backup(target)
    with pycolmap.Database.open(database) as db:
        if resume_db is None:
            for names in groups.values():
                db.write_camera(original[names[0]].camera, use_camera_id=True)
        else:
            training_names = set(train)
            if any(
                image.name not in training_names or image.camera_id != original[image.name].camera_id
                for image in db.read_all_images()
            ):
                raise ValueError("Interrupted COLMAP database contains an image outside the approved training list")
            for camera in db.read_all_cameras():
                if camera.camera_id not in groups:
                    raise ValueError("Interrupted COLMAP database contains an unexpected camera")
                expected = original[groups[camera.camera_id][0]].camera
                if (
                    (camera.model, camera.width, camera.height) != (expected.model, expected.width, expected.height)
                    or not np.array_equal(camera.params, expected.params)
                ):
                    raise ValueError("Interrupted COLMAP database has different camera calibration")
    device = pycolmap.Device.cpu
    extraction = pycolmap.FeatureExtractionOptions(num_threads=threads, use_gpu=False)
    for camera_id, names in groups.items():
        pycolmap.extract_features(
            database, train_rgb, image_names=names,
            reader_options=pycolmap.ImageReaderOptions(existing_camera_id=camera_id),
            extraction_options=extraction, device=device,
        )

    with pycolmap.Database.open(database) as db:
        db_images = db.read_all_images()
        if len(db_images) != len(train) or {image.name for image in db_images} != set(train):
            raise ValueError("COLMAP feature database must contain exactly the training images")
        model = pycolmap.Reconstruction()
        for camera in db.read_all_cameras():
            source = original[groups[camera.camera_id][0]].camera
            model.add_camera_with_trivial_rig(source)
        for image in db_images:
            seed = pycolmap.Image(name=image.name, camera_id=image.camera_id, image_id=image.image_id)
            model.add_image_with_trivial_frame(seed, original[image.name].cam_from_world())

    matching = pycolmap.FeatureMatchingOptions(num_threads=threads, use_gpu=False)
    if matcher == "exhaustive":
        pycolmap.match_exhaustive(database, matching_options=matching, device=device)
    else:
        pairing = pycolmap.SequentialPairingOptions(overlap=overlap, num_threads=threads)
        pycolmap.match_sequential(database, matching_options=matching, pairing_options=pairing, device=device)

    sparse = scratch / "triangulated"
    sparse.mkdir()
    options = pycolmap.IncrementalPipelineOptions(
        num_threads=threads, fix_existing_frames=True, ba_refine_focal_length=False,
        ba_refine_principal_point=False, ba_refine_extra_params=False,
    )
    return pycolmap.triangulate_points(
        model, database, train_rgb, sparse, clear_points=True, options=options, refine_intrinsics=False,
    )


def rebuild_colmap(
    scene: Path, manifest: Path, output: Path, *, matcher: str = "sequential", threads: int = 2,
    overlap: int = 10, review: ExtrapolationReview | None = None, resume_db: Path | None = None,
) -> dict:
    if matcher not in {"sequential", "exhaustive"} or min(threads, overlap) < 1:
        raise ValueError("Expected sequential or exhaustive matching with positive thread and overlap counts")
    if not hasattr(pycolmap.Reconstruction, "add_image_with_trivial_frame") or not hasattr(
        pycolmap.IncrementalPipelineOptions, "fix_existing_frames",
    ):
        raise RuntimeError("Training-only COLMAP reconstruction requires PyCOLMAP 4.2 or later")
    scene = scene.resolve()
    if output.is_symlink() or output.resolve().is_relative_to(scene):
        raise ValueError("Write the rebuilt model outside the source scene")
    source = scene / "sparse" / "0"
    model = pycolmap.Reconstruction(str(source))
    frames = registered_frames(model)
    split = read_split(manifest, frames) if review is None else read_reviewed_split(manifest, frames, review)
    train, test = split["train"], split["test"]
    original = {model.images[index].name: model.images[index] for index in model.reg_image_ids()}
    parameters = {
        "source_scene": str(scene),
        "source_colmap_sha256": model_fingerprints(source),
        "manifest_sha256": sha256(manifest),
        "train": train,
        "test": test,
        "matcher": matcher,
        "sequential_overlap": overlap if matcher == "sequential" else None,
        "pycolmap": pycolmap.__version__,
    }
    if output.exists():
        record = json.loads((output / "rebuild.json").read_text())
        if any(record.get(key) != value for key, value in parameters.items()):
            raise ValueError(f"Existing reconstruction belongs to different inputs or settings: {output}")
        if (output / "images").resolve() != (scene / "images").resolve():
            raise ValueError(f"Existing reconstruction links to a different RGB source: {output}")
        if record["rebuilt_colmap_sha256"] != model_fingerprints(output / "sparse" / "0"):
            raise ValueError(f"Rebuilt COLMAP model changed after generation: {output}")
        if (output / "sparse" / "0" / "test.txt").read_text(encoding="utf-8").splitlines() != test:
            raise ValueError(f"Staged held-out list changed after generation: {output}")
        check_rebuilt_model(pycolmap.Reconstruction(str(output / "sparse" / "0")), original, train, test)
        return record

    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with TemporaryDirectory(prefix=".rebuild-colmap-", dir=output.parent) as temp:
        scratch = Path(temp)
        triangulated = train_model(original, train, scene / "images", scratch, matcher, threads, overlap, resume_db)
        if {triangulated.images[idx].name for idx in triangulated.reg_image_ids()} != set(train):
            raise ValueError("Triangulated model must include all training cameras before adding held-out poses")

        # Only the poses and calibration of held-out images enter the staged model.
        # No held-out image is read during extraction, matching, or color estimation.
        next_id = max(triangulated.images.keys()) + 1
        for image_id, name in enumerate(test, start=next_id):
            source_image = original[name]
            camera_id = source_image.camera_id
            if camera_id not in triangulated.cameras:
                triangulated.add_camera_with_trivial_rig(source_image.camera)
            view = pycolmap.Image(name=name, camera_id=camera_id, image_id=image_id)
            triangulated.add_image_with_trivial_frame(view, source_image.cam_from_world())

        staged = scratch / "scene"
        model_dir = staged / "sparse" / "0"
        model_dir.mkdir(parents=True)
        triangulated.write(str(model_dir))
        (model_dir / "test.txt").write_text("\n".join(test) + "\n", encoding="utf-8")
        (staged / "images").symlink_to(scene / "images", target_is_directory=True)
        saved = pycolmap.Reconstruction(str(model_dir))
        statistics = check_rebuilt_model(saved, original, train, test)
        record = {
            **parameters, **statistics,
            "rebuilt_colmap_sha256": model_fingerprints(model_dir),
            "source_revision": git_provenance(),
            "elapsed_seconds": perf_counter() - start,
        }
        (staged / "rebuild.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Rebuild destination already exists: {output}")
        staged.rename(output)
    return record
