"""Export a completed gsplat run as INRIA geometry on CPU."""

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from src.package.formats import PLY_FIELDS
from src.cameras import Frame
from src.provenance import git_provenance, sha256
from src.training.data import TrainingData


COLMAP_CORE = ("cameras", "images", "points3D")


def write_inria_ply(path: Path, splats: dict) -> int:
    count = len(splats["means"])
    if count == 0:
        raise ValueError("Cannot export an empty splat")

    shapes = {
        "means": (count, 3),
        "sh0": (count, 1, 3),
        "shN": (count, 15, 3),
        "opacities": (count,),
        "scales": (count, 3),
        "quats": (count, 4),
    }
    values = {}
    for name, shape in shapes.items():
        array = splats[name].detach().cpu().numpy()
        if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"Expected a finite float32 tensor of shape {shape} for {name}")
        values[name] = array

    rows = np.empty((count, len(PLY_FIELDS)), dtype="<f4")
    rows[:, :3] = values["means"]
    rows[:, 3:6] = 0
    rows[:, 6:9] = values["sh0"][:, 0, :]
    # INRIA stores all higher-order coefficients for each color together.
    rows[:, 9:54] = values["shN"].transpose(0, 2, 1).reshape(count, 45)
    rows[:, 54] = values["opacities"]
    rows[:, 55:58] = values["scales"]
    rows[:, 58:62] = values["quats"]

    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {count}",
        *(f"property float {field}" for field in PLY_FIELDS),
        "end_header",
    ]
    with path.open("wb") as file:
        file.write(("\n".join(header) + "\n").encode("ascii"))
        rows.tofile(file)
    return count


def camera_entry(camera_id: int, view_id: str, frame: Frame) -> dict:
    pose = frame.world_to_camera
    rotation = pose[:3, :3].T
    center = -(rotation @ pose[:3, 3])
    return {
        "id": camera_id,
        "img_name": view_id,
        "width": int(frame.width),
        "height": int(frame.height),
        "position": center.tolist(),
        "rotation": rotation.tolist(),
        "fx": float(frame.intrinsics[0, 0]),
        "fy": float(frame.intrinsics[1, 1]),
    }


def colmap_files(model_dir: Path) -> list[Path]:
    # COLMAP prefers binary when both representations are present.
    for extension in (".bin", ".txt"):
        core = [model_dir / (name + extension) for name in COLMAP_CORE]
        if all(path.is_file() for path in core):
            optional = [model_dir / (name + extension) for name in ("rigs", "frames")]
            return core + [path for path in optional if path.is_file()]
    raise ValueError(f"No complete COLMAP model in {model_dir}")


def write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export_inria(scene: Path, manifest: Path, run_dir: Path, output_dir: Path) -> int:
    from src.training.checkpoints import load_completed_run

    if output_dir.is_symlink():
        raise ValueError(f"Export destination must be a new directory: {output_dir}")
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(scene.resolve()) or output_dir.is_relative_to(run_dir.resolve()):
        raise ValueError("Use an output directory outside the source scene and training run")
    if output_dir.exists():
        raise FileExistsError(f"Export destination already exists: {output_dir}")

    data = TrainingData(scene, manifest)
    frames = data.train | data.test
    filenames = sorted(frames)
    view_ids = [Path(name).stem for name in filenames]
    if len(set(view_ids)) != len(view_ids):
        raise ValueError("Registered filenames must have unique stems")
    cameras = [
        camera_entry(camera_id, view_id, frames[name])
        for camera_id, (name, view_id) in enumerate(zip(filenames, view_ids))
    ]
    source_model = colmap_files(scene / "sparse" / "0")
    test_names = list(data.test)
    config, saved = load_completed_run(run_dir, scene, list(data.train), test_names)
    if saved["sh_degree"] != 3:
        raise ValueError("The handoff contract requires a final checkpoint at SH degree 3")
    splats = saved["splats"]
    training_segments = saved.get("training_segments", [])
    del saved  # The optimizer state can be much larger than the exported parameters.
    del data

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp_dir:
        staged = Path(temp_dir) / "export"
        sparse = staged / "sparse" / "0"
        sparse.mkdir(parents=True)
        count = write_inria_ply(staged / "point_cloud.ply", splats)
        write_json(staged / "cameras.json", cameras)
        for source in source_model:
            copyfile(source, sparse / source.name)
        (sparse / "test.txt").write_text("\n".join(test_names) + "\n", encoding="utf-8")

        write_json(staged / "export.json", {
            "export_source": git_provenance(),
            "checkpoint_step": config["steps"],
            "sh_degree": 3,
            "gaussian_count": count,
            "run": config,
            "training_segments": training_segments,
            "sha256": {
                "manifest": sha256(manifest),
                "checkpoint": sha256(run_dir / "checkpoint.pt"),
                "colmap": {source.name: sha256(sparse / source.name) for source in source_model},
                "rgb": {name: sha256(scene / "images" / name) for name in filenames},
            },
        })
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f"Export destination already exists: {output_dir}")
        staged.rename(output_dir)
    return count
