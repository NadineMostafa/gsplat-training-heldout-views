"""Render calibrated cameras from a completed checkpoint."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.provenance import git_provenance


def render_heldout(
    scene: Path, manifest: Path, run_dir: Path, output_dir: Path,
    *, train_views: list[str] | None = None, all_views: bool = False,
    recover_occlusion: bool = False, training_depth_only: bool = False,
) -> None:
    import torch

    from src.rendering.rasterize import (
        DEFAULT_NEAR_PLANE, MIN_DEPTH_ALPHA, InvalidPreview, save_preview, save_training_depth,
    )
    from src.training.checkpoints import load_completed_run
    from src.training.data import TrainingData

    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(scene.resolve()) or output_dir.is_relative_to(run_dir.resolve()):
        raise ValueError("Use an output directory outside the source scene and training run")

    data = TrainingData(scene, manifest)
    if sum((all_views, train_views is not None, training_depth_only)) > 1:
        raise ValueError("Choose only one view selection mode")
    if training_depth_only and recover_occlusion:
        raise ValueError("Training depth uses the fixed benchmark render settings")
    views = dict(sorted((data.train | data.test).items())) if all_views else data.test
    if training_depth_only:
        views = data.train
    if train_views is not None:
        unknown = sorted(set(train_views) - data.train.keys())
        if unknown:
            raise ValueError(f"These filenames are outside the training split: {', '.join(unknown)}")
        views = {name: data.train[name] for name in train_views}
    if len({Path(name).stem for name in views}) != len(views):
        raise ValueError("Selected filenames must have unique stems")

    _, saved = load_completed_run(run_dir, scene, list(data.train), list(data.test))
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-capable PyTorch installation and GPU are required")
    degree = saved["sh_degree"]
    step = saved["step"]
    splats = {key: value.to("cuda") for key, value in saved["splats"].items()}
    del saved

    output_dir.mkdir(parents=True, exist_ok=True)
    if training_depth_only:
        target = (output_dir / "training_depth").resolve()
        if target.is_relative_to(scene.resolve()) or target.is_relative_to(run_dir.resolve()):
            raise ValueError("Use a training depth directory outside the source scene and training run")
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Training depth cache already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".training-depth-", dir=target.parent) as temp:
            staged = Path(temp) / "training_depth"
            staged.mkdir()
            start = perf_counter()
            for index, (name, frame) in enumerate(views.items(), start=1):
                save_training_depth(splats, frame, degree, staged / f"{Path(name).stem}.npz")
                print(f"[{index}/{len(views)}] Cached training depth for {name}", flush=True)
            metadata = {
                "views": list(views),
                "checkpoint": str((run_dir / "checkpoint.pt").resolve()),
                "checkpoint_step": step,
                "near_plane": DEFAULT_NEAR_PLANE,
                "minimum_alpha": MIN_DEPTH_ALPHA,
                "elapsed_wall_seconds": perf_counter() - start,
            }
            (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Training depth cache already exists: {target}")
            staged.rename(target)
        return
    report = {}
    failed = 0
    render_source = git_provenance()
    render_start = perf_counter()
    for index, (name, frame) in enumerate(views.items(), start=1):
        prefix = f"[{index}/{len(views)}] {name}"
        try:
            baseline, selected = save_preview(
                splats, name, frame, degree, output_dir, data.sparse_depth(name, frame),
                recover_occlusion=recover_occlusion,
            )
        except InvalidPreview as error:
            report[name] = {"status": "failed", "error": str(error)}
            failed += 1
            print(f"{prefix}: {error}", flush=True)
            continue
        recovered = selected.near_plane != baseline.near_plane
        report[name] = {
            "status": "warning" if selected.warnings else "ok",
            "recovered": recovered,
            "baseline": asdict(baseline),
            "output": asdict(selected),
        }
        warnings = ", ".join(selected.warnings) or "OK"
        print(f"{prefix}: {selected.valid_depth_pixels} valid depth pixels "
              f"(near={selected.near_plane:.4g}, {warnings})", flush=True)

    torch.cuda.synchronize()
    elapsed = perf_counter() - render_start
    report_path = output_dir / "render_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "source": render_source,
        "scene": str(scene.resolve()),
        "checkpoint": str((run_dir / "checkpoint.pt").resolve()),
        "gpu": torch.cuda.get_device_name(),
        "checkpoint_step": step,
        "elapsed_wall_seconds": elapsed,
        "recover_occlusion": recover_occlusion,
        "views": list(views),
        "failed_views": failed,
    }
    (output_dir / "render_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    if failed:
        raise RuntimeError(f"{failed} camera(s) failed. See {report_path}")
