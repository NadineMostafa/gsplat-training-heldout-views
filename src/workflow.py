"""Stage operations for one configured geometry run."""

import json
from pathlib import Path

from src.provenance import sha256
from src.config import RunConfig


def preflight(config: RunConfig) -> None:
    import lpips
    import torch
    from gsplat import rasterization

    if not config.manifest.is_file():
        raise FileNotFoundError(f"Split manifest not found: {config.manifest}")
    if not torch.cuda.is_available():
        raise RuntimeError("The training and rendering pipeline requires CUDA")
    if config.compare_renderers:
        from diff_gaussian_rasterization import GaussianRasterizer

        print(f"Renderer comparison available: {GaussianRasterizer.__name__}")
    print(f"CUDA: {torch.cuda.get_device_name()}. Rasterizer: {rasterization.__module__}. LPIPS: {lpips.__name__}")


def prepare(config: RunConfig, *, create_manifest: bool = False) -> None:
    from src.datasets.prepare import prepare_lerf_ovs, prepare_replica

    if config.dataset == "lerf_ovs":
        prepare_lerf_ovs(
            config.scene, config.manifest, config.split, config.output / "preparation",
            create_manifest=create_manifest, review=config.extrapolation,
        )
    elif config.dataset == "replica":
        prepare_replica(
            config.scene, config.manifest, config.split, config.output / "preparation",
            create_manifest=create_manifest, review=config.extrapolation,
            colmap_initialization=config.colmap.initialization,
        )
    else:
        raise ValueError(f"No dataset adapter for {config.dataset}")
    if not create_manifest and config.colmap.initialization == "training_only":
        rebuild_colmap(config)


def make_split(config: RunConfig) -> None:
    prepare(config, create_manifest=True)


def propose_split(config: RunConfig) -> None:
    import pycolmap

    from src.datasets.colmap import registered_frames
    from src.datasets.extrapolation import propose_blocks
    from src.datasets.lerf_ovs import read_annotations

    if config.dataset not in {"lerf_ovs", "replica"} or config.split != "extrapolation":
        raise ValueError("propose-split requires a LERF-OVS or Replica extrapolation config")
    source = config.scene / "sparse" / "0"
    model = pycolmap.Reconstruction(str(source))
    frames = registered_frames(model)
    label_dir = config.dataset_root / "label" / config.scene_name
    if config.dataset == "lerf_ovs" or (label_dir.is_dir() and any(label_dir.glob("frame_*.json"))):
        labels = read_annotations(label_dir, frames)
    else:
        labels = {}
    report = {"scene": config.scene_name, **propose_blocks(frames, labels, model)}
    path = config.output / "preparation" / "extrapolation_candidates.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    best = report["candidates"][0]
    print(f"Proposed {best['start']} through {best['end']} ({best['labeled_count']} labeled views)")
    print(f"Review {path} before freezing a manifest")


def rebuild_colmap(config: RunConfig) -> dict:
    from src.datasets.rebuild_colmap import rebuild_colmap as rebuild

    options = config.colmap
    if options.initialization != "training_only":
        raise ValueError("Set colmap.initialization to training_only and use a separate workspace")
    if config.split == "extrapolation" and config.extrapolation is None:
        raise ValueError("Record the reviewed extrapolation block and run make-split before rebuilding COLMAP")
    record = rebuild(
        config.scene, config.manifest, config.training_scene,
        matcher=options.matcher, threads=options.threads, overlap=options.overlap, review=config.extrapolation,
    )
    print(
        f"{config.training_scene}: {record['points3d']:,} points, "
        f"{len(record['train'])} training cameras and {len(record['test'])} held-out poses"
    )
    return record


def train(config: RunConfig) -> None:
    from src.training.trainer import train_scene

    output = config.output / "training"
    resume = config.resume and (output / "checkpoint.pt").is_file()
    initial_colmap = None
    if config.colmap.initialization == "training_only":
        initial_colmap = rebuild_colmap(config)["rebuilt_colmap_sha256"]
    else:
        from src.datasets.prepare import check_not_placeholder_sparse

        check_not_placeholder_sparse(config.scene, config.colmap.initialization)
        if config.split == "extrapolation":
            from src.datasets.colmap import read_frames
            from src.datasets.splits import read_reviewed_split

            read_reviewed_split(config.manifest, read_frames(config.scene / "sparse" / "0"), config.extrapolation)
    train_scene(
        config.training_scene, config.manifest, output, config.iterations, config.checkpoint_every,
        resume, training_only_colmap=initial_colmap,
    )


def render_colmap(config: RunConfig) -> None:
    from src.rendering.colmap import render_sparse_views

    if not (config.training_scene / "rebuild.json").is_file():
        raise ValueError("Run rebuild-colmap before rendering sparse held-out views")
    record = rebuild_colmap(config)
    output = config.output / "colmap_previews"
    render_sparse_views(config.training_scene / "sparse" / "0", record["test"], output)
    print(f"Rendered {len(record['test'])} sparse held-out views in {output}")


def verified_export(config: RunConfig) -> dict:
    package = config.output / "package"
    record = json.loads((package / "export.json").read_text())
    if Path(record["run"]["scene"]).resolve() != config.training_scene.resolve():
        raise ValueError("Existing export belongs to a different scene initialization")
    fingerprints = record["sha256"]
    if fingerprints["manifest"] != sha256(config.manifest):
        raise ValueError("Existing export belongs to a different manifest")
    checkpoint = config.output / "training" / "checkpoint.pt"
    if fingerprints["checkpoint"] != sha256(checkpoint):
        raise ValueError("Existing export belongs to a different checkpoint")
    return record


def export(config: RunConfig) -> None:
    from src.package.export import export_inria

    package = config.output / "package"
    if package.exists():
        verified_export(config)
        print(f"Reusing verified export in {package}")
        return
    export_inria(config.training_scene, config.manifest, config.output / "training", package)


def verify_render_metadata(config: RunConfig, metadata: dict, views: list[str], step: int) -> None:
    checkpoint = config.output / "training" / "checkpoint.pt"
    if (
        metadata["views"] != views
        or Path(metadata["checkpoint"]).resolve() != checkpoint.resolve()
        or metadata["checkpoint_step"] != step
    ):
        raise ValueError("Existing render output belongs to a different split or checkpoint")


def render_heldout(config: RunConfig) -> None:
    from src.rendering.views import render_heldout as render
    from src.validation.package import check_inventory

    record = verified_export(config)
    package = config.output / "package"
    path = package / "render_metadata.json"
    if path.is_file():
        metadata = json.loads(path.read_text())
        verify_render_metadata(config, metadata, record["run"]["test"], record["checkpoint_step"])
        if metadata["recover_occlusion"]:
            raise ValueError("Benchmark renders must use the fixed camera settings")
        if not metadata["failed_views"]:
            check_inventory(package / "depth", metadata["views"], ".npz")
            check_inventory(package / "renders", metadata["views"], ".png")
            print(f"Reusing held-out renders in {package}")
            return
    render(config.training_scene, config.manifest, config.output / "training", package)


def cache_training_depth(config: RunConfig) -> None:
    from src.rendering.views import render_heldout as render
    from src.validation.package import check_inventory

    record = verified_export(config)
    cache = config.output / "training_depth"
    if cache.exists():
        metadata = json.loads((cache / "metadata.json").read_text())
        verify_render_metadata(config, metadata, record["run"]["train"], record["checkpoint_step"])
        check_inventory(cache, metadata["views"], ".npz", sidecars={"metadata.json"})
        print(f"Reusing verified depth cache in {cache}")
        return
    render(
        config.training_scene, config.manifest, config.output / "training", config.output,
        training_depth_only=True,
    )


def device(config: RunConfig):
    import torch

    if config.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config.device)


def coverage(config: RunConfig) -> None:
    from src.visibility.coverage import check_depth_inputs, derive_coverage

    record = verified_export(config)
    package = config.output / "package"
    cache = config.output / "training_depth"
    if (package / "coverage").exists() and (package / "distance.json").is_file():
        check_depth_inputs(package, cache, {key: record["run"][key] for key in ("train", "test")})
        check(config)
        return
    derive_coverage(package, config.manifest, cache, device(config))


def check(config: RunConfig) -> None:
    from src.validation.package import validate_package

    result = validate_package(config.output / "package", config.manifest, config.lift_views)
    print(f"Geometry package passed: {len(result.test)} held-out views, {result.gaussian_count:,} Gaussians")
    if result.lift_views_checked is None:
        print("LIFT split unverified: no input-view log supplied")
    else:
        print(f"LIFT used only training views ({result.lift_views_checked} unique filenames)")


def acceptance(config: RunConfig) -> None:
    from src.validation.acceptance import run_acceptance

    verified_export(config)
    target = config.output / "acceptance"
    package = config.output / "package"
    report_file = target / "acceptance.json"
    if report_file.is_file():
        report = json.loads(report_file.read_text())
        if (
            Path(report["package"]) != package.resolve()
            or (report["gsplat_vs_inria"] is not None) != config.compare_renderers
        ):
            raise ValueError("Existing acceptance report uses different inputs or settings")
        if not report["coverage_controls"]["passed"] or not report["reprojection"]["passed"]:
            raise ValueError(f"Existing acceptance report recorded failed checks: {report_file}")
        if config.lift_views is not None:
            check(config)
        print(f"Reusing acceptance report in {target}")
        return
    run_acceptance(
        package, config.manifest, config.training_scene, config.output / "training_depth", target,
        device(config), config.output / "training" if config.compare_renderers else None,
        config.lift_views,
    )


def depth_previews(config: RunConfig) -> None:
    from src.rendering.previews import convert_depth

    convert_depth(config.output / "package" / "depth", config.output / "depth_previews")


def render_previews(config: RunConfig) -> None:
    from src.rendering.views import render_heldout as render

    selected = config.preview_train_views
    render(
        config.training_scene, config.manifest, config.output / "training", config.output / "render_previews",
        train_views=list(selected) if selected is not None else None,
        all_views=config.preview_all_views, recover_occlusion=config.preview_recover_occlusion,
    )
