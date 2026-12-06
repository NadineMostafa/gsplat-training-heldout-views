"""Train gsplat on a COLMAP scene using explicit filename lists."""

import fcntl
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np

from src.provenance import git_provenance
from src.training.data import TrainingData


def _estimate_scene_scale(data: TrainingData) -> float:
    centers = np.array([
        -frame.world_to_camera[:3, :3].T @ frame.world_to_camera[:3, 3]
        for frame in data.train.values()
    ])
    distances = np.linalg.norm(centers - np.median(centers, axis=0), axis=1)
    scene_scale = float(np.quantile(distances, 0.99))
    if scene_scale == 0:
        scene_scale = float(distances.max())
    if not np.isfinite(scene_scale) or scene_scale <= 0:
        raise ValueError("Training cameras must span a nonzero spatial extent")
    return scene_scale


def run_training(
    data: TrainingData, steps: int, output_dir: Path, checkpoint_every: int, resume: bool,
    *, training_only_colmap: dict[str, str] | None = None,
) -> None:
    import torch
    from gsplat import __version__ as gsplat_version
    from gsplat.strategy import DefaultStrategy
    from gsplat.strategy.ops import remove
    from scipy.spatial import cKDTree
    from torch.nn import Parameter, ParameterDict

    from src.rendering.rasterize import render, save_preview
    from src.training.checkpoints import load_checkpoint, save_checkpoint
    from src.training.losses import PhotometricLoss, foreground_loss

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-capable PyTorch installation and GPU are required")
    torch.manual_seed(42)
    device = torch.device("cuda")
    training_gpu = torch.cuda.get_device_name(device)
    train_names = list(data.train)
    test_names = list(data.test)
    print(f"Loader selected {len(train_names)} train and {len(test_names)} test views", flush=True)

    scene_scale = _estimate_scene_scale(data)
    print(f"Training scene scale: {scene_scale:.6g}", flush=True)

    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=torch.float32)

    checkpoint = output_dir / "checkpoint.pt"
    config_path = output_dir / "run.json"
    strategy = DefaultStrategy()
    foreground_weight = 0.1
    config = {
        "scene": str(data.images.parent.resolve()),
        "scene_scale": scene_scale,
        "train": train_names, "test": test_names, "steps": steps, "seed": 42,
        "gsplat": gsplat_version, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "loss": "0.8 L1 + 0.2 (1 - SSIM)", "initialization": "supplied COLMAP sparse points",
        "max_sh_degree": 3,
        "sparse_foreground_weight": foreground_weight,
        "late_prune_every": strategy.refine_every,
        "late_prune_mode": "opacity_only",
    }
    if training_only_colmap is not None:
        config["initialization"] = "training-only triangulation with supplied COLMAP poses"
        config["initial_colmap_sha256"] = training_only_colmap
    if resume:
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in config.items()):
            raise ValueError(
                "Resume requires the same scene, split, software versions, total iterations, "
                "scene scale, training objective, and pruning mode. Use a fresh output directory for older runs."
            )
        saved = load_checkpoint(checkpoint, steps)
        if saved.get("config") != config:
            raise ValueError("Checkpoint configuration does not match the requested run")
        initial = {key: value.to(device) for key, value in saved["splats"].items()}
        start_step = saved["step"]
        print(f"Resuming after step {start_step}/{steps}", flush=True)
    else:
        if config_path.exists() or checkpoint.exists():
            raise ValueError("Use a fresh output directory or pass --resume")
        saved = None
        start_step = 0
        distances, _ = cKDTree(data.xyz).query(data.xyz, k=4)
        scales = tensor(np.sqrt((distances[:, 1:] ** 2).mean(axis=1))).clamp_min(1e-7)
        count = len(data.xyz)
        initial = {
            "means": tensor(data.xyz),
            "scales": scales.log()[:, None].repeat(1, 3),
            "quats": torch.rand(count, 4, device=device),
            "opacities": torch.full((count,), -2.1972246, device=device),
            "sh0": (tensor(data.rgb)[:, None, :] - 0.5) / 0.28209479177387814,
            "shN": torch.zeros(count, 15, 3, device=device),
        }
    splats = ParameterDict({key: Parameter(value) for key, value in initial.items()})
    del initial
    rates = {
        "means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3,
        "opacities": 5e-2, "sh0": 2.5e-3, "shN": 1.25e-4,
    }
    optimizers = {
        key: torch.optim.Adam([parameter], lr=rates[key], eps=1e-15)
        for key, parameter in splats.items()
    }
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1 / steps))
    strategy.check_sanity(splats, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)
    prior_segments = []
    if saved is not None:
        for key, optimizer in optimizers.items():
            optimizer.load_state_dict(saved["optimizers"][key])
        schedule.load_state_dict(saved["schedule"])
        state = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in saved["strategy"].items()
        }
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
        prior_segments = saved.get("training_segments", [])
        del saved
    else:
        with config_path.open("x", encoding="utf-8") as run_file:
            json.dump({**config, "gpu": training_gpu}, run_file, indent=2)

    training_source = git_provenance()
    segment_start = perf_counter()
    objective = PhotometricLoss(device)
    sparse_depth = {}
    for name, frame in data.train.items():
        samples = data.sparse_depth(name, frame)
        if samples.depths.size:
            sparse_depth[name] = (
                torch.as_tensor(samples.pixels, device=device), tensor(samples.depths),
            )
    epoch = []
    for step in range(start_step, steps):
        epoch_index, offset = divmod(step, len(train_names))
        if not epoch or offset == 0:
            epoch = random.Random(42 + epoch_index).sample(train_names, len(train_names))
        name = epoch[offset]
        target = tensor(data.training_image(name))[None] / 255
        degree = min(step // 1000, 3)
        pixels, alpha, info = render(splats, data.train[name], degree, "RGB+ED")
        strategy.step_pre_backward(splats, optimizers, state, step, info)
        loss = objective(pixels[..., :3], target)
        if name in sparse_depth:
            xy, reference = sparse_depth[name]
            loss = loss + foreground_weight * foreground_loss(
                pixels[..., 3], alpha[..., 0], xy, reference,
            )
        if not loss.isfinite():
            raise RuntimeError(f"Non-finite training loss at step {step + 1}")
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        schedule.step()
        strategy.step_post_backward(splats, optimizers, state, step, info, packed=True)
        if step >= strategy.refine_stop_iter and (
            (step + 1) % strategy.refine_every == 0 or step + 1 == steps
        ):
            with torch.no_grad():
                # Keep large splats once densification can no longer replace them.
                discard = splats["opacities"].sigmoid() < strategy.prune_opa
                count = int(discard.sum().item())
                if 0 < count < len(discard):
                    remove(splats, optimizers, state, discard)
                elif count:
                    raise RuntimeError("Late pruning rejected all splats")
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == steps:
            print(f"step {step + 1}/{steps}  loss {loss.item():.6f}", flush=True)

        if (step + 1) % checkpoint_every == 0 or step + 1 == steps:
            torch.cuda.synchronize(device)
            segment = {
                "source": training_source,
                "gpu": training_gpu,
                "start_step_exclusive": start_step,
                "end_step_inclusive": step + 1,
                "elapsed_wall_seconds": perf_counter() - segment_start,
            }
            save_checkpoint(checkpoint, {
                "config": config, "step": step + 1, "sh_degree": degree,
                "splats": splats.state_dict(),
                "optimizers": {key: opt.state_dict() for key, opt in optimizers.items()},
                "schedule": schedule.state_dict(), "strategy": state,
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device),
                "training_segments": [*prior_segments, segment],
            })
            print(f"Saved checkpoint at step {step + 1}", flush=True)
        del pixels, alpha, info, loss, target

    del splats, optimizers, schedule, state
    saved = load_checkpoint(checkpoint, steps)
    preview_splats = {key: value.to(device) for key, value in saved["splats"].items()}
    degree = saved["sh_degree"]
    del saved
    name = test_names[0]
    frame = data.test[name]
    _, preview = save_preview(
        preview_splats, name, frame, degree, output_dir, data.sparse_depth(name, frame),
    )
    print(f"Rendered {name}: {preview.valid_depth_pixels} valid depth pixels "
          f"({', '.join(preview.warnings) or 'OK'})", flush=True)


def train_scene(
    scene: Path, manifest: Path, output_dir: Path, iterations: int,
    checkpoint_every: int, resume: bool, *, training_only_colmap: dict[str, str] | None = None,
) -> None:
    if min(iterations, checkpoint_every) < 1:
        raise ValueError("Training iterations and checkpoint interval must be positive")
    if output_dir.resolve().is_relative_to(scene.resolve()):
        raise ValueError("Training output must be outside the source scene")
    data = TrainingData(scene, manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another trainer is using this output directory") from error
        run_training(
            data, iterations, output_dir, checkpoint_every, resume,
            training_only_colmap=training_only_colmap,
        )
