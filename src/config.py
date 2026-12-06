"""Load the settings for one scene and one split."""

from dataclasses import dataclass
from pathlib import Path

import yaml


SPLIT_IDS = {"interpolation": "interp", "extrapolation": "extrap"}


@dataclass(frozen=True)
class ColmapConfig:
    initialization: str
    matcher: str
    threads: int
    overlap: int


@dataclass(frozen=True)
class ExtrapolationReview:
    start: str
    end: str
    reviewed_by: str


@dataclass(frozen=True)
class RunConfig:
    dataset: str
    scene_name: str
    split: str
    dataset_root: Path
    workspace: Path
    manifest: Path
    iterations: int
    checkpoint_every: int
    resume: bool
    compare_renderers: bool
    device: str
    lift_views: Path | None
    preview_train_views: tuple[str, ...] | None
    preview_all_views: bool
    preview_recover_occlusion: bool
    colmap: ColmapConfig
    extrapolation: ExtrapolationReview | None = None

    @property
    def scene(self) -> Path:
        return self.dataset_root / self.scene_name

    @property
    def output(self) -> Path:
        return self.workspace / self.dataset / self.scene_name / self.split

    @property
    def training_scene(self) -> Path:
        if self.colmap.initialization == "training_only":
            return self.output / "colmap_training_only"
        return self.scene


def section(value, allowed: set[str], label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a YAML mapping")
    unknown = value.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown {label} keys: {sorted(map(str, unknown))}")
    return value


def load_config(path: Path) -> RunConfig:
    values = section(
        yaml.safe_load(path.read_text(encoding="utf-8")),
        {"project_root", "dataset", "scene", "split", "dataset_root", "workspace",
         "manifest", "training", "acceptance", "diagnostics", "device", "colmap", "extrapolation"},
        "config",
    )
    project = (path.resolve().parent / values.get("project_root", ".")).resolve()
    dataset, scene, split = (values[key] for key in ("dataset", "scene", "split"))
    for name in (dataset, scene):
        if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Dataset and scene must be directory names")
    if split not in SPLIT_IDS:
        raise ValueError("Split must be interpolation or extrapolation")
    review = None
    if "extrapolation" in values:
        fields = {"start", "end", "reviewed_by"}
        data = section(values["extrapolation"], fields, "extrapolation")
        if split != "extrapolation" or data.keys() != fields or any(
            not isinstance(value, str) or not value.strip() for value in data.values()
        ):
            raise ValueError("Extrapolation review requires start, end, and reviewed_by for an extrapolation run")
        review = ExtrapolationReview(data["start"], data["end"], data["reviewed_by"])

    training = section(values.get("training", {}), {"iterations", "checkpoint_every", "resume"}, "training")
    acceptance = section(values.get("acceptance", {}), {"compare_renderers", "lift_views"}, "acceptance")
    diagnostics = section(values.get("diagnostics", {}), {"train_views", "all_views", "recover_occlusion"}, "diagnostics")
    colmap = section(values.get("colmap", {}), {"initialization", "matcher", "threads", "overlap"}, "colmap")
    initialization = colmap.get("initialization", "supplied")
    matcher = colmap.get("matcher", "sequential")
    threads = colmap.get("threads", 2)
    overlap = colmap.get("overlap", 10)
    if initialization not in ("supplied", "training_only") or matcher not in ("sequential", "exhaustive"):
        raise ValueError("Choose supplied or training_only initialization and sequential or exhaustive matching")
    if any(type(value) is not int or value < 1 for value in (threads, overlap)):
        raise ValueError("COLMAP threads and overlap must be positive integers")
    iterations = training.get("iterations", 30_000)
    interval = training.get("checkpoint_every", 1000)
    if any(type(value) is not int or value <= 0 for value in (iterations, interval)):
        raise ValueError("Training iterations and checkpoint interval must be positive integers")
    resume = training.get("resume", True)
    compare_renderers = acceptance.get("compare_renderers", True)
    if type(resume) is not bool or type(compare_renderers) is not bool:
        raise ValueError("resume and compare_renderers must be YAML booleans")
    device = values.get("device", "auto")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be auto, cpu, or cuda")

    manifest = Path("splits") / dataset / scene / f"{SPLIT_IDS[split]}.json"
    lift_views = acceptance.get("lift_views")
    train_views = diagnostics.get("train_views")
    if train_views is not None and (
        not isinstance(train_views, list) or not train_views
        or not all(isinstance(name, str) and name for name in train_views)
        or len(set(train_views)) != len(train_views)
    ):
        raise ValueError("diagnostics.train_views must be a nonempty list of unique filenames")
    all_views = diagnostics.get("all_views", False)
    recover_occlusion = diagnostics.get("recover_occlusion", False)
    if type(all_views) is not bool or type(recover_occlusion) is not bool or (all_views and train_views):
        raise ValueError("Use booleans for diagnostic options and choose one view selection")
    config = RunConfig(
        dataset, scene, split,
        (project / values["dataset_root"]).resolve(),
        (project / values["workspace"]).resolve(),
        (project / values.get("manifest", manifest)).resolve(),
        iterations, interval, resume, compare_renderers, device,
        (project / lift_views).resolve() if lift_views is not None else None,
        tuple(train_views) if train_views is not None else None, all_views, recover_occlusion,
        ColmapConfig(initialization, matcher, threads, overlap),
        review,
    )
    if config.output.resolve().is_relative_to(config.dataset_root):
        raise ValueError("Outputs must be outside the source dataset")
    return config
