"""Keep the latest completed training step available for recovery."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


VERSION = 1


def save_checkpoint(path: Path, state: dict) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as file:
            temporary = Path(file.name)
            torch.save({"version": VERSION, **state}, file)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path, steps: int) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != VERSION:
        raise ValueError("Checkpoint does not contain compatible resumable training state")
    if not 0 < state["step"] <= steps:
        raise ValueError("Checkpoint step is outside the requested training schedule")
    return state


def load_completed_run(
    run_dir: Path, scene: Path, train_names: list[str], test_names: list[str],
) -> tuple[dict, dict]:
    config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if config["scene"] != str(scene.resolve()):
        raise ValueError("Scene path does not match the training run")
    if config["train"] != train_names or config["test"] != test_names:
        raise ValueError("Manifest does not match the training run")

    steps = config["steps"]
    saved = load_checkpoint(run_dir / "checkpoint.pt", steps)
    if saved["step"] != steps:
        raise ValueError(f"Checkpoint stopped at step {saved['step']} of {steps}")
    if any(config.get(key) != value for key, value in saved["config"].items()):
        raise ValueError("Checkpoint configuration does not match run.json")
    return config, saved
