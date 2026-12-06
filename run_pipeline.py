"""Run a full geometry pipeline or an individual stage."""

import argparse
import subprocess
import sys
from pathlib import Path
from zipfile import BadZipFile

from plyfile import PlyParseError
from yaml import YAMLError

from src.config import RunConfig, load_config
from src import workflow

STAGES = {
    "preflight": workflow.preflight,
    "propose-split": workflow.propose_split,
    "make-split": workflow.make_split,
    "prepare": workflow.prepare,
    "rebuild-colmap": workflow.rebuild_colmap,
    "render-colmap": workflow.render_colmap,
    "train": workflow.train,
    "export": workflow.export,
    "render-heldout": workflow.render_heldout,
    "cache-training-depth": workflow.cache_training_depth,
    "coverage": workflow.coverage,
    "check": workflow.check,
    "acceptance": workflow.acceptance,
    "depth-previews": workflow.depth_previews,
    "render-previews": workflow.render_previews,
}

PIPELINE_STAGES = (
    "preflight",
    "prepare",
    "train",
    "export",
    "render-heldout",
    "cache-training-depth",
    "coverage",
    "check",
    "acceptance",
)


def run_pipeline(config_path: Path, config: RunConfig) -> None:
    script = Path(__file__).resolve()
    for stage in PIPELINE_STAGES:
        print(f"\n{config.scene_name} | {config.split} | {stage}", flush=True)
        # Give each stage its own process so its CUDA resources are released on exit.
        result = subprocess.run([
            sys.executable, str(script), "--config", str(config_path), "--stage", stage,
        ])
        if result.returncode != 0:
            raise SystemExit(f"Geometry run stopped at {stage}")


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to the run YAML")
    parser.add_argument("--stage", choices=STAGES, help="Run only the selected stage")
    options = parser.parse_args(args)

    try:
        config_path = options.config.absolute()
        config = load_config(config_path)
        if options.stage is None:
            run_pipeline(config_path, config)
        else:
            STAGES[options.stage](config)
    except (AssertionError, BadZipFile, ImportError, KeyError, OSError, PlyParseError, RuntimeError,
            TypeError, ValueError, YAMLError) as error:
        raise SystemExit(f"{options.stage or 'Pipeline'} failed: {error}") from error


if __name__ == "__main__":
    main()
