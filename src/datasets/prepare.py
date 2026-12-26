"""Validate dataset inputs against the selected split manifest."""

import json
from dataclasses import asdict
from pathlib import Path

from src.provenance import sha256
from src.config import ExtrapolationReview
from src.datasets.colmap import read_frames
from src.datasets.lerf_ovs import annotation_previews, check_images
from src.datasets.splits import interpolation_split, read_reviewed_split, read_split, reviewed_split


def prepare_lerf_ovs(
    scene: Path, manifest: Path, split_name: str, output: Path, *, create_manifest: bool = False,
    review: ExtrapolationReview | None = None,
) -> None:
    frames = read_frames(scene / "sparse" / "0")
    images = scene / "images"
    check_images(images, frames)
    previews = annotation_previews(scene.parent / "label" / scene.name, images, frames)
    if create_manifest:
        if manifest.is_relative_to(scene.parent):
            raise ValueError("Write the manifest outside the dataset")
        split = (
            reviewed_split(frames, review) if split_name == "extrapolation"
            else interpolation_split(frames, previews)
        )
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("x", encoding="utf-8") as file:
            json.dump(split, file, indent=2)
            file.write("\n")
    elif split_name == "extrapolation":
        split = read_reviewed_split(manifest, frames, review)
    else:
        split = read_split(manifest, frames)
    if split_name == "interpolation" and split != interpolation_split(frames, previews):
        raise ValueError("Manifest differs from the LERF-OVS interpolation rule")

    overlay_dir = output / "annotation_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    for name, preview in previews.items():
        preview.save(overlay_dir / f"{Path(name).stem}.png")
    if split_name == "extrapolation" and review is not None:
        labeled_test = [name for name in split["test"] if name in previews]
        record = {
            **asdict(review),
            "manifest_sha256": sha256(manifest),
            "train_count": len(split["train"]),
            "test_count": len(split["test"]),
            "labeled_test_count": len(labeled_test),
            "labeled_test": labeled_test,
        }
        (output / "split_review.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{scene.name}/{split_name}: {len(split['train'])} train, {len(split['test'])} test")


def check_not_placeholder_sparse(scene: Path, colmap_initialization: str) -> None:
    metadata_path = scene / "adapter_metadata.json"
    if not metadata_path.is_file():
        return
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if meta.get("sparse_points_type") == "placeholder" and colmap_initialization != "training_only":
        raise ValueError(
            "Scenes staged with placeholder sparse/0 points require "
            "colmap.initialization: training_only to prevent training without triangulated points"
        )


def prepare_replica(
    scene: Path, manifest: Path, split_name: str, output: Path, *, create_manifest: bool = False,
    review: ExtrapolationReview | None = None, colmap_initialization: str = "training_only",
) -> None:
    check_not_placeholder_sparse(scene, colmap_initialization)
    frames = read_frames(scene / "sparse" / "0")
    images = scene / "images"
    check_images(images, frames)

    label_dir = scene.parent / "label" / scene.name
    has_labels = label_dir.is_dir() and any(label_dir.glob("frame_*.json"))
    previews = annotation_previews(label_dir, images, frames) if has_labels else {}

    if create_manifest:
        if manifest.is_relative_to(scene.parent):
            raise ValueError("Write the manifest outside the dataset")
        split = (
            reviewed_split(frames, review) if split_name == "extrapolation"
            else interpolation_split(frames, previews)
        )
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("x", encoding="utf-8") as file:
            json.dump(split, file, indent=2)
            file.write("\n")
    elif split_name == "extrapolation":
        split = read_reviewed_split(manifest, frames, review)
    else:
        split = read_split(manifest, frames)
    if split_name == "interpolation" and split != interpolation_split(frames, previews):
        raise ValueError("Manifest differs from the Replica interpolation rule")

    if previews:
        overlay_dir = output / "annotation_overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        for name, preview in previews.items():
            preview.save(overlay_dir / f"{Path(name).stem}.png")
    if split_name == "extrapolation" and review is not None:
        labeled_test = [name for name in split["test"] if name in previews]
        record = {
            **asdict(review),
            "manifest_sha256": sha256(manifest),
            "train_count": len(split["train"]),
            "test_count": len(split["test"]),
            "labeled_test_count": len(labeled_test),
            "labeled_test": labeled_test,
        }
        output.mkdir(parents=True, exist_ok=True)
        (output / "split_review.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{scene.name}/{split_name}: {len(split['train'])} train, {len(split['test'])} test")
