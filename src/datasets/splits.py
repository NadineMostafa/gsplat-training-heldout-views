"""Build and validate interpolation and extrapolation split manifests."""

import json
import re
from collections.abc import Iterable
from pathlib import Path

from src.config import ExtrapolationReview


def read_split(manifest: Path, filenames: Iterable[str]) -> dict[str, list[str]]:
    split = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(split, dict) or set(split) != {"train", "test"}:
        raise ValueError("Expected a manifest with train and test lists")
    for key in ("train", "test"):
        names = split[key]
        if (
            not isinstance(names, list) or not names
            or not all(isinstance(name, str) for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(f"Expected a nonempty list of unique {key} filenames")
    train, test = set(split["train"]), set(split["test"])
    if train & test or train | test != set(filenames):
        raise ValueError("Train and test must be a disjoint partition of registered frames")
    return split


def interpolation_split(
    filenames: Iterable[str], labeled: Iterable[str]
) -> dict[str, list[str]]:
    ordered = sorted(filenames)
    labels = set(labeled)
    if len(ordered) != len(set(ordered)) or not labels.issubset(ordered):
        raise ValueError("Expected unique frames and registered labeled filenames")

    held_out = set(ordered[::8]) | labels
    train = [name for name in ordered if name not in held_out]
    test = [name for name in ordered if name in held_out]
    if not train or not test:
        raise ValueError("Interpolation requires both train and test frames")
    return {"train": train, "test": test}


def capture_order(filenames: Iterable[str]) -> list[str]:
    by_id = {}
    for name in filenames:
        match = re.fullmatch(r"frame_(\d+)\.[^.]+", name)
        if match is None:
            raise ValueError(f"Expected a numeric frame ID (frame_<digits>.<ext>): {name}")
        frame_id = int(match[1])
        if frame_id in by_id:
            raise ValueError(f"Duplicate capture frame ID: {name}")
        by_id[frame_id] = name
    return [by_id[frame_id] for frame_id in sorted(by_id)]


def block_length(frame_count: int) -> int:
    length = (frame_count + 4) // 8
    if not 0 < length < frame_count:
        raise ValueError("Extrapolation requires enough frames for a nonempty train and test split")
    return length


def reviewed_split(
    filenames: Iterable[str], review: ExtrapolationReview | None,
) -> dict[str, list[str]]:
    if review is None:
        raise ValueError("Run propose-split and record the reviewed block and reviewer in extrapolation config")
    ordered = capture_order(filenames)
    if review.start not in ordered or review.end not in ordered:
        raise ValueError("Extrapolation start and end must be registered image filenames with extensions")
    start, end = ordered.index(review.start), ordered.index(review.end)
    length = block_length(len(ordered))
    if end - start + 1 != length:
        raise ValueError(f"The inclusive extrapolation block must contain {length} consecutive registered frames")
    return {"train": ordered[:start] + ordered[end + 1:], "test": ordered[start:end + 1]}


def read_reviewed_split(
    manifest: Path, filenames: Iterable[str], review: ExtrapolationReview | None,
) -> dict[str, list[str]]:
    frames = list(filenames)
    expected = reviewed_split(frames, review)
    split = read_split(manifest, frames)
    if split != expected:
        raise ValueError("Manifest differs from the reviewed extrapolation block or capture order")
    return split
