"""Check the native image inventory and prepare annotation previews."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from src.cameras import Frame


def check_images(image_dir: Path, frames: dict[str, Frame]) -> None:
    files = {
        path.name for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    if files != frames.keys():
        raise ValueError(
            f"Image inventory mismatch. Missing: {sorted(frames.keys() - files)}. "
            f"Unregistered: {sorted(files - frames.keys())}."
        )
    if len({Path(name).stem for name in frames}) != len(frames):
        raise ValueError("Frame stems must be unique for artifact naming")
    for name, frame in frames.items():
        if frame.height > 1080:
            raise ValueError(f"{name} exceeds the 1080 px cap and requires resizing")
        with Image.open(image_dir / name) as image:
            image.load()
            if image.mode != "RGB" or image.size != (frame.width, frame.height):
                raise ValueError(f"RGB mode or camera dimensions mismatch: {name}")


def read_annotations(label_dir: Path, frames: dict[str, Frame]) -> dict[str, tuple[Path, dict]]:
    annotations = {}
    for path in sorted(label_dir.glob("frame_*.json")):
        label = json.loads(path.read_text(encoding="utf-8"))
        info = label["info"]
        name = info["name"]
        if name not in frames or name in annotations or path.stem != Path(name).stem:
            raise ValueError(f"Invalid or duplicate annotation reference: {path}")
        frame = frames[name]
        if (info["width"], info["height"]) != (frame.width, frame.height):
            raise ValueError(f"Label dimensions mismatch: {name}")
        annotations[name] = (path, label)
    if not annotations:
        raise ValueError(f"No annotations found in {label_dir}")
    return annotations


def annotation_previews(
    label_dir: Path, image_dir: Path, frames: dict[str, Frame]
) -> dict[str, Image.Image]:
    previews = {}
    for name, (path, label) in read_annotations(label_dir, frames).items():
        frame = frames[name]
        with Image.open(label_dir / name) as paired_image:
            paired_image.load()
            if paired_image.size != (frame.width, frame.height):
                raise ValueError(f"Paired label image dimensions mismatch: {name}")

        with Image.open(image_dir / name) as image:
            preview = image.copy()
        draw = ImageDraw.Draw(preview)
        for obj in label["objects"]:
            polygon = [tuple(point) for point in obj["segmentation"]]
            if len(polygon) < 3 or not all(
                0 <= x <= frame.width and 0 <= y <= frame.height for x, y in polygon
            ):
                raise ValueError(f"Invalid polygon coordinates: {path}")
            draw.polygon(polygon, outline="cyan", width=2)
        previews[name] = preview

    return previews
