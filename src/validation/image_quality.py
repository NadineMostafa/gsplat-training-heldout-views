"""Compare held-out renders against their original RGB frames."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.provenance import sha256
from src.validation.package import GeometryPackage


def open_rgb(path: Path, width: int, height: int) -> Image.Image:
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (width, height):
            raise ValueError(f"Expected calibrated RGB at {path}")
        return image.copy()


@torch.no_grad()
def rgb_quality(package: Path, images: Path, geometry: GeometryPackage, device: torch.device) -> dict:
    import lpips

    model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    metadata = package / "export.json"
    hashes = json.loads(metadata.read_text())["sha256"]["rgb"] if metadata.is_file() else {}
    rows = []
    for name in geometry.test:
        view = Path(name).stem
        frame = geometry.frames[name]
        original_path = images / name
        if hashes and sha256(original_path) != hashes[name]:
            raise ValueError(f"Original RGB does not match export.json: {original_path}")
        original = open_rgb(original_path, frame.width, frame.height)
        render = open_rgb(package / "renders" / f"{view}.png", frame.width, frame.height)
        original_tensor = torch.as_tensor(np.array(original), device=device).permute(2, 0, 1)[None] / 255
        render_tensor = torch.as_tensor(np.array(render), device=device).permute(2, 0, 1)[None] / 255
        mse = (original_tensor - render_tensor).square().mean().item()
        perceptual = model(original_tensor, render_tensor, normalize=True).item()
        if not np.isfinite(perceptual):
            raise ValueError(f"Non-finite LPIPS for {name}")
        rows.append({"filename": name, "psnr_db": float(-10 * np.log10(mse)) if mse else "inf", "lpips": perceptual})

    scores = [float(row["psnr_db"]) for row in rows]
    return {
        "lpips_backbone": "alex",
        "mean_psnr_db": float(np.mean(scores)) if all(np.isfinite(scores)) else "inf",
        "mean_lpips": float(np.mean([row["lpips"] for row in rows])),
        "views": rows,
    }

