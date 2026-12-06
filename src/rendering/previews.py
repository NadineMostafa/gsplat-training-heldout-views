"""Convert rendered depth arrays to grayscale JPEG previews."""

from pathlib import Path

import numpy as np
from PIL import Image


def load_depth(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        depth = archive["depth"]
    if depth.ndim != 2 or depth.size == 0 or depth.dtype.kind != "f":
        raise ValueError(f"{path.name} must contain a nonempty 2D floating-point depth array")
    return depth


def valid_depth(depth: np.ndarray) -> np.ndarray:
    return np.isfinite(depth) & (depth > 0)


def convert_depth(depth_dir: Path, output_dir: Path) -> None:
    paths = sorted(depth_dir.glob("*.npz"))
    if not paths:
        raise ValueError(f"No depth NPZ files found in {depth_dir}")

    samples = []
    for path in paths:
        depth = load_depth(path)
        valid = depth[valid_depth(depth)]
        stride = max(1, (valid.size + 8191) // 8192)
        if valid.size:
            samples.append(valid[::stride])
    near, far = np.percentile(np.concatenate(samples), [2, 98]) if samples else (0.0, 0.0)

    output_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        depth = load_depth(path)
        valid = valid_depth(depth)
        gray = np.zeros(depth.shape, dtype=np.uint8)
        if far > near:
            values = np.clip(depth[valid], near, far)
            gray[valid] = np.rint(32 + 223 * (far - values) / (far - near)).astype(np.uint8)
        else:
            gray[valid] = 255
        Image.fromarray(gray).save(output_dir / f"{path.stem}.jpg", quality=95)
    print(f"Wrote {len(paths)} depth previews to {output_dir} (near={near:.4g}, far={far:.4g})")
