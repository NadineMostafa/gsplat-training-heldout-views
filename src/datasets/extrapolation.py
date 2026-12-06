"""Rank candidate LERF-OVS extrapolation blocks using COLMAP tracks."""

from collections.abc import Iterable

import numpy as np
import pycolmap

from src.cameras import Frame, camera_center
from src.datasets.splits import block_length, capture_order


def propose_blocks(
    frames: dict[str, Frame], labeled: Iterable[str], model: pycolmap.Reconstruction,
) -> dict:
    ordered = capture_order(frames)
    length = block_length(len(ordered))
    labels = set(labeled)
    observations = {}
    for image_id in model.reg_image_ids():
        image = model.images[image_id]
        observations[image.name] = {point.point3D_id for point in image.points2D if point.has_point3D()}
    first, last = {}, {}
    for index, name in enumerate(ordered):
        for point_id in observations[name]:
            first.setdefault(point_id, index)
            last[point_id] = index
    first_seen = [np.array([first[p] for p in observations[name]], dtype=np.int64) for name in ordered]
    last_seen = [np.array([last[p] for p in observations[name]], dtype=np.int64) for name in ordered]

    centers = np.stack([camera_center(frames[name]) for name in ordered])
    distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    candidates = []
    for start in range(len(ordered) - length + 1):
        stop = start + length
        train = sorted([*range(start), *range(stop, len(ordered))], key=ordered.__getitem__)
        overlaps = []
        test_views = []
        for i in range(start, stop):
            outside = (first_seen[i] < start) | (last_seen[i] >= stop)
            overlap = float(outside.mean()) if outside.size else 0.0
            overlaps.append(overlap)
            nearest = train[int(distances[i, train].argmin())]
            test_views.append({
                "name": ordered[i],
                "labeled": ordered[i] in labels,
                "sparse_track_overlap": overlap,
                "nearest_training_camera": ordered[nearest],
                "center_distance": float(distances[i, nearest]),
            })
        labeled_views = [name for name in ordered[start:stop] if name in labels]
        candidates.append({
            "start": ordered[start],
            "end": ordered[stop - 1],
            "start_index": start,
            "labeled_count": len(labeled_views),
            "labeled_views": labeled_views,
            "mean_sparse_track_overlap": float(np.mean(overlaps)),
            "median_center_distance": float(np.median([view["center_distance"] for view in test_views])),
            "test_views": test_views,
        })
    candidates.sort(key=lambda item: (-item["labeled_count"], -item["mean_sparse_track_overlap"], item["start_index"]))
    return {
        "train_count": len(ordered) - length,
        "test_count": length,
        "trajectory": [
            {
                "name": name,
                "center": centers[i].tolist(),
                "distance_from_previous": float(distances[i - 1, i]) if i else None,
            }
            for i, name in enumerate(ordered)
        ],
        "candidates": candidates,
    }
