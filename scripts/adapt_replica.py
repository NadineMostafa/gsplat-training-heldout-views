#!/usr/bin/env python3
"""Adapt a raw facebookresearch/replica-dataset scene into a staged COLMAP scene.

Uses Habitat-Sim to render a smooth walkthrough camera trajectory from Replica's
3D meshes and writes pure-Python COLMAP text calibration files (zero dependency on
pycolmap, torch, or gsplat), optional 2D semantic polygon labels, and provenance
metadata. The staged sparse/0 model intentionally contains only camera intrinsics,
exact OpenCV world-to-camera poses, and placeholder 3D points so that the pipeline's
`training_only` COLMAP rebuild triangulates 3D points strictly from training images
with zero held-out data leakage.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

# OpenGL (+X right, +Y up, -Z forward) <-> OpenCV/COLMAP (+X right, +Y down, +Z forward)
OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0])

MAX_PIPELINE_HEIGHT = 1080

DEFAULT_EXCLUDED_CLASSES = frozenset({
    "", "undefined", "void", "wall", "floor", "ceiling", "baseboard", "beam",
})


@dataclass(frozen=True)
class CameraPose:
    """Camera-to-world pose in Habitat-Sim OpenGL convention (+X right, +Y up, -Z forward)."""

    position: np.ndarray  # shape (3,), float64
    rotation_c2w_gl: np.ndarray  # shape (3, 3), float64, proper rotation matrix


def validate_scene_name(scene: str) -> str:
    if not isinstance(scene, str) or not scene or Path(scene).name != scene or scene in {".", ".."}:
        raise ValueError(f"Scene must be a single directory name, got: {scene!r}")
    return scene


def compute_pinhole_intrinsics(width: int, height: int, hfov_deg: float) -> tuple[float, float, float, float]:
    """Return (fx, fy, cx, cy) matching Habitat-Sim's pinhole projection."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}")
    if height > MAX_PIPELINE_HEIGHT:
        raise ValueError(
            f"Height {height} exceeds pipeline limit of {MAX_PIPELINE_HEIGHT} px "
            "(enforced by check_images and TrainingData)"
        )
    if not (0.0 < hfov_deg < 180.0):
        raise ValueError(f"Horizontal FOV must be in (0, 180) degrees, got {hfov_deg}")
    focal = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    return float(focal), float(focal), width / 2.0, height / 2.0


def _validate_rotation(matrix: np.ndarray, label: str = "rotation") -> np.ndarray:
    rot = np.asarray(matrix, dtype=np.float64)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError(f"{label} must be a finite 3x3 matrix")
    det = float(np.linalg.det(rot))
    if not math.isclose(det, 1.0, abs_tol=1e-4) or not np.allclose(rot @ rot.T, np.eye(3), atol=1e-4):
        raise ValueError(f"{label} must be a proper orthonormal rotation matrix (det={det:.6g})")
    return rot


def habitat_to_colmap_w2c(position: np.ndarray, rotation_c2w_gl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert Habitat-Sim OpenGL c2w pose to COLMAP OpenCV w2c (qvec [qw,qx,qy,qz], tvec)."""
    pos = np.asarray(position, dtype=np.float64)
    if pos.shape != (3,) or not np.isfinite(pos).all():
        raise ValueError("Camera position must be a finite 3-vector")
    r_c2w_gl = _validate_rotation(rotation_c2w_gl, "rotation_c2w_gl")

    r_w2c = OPENGL_TO_OPENCV @ r_c2w_gl.T
    t_w2c = -(r_w2c @ pos)

    # scipy returns [qx, qy, qz, qw]; COLMAP uses scalar-first [qw, qx, qy, qz].
    quat_xyzw = Rotation.from_matrix(r_w2c).as_quat()
    qvec = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)
    qvec /= np.linalg.norm(qvec)
    if qvec[0] < 0:
        qvec = -qvec
    return qvec, t_w2c


def colmap_w2c_to_habitat_c2w(qvec: np.ndarray, tvec: np.ndarray) -> CameraPose:
    """Inverse of habitat_to_colmap_w2c for round-trip verification and pose loading."""
    q = np.asarray(qvec, dtype=np.float64)
    t = np.asarray(tvec, dtype=np.float64)
    r_w2c = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    r_c2w_gl = r_w2c.T @ OPENGL_TO_OPENCV
    position = -(r_w2c.T @ t)
    return CameraPose(position=position, rotation_c2w_gl=r_c2w_gl)


def c2w_cv_to_habitat_pose(c2w_cv: np.ndarray) -> CameraPose:
    """Convert an OpenCV 4x4 c2w matrix (e.g., NICE-SLAM / Semantic-NeRF traj.txt) to Habitat OpenGL c2w."""
    mat = np.asarray(c2w_cv, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError("Expected a finite 4x4 camera-to-world matrix")
    r_c2w_cv = _validate_rotation(mat[:3, :3], "c2w_cv[:3, :3]")
    r_c2w_gl = r_c2w_cv @ OPENGL_TO_OPENCV
    return CameraPose(position=mat[:3, 3].copy(), rotation_c2w_gl=r_c2w_gl)


def look_at_gl(eye: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
    """Construct a right-handed OpenGL camera-to-world rotation looking from eye toward target."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64) if up is None else np.asarray(up, dtype=np.float64)

    forward = target - eye
    norm = float(np.linalg.norm(forward))
    if norm < 1e-8:
        return np.eye(3, dtype=np.float64)
    forward /= norm

    # OpenGL camera looks down -Z, so z_axis = -forward.
    z_axis = -forward
    x_axis = np.cross(forward, world_up)
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm < 1e-6:
        fallback_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_axis = np.cross(forward, fallback_up)
        x_norm = float(np.linalg.norm(x_axis))
    x_axis /= x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def resample_polyline(points: np.ndarray, num_samples: int, *, closed: bool = True) -> np.ndarray:
    """Resample a 3D polyline at uniform arc length."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError("Polyline requires at least two 3D points")
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2")

    path = np.vstack([pts, pts[0:1]]) if closed else pts
    diffs = np.diff(path, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    keep = seg_lengths > 1e-8
    if not np.any(keep):
        raise ValueError("Polyline has zero total arc length")

    # Remove consecutive duplicate vertices.
    filtered = [path[0]]
    for idx, is_valid in enumerate(keep):
        if is_valid:
            filtered.append(path[idx + 1])
    path = np.asarray(filtered, dtype=np.float64)
    cumlen = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    total = float(cumlen[-1])
    if closed:
        targets = np.linspace(0.0, total, num_samples, endpoint=False)
    else:
        targets = np.linspace(0.0, total, num_samples, endpoint=True)

    resampled = np.empty((num_samples, 3), dtype=np.float64)
    for axis in range(3):
        resampled[:, axis] = np.interp(targets, cumlen, path[:, axis])
    return resampled


def smooth_positions(points: np.ndarray, sigma: float = 2.0, *, closed: bool = True) -> np.ndarray:
    """Apply gentle Gaussian smoothing along a 3D trajectory."""
    pts = np.asarray(points, dtype=np.float64)
    if sigma <= 0 or len(pts) < 4:
        return pts.copy()
    mode = "wrap" if closed else "nearest"
    return gaussian_filter1d(pts, sigma=sigma, axis=0, mode=mode)


def load_trajectory_file(path: Path, frame_stride: int = 1) -> list[CameraPose]:
    """Load camera poses from a saved trajectory.json or NICE-SLAM/Semantic-NeRF traj.txt."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be a positive integer")
    if not path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {path}")

    poses: list[CameraPose] = []
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload["poses"] if isinstance(payload, dict) and "poses" in payload else payload
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"No poses found in trajectory JSON: {path}")
        for entry in entries:
            if "position" in entry and "rotation_c2w_gl" in entry:
                poses.append(CameraPose(
                    position=np.asarray(entry["position"], dtype=np.float64),
                    rotation_c2w_gl=_validate_rotation(entry["rotation_c2w_gl"]),
                ))
            elif "c2w_cv" in entry:
                poses.append(c2w_cv_to_habitat_pose(np.asarray(entry["c2w_cv"], dtype=np.float64)))
            else:
                raise ValueError(f"Unsupported pose schema in {path}")
    else:
        for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            values = [float(token) for token in stripped.split()]
            if len(values) != 16:
                raise ValueError(f"{path}:{line_no}: expected 16 floats per 4x4 c2w matrix, got {len(values)}")
            poses.append(c2w_cv_to_habitat_pose(np.asarray(values, dtype=np.float64).reshape(4, 4)))

    selected = poses[::frame_stride]
    if len(selected) < 2:
        raise ValueError(f"Trajectory has fewer than 2 frames after stride {frame_stride}")
    return selected


def save_trajectory_json(path: Path, poses: list[CameraPose], source: str) -> None:
    payload = {
        "convention": "habitat_opengl_c2w",
        "source": source,
        "num_frames": len(poses),
        "poses": [
            {
                "frame": f"frame_{idx:05d}.jpg",
                "position": pose.position.tolist(),
                "rotation_c2w_gl": pose.rotation_c2w_gl.tolist(),
            }
            for idx, pose in enumerate(poses, start=1)
        ],
    }
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_colmap_text_model(
    model_dir: Path,
    width: int,
    height: int,
    intrinsics: tuple[float, float, float, float],
    frames: list[tuple[str, np.ndarray, np.ndarray]],
    camera_positions: np.ndarray,
) -> None:
    """Write a pure-Python COLMAP text model (cameras.txt, images.txt, points3D.txt).

    Uses full float64 precision (:.17g) so pycolmap round-trips satisfy rebuild_colmap's
    atol=1e-9 pose preservation checks. Writes 4 finite placeholder points centered at
    the trajectory centroid (zero held-out image or depth leakage).
    """
    if not frames:
        raise ValueError("Cannot write COLMAP model with zero frames")
    fx, fy, cx, cy = intrinsics
    model_dir.mkdir(parents=True, exist_ok=True)

    cameras_lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        "# Number of cameras: 1",
        f"1 PINHOLE {width} {height} {fx:.17g} {fy:.17g} {cx:.17g} {cy:.17g}",
    ]
    (model_dir / "cameras.txt").write_text("\n".join(cameras_lines) + "\n", encoding="utf-8")

    images_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {len(frames)}, mean observations per image: 0",
    ]
    for image_id, (name, qvec, tvec) in enumerate(frames, start=1):
        qw, qx, qy, qz = (float(v) for v in qvec)
        tx, ty, tz = (float(v) for v in tvec)
        images_lines.append(
            f"{image_id} {qw:.17g} {qx:.17g} {qy:.17g} {qz:.17g} "
            f"{tx:.17g} {ty:.17g} {tz:.17g} 1 {name}"
        )
        images_lines.append("")  # Zero 2D feature observations
    (model_dir / "images.txt").write_text("\n".join(images_lines) + "\n", encoding="utf-8")

    # 4 non-coplanar placeholder points around the trajectory centroid.
    # Rejected by prepare_replica unless colmap.initialization == "training_only".
    centroid = np.mean(np.asarray(camera_positions, dtype=np.float64), axis=0)
    offsets = np.array([
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.0, 0.1],
        [-0.1, -0.1, -0.1],
    ], dtype=np.float64)
    points_lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
        "# Number of points: 4, mean track length: 0",
    ]
    for pt_id, offset in enumerate(offsets, start=1):
        x, y, z = centroid + offset
        points_lines.append(f"{pt_id} {x:.17g} {y:.17g} {z:.17g} 128 128 128 0")
    (model_dir / "points3D.txt").write_text("\n".join(points_lines) + "\n", encoding="utf-8")


def load_semantic_class_map(info_semantic_path: Path) -> dict[int, str]:
    """Parse Replica's habitat/info_semantic.json into {instance_id: class_name}."""
    data = json.loads(info_semantic_path.read_text(encoding="utf-8"))
    mapping: dict[int, str] = {}

    if isinstance(data.get("objects"), list):
        for obj in data["objects"]:
            obj_id = obj.get("id")
            class_name = obj.get("class_name")
            if isinstance(obj_id, int) and isinstance(class_name, str):
                mapping[obj_id] = class_name

    if not mapping and isinstance(data.get("classes"), list) and isinstance(data.get("id_to_label"), list):
        class_by_id = {
            entry["id"]: entry["name"]
            for entry in data["classes"]
            if isinstance(entry.get("id"), int) and isinstance(entry.get("name"), str)
        }
        for instance_id, class_id in enumerate(data["id_to_label"]):
            if isinstance(class_id, int) and class_id in class_by_id:
                mapping[instance_id] = class_by_id[class_id]

    return mapping


def extract_semantic_polygons(
    semantic_mask: np.ndarray,
    id_to_class: dict[int, str],
    *,
    exclude_classes: frozenset[str] = DEFAULT_EXCLUDED_CLASSES,
    min_area_px: int = 200,
    epsilon_ratio: float = 0.005,
) -> list[dict]:
    """Convert a 2D Replica instance mask into LERF-OVS-compatible polygon objects."""
    import cv2

    mask = np.asarray(semantic_mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D semantic mask, got shape {mask.shape}")
    height, width = mask.shape
    objects: list[dict] = []

    for raw_id in np.unique(mask):
        instance_id = int(raw_id)
        if instance_id <= 0:
            continue
        category = id_to_class.get(instance_id, "").strip()
        if category.lower() in exclude_classes:
            continue
        binary = (mask == instance_id).astype(np.uint8)
        if int(binary.sum()) < min_area_px:
            continue

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area_px:
                continue
            perimeter = float(cv2.arcLength(contour, closed=True))
            approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, closed=True)
            pts = approx.reshape(-1, 2)
            if len(pts) < 3:
                continue
            polygon = [
                [float(np.clip(x, 0, width)), float(np.clip(y, 0, height))]
                for x, y in pts
            ]
            objects.append({
                "category": category,
                "group": instance_id,
                "segmentation": polygon,
            })

    return objects


def write_label_annotation(
    label_dir: Path,
    image_name: str,
    rgb_array: np.ndarray,
    objects: list[dict],
    jpeg_quality: int = 95,
) -> None:
    """Write a paired LERF-OVS-schema label JSON and RGB image copy."""
    height, width = rgb_array.shape[:2]
    label_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_name).stem
    payload = {
        "info": {
            "name": image_name,
            "width": int(width),
            "height": int(height),
            "depth": 3,
            "note": "replica-habitat-sim",
        },
        "objects": objects,
    }
    (label_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    Image.fromarray(rgb_array).save(label_dir / image_name, quality=jpeg_quality)


def resolve_replica_scene_assets(replica_root: Path, scene: str) -> tuple[Path, Path | None, Path | None]:
    """Locate the Habitat-ready Replica mesh, optional navmesh, and optional info_semantic.json."""
    scene_dir = replica_root / validate_scene_name(scene)
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"Replica scene directory not found: {scene_dir}")

    mesh_candidates = [
        scene_dir / "habitat" / "mesh_semantic.ply",
        scene_dir / "mesh_semantic.ply",
        scene_dir / "mesh.ply",
    ]
    mesh_path = next((p for p in mesh_candidates if p.is_file()), None)
    if mesh_path is None:
        raise FileNotFoundError(
            f"No Replica mesh found in {scene_dir} (checked habitat/mesh_semantic.ply, mesh_semantic.ply, mesh.ply)"
        )

    navmesh_candidates = [
        scene_dir / "habitat" / "mesh_semantic.navmesh",
        scene_dir / "mesh_semantic.navmesh",
        scene_dir / "habitat" / "mesh_preseg_semantic.navmesh",
    ]
    navmesh_path = next((p for p in navmesh_candidates if p.is_file()), None)

    semantic_candidates = [
        scene_dir / "habitat" / "info_semantic.json",
        scene_dir / "info_semantic.json",
    ]
    semantic_info_path = next((p for p in semantic_candidates if p.is_file()), None)
    return mesh_path, navmesh_path, semantic_info_path


def _generate_navmesh_trajectory(
    sim,
    num_frames: int,
    camera_height: float,
    seed: int,
    min_clearance: float = 0.25,
) -> list[CameraPose]:
    """Build a smooth, collision-free indoor walkthrough trajectory on Replica's navmesh."""
    import habitat_sim

    pf = sim.pathfinder
    if not pf.is_loaded:
        raise RuntimeError("Pathfinder navmesh is not loaded; cannot auto-generate trajectory")

    pf.seed(seed)
    rng = np.random.default_rng(seed)

    # Sample well-separated navigable waypoints with reasonable obstacle clearance.
    target_waypoints = max(8, min(20, num_frames // 15))
    candidates: list[np.ndarray] = []
    for _ in range(target_waypoints * 40):
        pt = np.asarray(pf.get_random_navigable_point(), dtype=np.float64)
        if not np.isfinite(pt).all():
            continue
        if pf.distance_to_closest_obstacle(pt.astype(np.float32)) < min_clearance:
            continue
        if candidates and min(float(np.linalg.norm(pt - c)) for c in candidates) < 0.75:
            continue
        candidates.append(pt)
        if len(candidates) >= target_waypoints:
            break

    if len(candidates) < 3:
        # Relax clearance/spacing for small rooms (e.g., hotel_0, office_0).
        for _ in range(500):
            pt = np.asarray(pf.get_random_navigable_point(), dtype=np.float64)
            if np.isfinite(pt).all() and (
                not candidates or min(float(np.linalg.norm(pt - c)) for c in candidates) > 0.35
            ):
                candidates.append(pt)
            if len(candidates) >= max(4, target_waypoints // 2):
                break

    if len(candidates) < 2:
        raise RuntimeError("Could not sample enough navigable waypoints on the scene navmesh")

    # Filter to waypoints mutually reachable from the first waypoint.
    def shortest_path_points(start: np.ndarray, end: np.ndarray) -> list[np.ndarray] | None:
        req = habitat_sim.ShortestPath()
        req.requested_start = start.astype(np.float32)
        req.requested_end = end.astype(np.float32)
        if not pf.find_path(req) or not np.isfinite(req.geodesic_distance) or len(req.points) < 2:
            return None
        return [np.asarray(p, dtype=np.float64) for p in req.points]

    anchor = candidates[0]
    reachable = [anchor]
    for pt in candidates[1:]:
        if shortest_path_points(anchor, pt) is not None:
            reachable.append(pt)
    if len(reachable) < 2:
        raise RuntimeError("Navmesh waypoints are disconnected; cannot build a continuous walkthrough")

    # Greedy nearest-neighbor closed tour for smooth continuous coverage.
    remaining = list(range(1, len(reachable)))
    order = [0]
    while remaining:
        current = reachable[order[-1]]
        next_idx = min(remaining, key=lambda i: float(np.linalg.norm(reachable[i] - current)))
        order.append(next_idx)
        remaining.remove(next_idx)

    polyline: list[np.ndarray] = []
    for i in range(len(order)):
        a = reachable[order[i]]
        b = reachable[order[(i + 1) % len(order)]]
        segment = shortest_path_points(a, b)
        if segment is None:
            continue
        if polyline:
            segment = segment[1:]
        polyline.extend(segment)

    if len(polyline) < 2:
        raise RuntimeError("Shortest-path tour produced an empty polyline")

    resampled = resample_polyline(np.asarray(polyline, dtype=np.float64), num_frames, closed=True)
    smoothed = smooth_positions(resampled, sigma=max(1.5, num_frames / 80.0), closed=True)

    # Keep floor footprint navigable and lift by camera_height.
    floor_positions = np.empty_like(smoothed)
    for idx, pt in enumerate(smoothed):
        snapped = np.asarray(pf.snap_point(pt.astype(np.float32)), dtype=np.float64)
        floor_positions[idx] = snapped if np.isfinite(snapped).all() else resampled[idx]

    eye_positions = floor_positions.copy()
    eye_positions[:, 1] += camera_height
    room_center = np.mean(eye_positions, axis=0)

    # Smooth viewing direction: look ahead along tangent blended toward room interior with gentle yaw/pitch sweep.
    poses: list[CameraPose] = []
    look_ahead = max(3, num_frames // 40)
    phase_offset = float(rng.uniform(0.0, 2.0 * math.pi))
    for idx in range(num_frames):
        eye = eye_positions[idx]
        ahead = eye_positions[(idx + look_ahead) % num_frames]
        tangent = ahead - eye
        t_norm = float(np.linalg.norm(tangent))
        tangent = tangent / t_norm if t_norm > 1e-6 else np.array([0.0, 0.0, -1.0])

        to_center = room_center - eye
        c_norm = float(np.linalg.norm(to_center))
        to_center = to_center / c_norm if c_norm > 1e-6 else tangent

        # Blend forward motion with inward glance so interior furniture/surfaces stay in view.
        base_dir = 0.65 * tangent + 0.35 * to_center
        b_norm = float(np.linalg.norm(base_dir))
        base_dir = base_dir / b_norm if b_norm > 1e-6 else tangent

        angle = 2.0 * math.pi * (idx / num_frames) + phase_offset
        yaw = math.radians(18.0) * math.sin(2.0 * angle)
        pitch = math.radians(6.0) * math.cos(3.0 * angle)

        rot_base = look_at_gl(eye, eye + base_dir)
        sweep = Rotation.from_euler("yx", [yaw, pitch]).as_matrix()
        rot_c2w_gl = rot_base @ sweep
        poses.append(CameraPose(position=eye, rotation_c2w_gl=rot_c2w_gl))

    return poses


def _build_habitat_simulator(
    mesh_path: Path,
    navmesh_path: Path | None,
    width: int,
    height: int,
    hfov_deg: float,
    enable_semantic: bool,
    *,
    gpu_device_id: int = 0,
):
    import habitat_sim

    def make_sim(device_id: int):
        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_id = str(mesh_path)
        sim_cfg.gpu_device_id = device_id
        sim_cfg.enable_physics = False
        sim_cfg.create_renderer = True

        sensors = []
        rgb_spec = habitat_sim.CameraSensorSpec()
        rgb_spec.uuid = "color_sensor"
        rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_spec.resolution = [height, width]
        rgb_spec.hfov = hfov_deg
        rgb_spec.position = [0.0, 0.0, 0.0]
        sensors.append(rgb_spec)

        if enable_semantic:
            sem_spec = habitat_sim.CameraSensorSpec()
            sem_spec.uuid = "semantic_sensor"
            sem_spec.sensor_type = habitat_sim.SensorType.SEMANTIC
            sem_spec.resolution = [height, width]
            sem_spec.hfov = hfov_deg
            sem_spec.position = [0.0, 0.0, 0.0]
            sensors.append(sem_spec)

        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.sensor_specifications = sensors
        return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))

    try:
        sim = make_sim(gpu_device_id)
    except RuntimeError:
        if gpu_device_id == -1:
            raise
        sim = make_sim(-1)

    if navmesh_path is not None and navmesh_path.is_file():
        sim.pathfinder.load_nav_mesh(str(navmesh_path))
    elif not sim.pathfinder.is_loaded:
        navmesh_settings = habitat_sim.NavMeshSettings()
        navmesh_settings.set_defaults()
        sim.recompute_navmesh(sim.pathfinder, navmesh_settings)
    return sim


def adapt_replica_scene(
    replica_root: Path,
    scene: str,
    output_root: Path,
    *,
    num_frames: int = 240,
    width: int = 960,
    height: int = 540,
    hfov_deg: float = 90.0,
    camera_height: float = 1.35,
    seed: int = 42,
    trajectory_file: Path | None = None,
    frame_stride: int = 1,
    export_labels: bool = True,
    label_every: int = 32,
    min_polygon_area: int = 200,
    jpeg_quality: int = 95,
    gpu_device_id: int = 0,
    overwrite: bool = False,
) -> Path:
    """Render a Replica scene with Habitat-Sim and stage it for gsplat-training-heldout-views."""
    import habitat_sim
    import quaternion

    scene = validate_scene_name(scene)
    intrinsics = compute_pinhole_intrinsics(width, height, hfov_deg)
    if num_frames < 8 and trajectory_file is None:
        raise ValueError("num_frames must be at least 8 for interpolation/extrapolation splits")
    if label_every < 1:
        raise ValueError("label_every must be a positive integer")

    mesh_path, navmesh_path, semantic_info_path = resolve_replica_scene_assets(replica_root, scene)
    use_semantic = bool(export_labels and semantic_info_path is not None)
    id_to_class = load_semantic_class_map(semantic_info_path) if use_semantic else {}
    if use_semantic and not id_to_class:
        use_semantic = False

    output_root = output_root.resolve()
    scene_dest = output_root / scene
    label_dest = output_root / "label" / scene
    if scene_dest.exists() or scene_dest.is_symlink():
        if not overwrite:
            raise FileExistsError(f"Output scene already exists (pass --overwrite to replace): {scene_dest}")
    if use_semantic and (label_dest.exists() or label_dest.is_symlink()) and not overwrite:
        raise FileExistsError(f"Output label dir already exists (pass --overwrite to replace): {label_dest}")

    output_root.mkdir(parents=True, exist_ok=True)
    sim = _build_habitat_simulator(
        mesh_path, navmesh_path, width, height, hfov_deg, use_semantic, gpu_device_id=gpu_device_id,
    )
    try:
        if trajectory_file is not None:
            poses = load_trajectory_file(trajectory_file, frame_stride=frame_stride)
            trajectory_source = str(trajectory_file.resolve())
        else:
            poses = _generate_navmesh_trajectory(sim, num_frames=num_frames, camera_height=camera_height, seed=seed)
            trajectory_source = f"auto_navmesh(seed={seed})"

        with TemporaryDirectory(prefix=f".adapt-{scene}-", dir=output_root) as temp:
            staged_scene = Path(temp) / scene
            images_dir = staged_scene / "images"
            images_dir.mkdir(parents=True)
            staged_labels = Path(temp) / "labels"

            colmap_frames: list[tuple[str, np.ndarray, np.ndarray]] = []
            labeled_frames: list[str] = []
            agent = sim.get_agent(0)

            for idx, pose in enumerate(poses):
                frame_name = f"frame_{idx + 1:05d}.jpg"
                quat_xyzw = Rotation.from_matrix(pose.rotation_c2w_gl).as_quat()
                agent_state = habitat_sim.AgentState()
                agent_state.position = pose.position.astype(np.float32)
                agent_state.rotation = quaternion.quaternion(
                    quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]
                )
                agent.set_state(agent_state, infer_sensor_states=True)

                sensor_state = agent.get_state().sensor_states["color_sensor"]
                actual_pos = np.asarray(sensor_state.position, dtype=np.float64)
                s_rot = sensor_state.rotation
                actual_rot_gl = Rotation.from_quat([s_rot.x, s_rot.y, s_rot.z, s_rot.w]).as_matrix()

                obs = sim.get_sensor_observations()
                rgb = np.asarray(obs["color_sensor"])[..., :3]
                if rgb.shape != (height, width, 3):
                    raise RuntimeError(f"Rendered RGB shape {rgb.shape} does not match ({height}, {width}, 3)")
                Image.fromarray(rgb).save(images_dir / frame_name, quality=jpeg_quality)

                qvec, tvec = habitat_to_colmap_w2c(actual_pos, actual_rot_gl)
                colmap_frames.append((frame_name, qvec, tvec))

                if use_semantic and idx % label_every == 0:
                    sem_mask = np.asarray(obs["semantic_sensor"])
                    objects = extract_semantic_polygons(
                        sem_mask, id_to_class, min_area_px=min_polygon_area,
                    )
                    if objects:
                        write_label_annotation(staged_labels, frame_name, rgb, objects, jpeg_quality=jpeg_quality)
                        labeled_frames.append(frame_name)

            camera_positions = np.stack([pose.position for pose in poses])
            write_colmap_text_model(
                staged_scene / "sparse" / "0", width, height, intrinsics, colmap_frames, camera_positions,
            )
            save_trajectory_json(staged_scene / "trajectory.json", poses, trajectory_source)

            metadata = {
                "dataset": "replica",
                "scene": scene,
                "source_replica_root": str(replica_root.resolve()),
                "source_mesh": str(mesh_path.resolve()),
                "source_navmesh": str(navmesh_path.resolve()) if navmesh_path else None,
                "source_semantic_info": str(semantic_info_path.resolve()) if semantic_info_path else None,
                "habitat_sim_version": getattr(habitat_sim, "__version__", "unknown"),
                "num_frames": len(colmap_frames),
                "width": width,
                "height": height,
                "hfov_deg": hfov_deg,
                "intrinsics": {"fx": intrinsics[0], "fy": intrinsics[1], "cx": intrinsics[2], "cy": intrinsics[3]},
                "trajectory_source": trajectory_source,
                "seed": seed,
                "sparse_points_type": "placeholder",
                "labeled_frames": labeled_frames,
            }
            (staged_scene / "adapter_metadata.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )

            if overwrite and scene_dest.exists():
                shutil.rmtree(scene_dest)
            staged_scene.rename(scene_dest)

            if labeled_frames:
                label_dest.parent.mkdir(parents=True, exist_ok=True)
                if overwrite and label_dest.exists():
                    shutil.rmtree(label_dest)
                staged_labels.rename(label_dest)
    finally:
        sim.close()

    print(
        f"Staged Replica scene '{scene}' at {scene_dest}: "
        f"{len(colmap_frames)} frames ({width}x{height}), {len(labeled_frames)} labeled views"
    )
    return scene_dest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-root", required=True, type=Path, help="Root of facebookresearch/replica-dataset")
    parser.add_argument("--scene", required=True, type=str, help="Replica scene name (e.g., room_0, office_0)")
    parser.add_argument("--output-root", required=True, type=Path, help="Output staged dataset root directory")
    parser.add_argument("--num-frames", type=int, default=240, help="Frames to render along auto trajectory")
    parser.add_argument("--width", type=int, default=960, help="Rendered image width (px)")
    parser.add_argument("--height", type=int, default=540, help="Rendered image height (px, must be <= 1080)")
    parser.add_argument("--hfov", type=float, default=90.0, help="Horizontal field of view (degrees)")
    parser.add_argument("--camera-height", type=float, default=1.35, help="Camera height above navmesh (meters)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for automatic trajectory generation")
    parser.add_argument(
        "--trajectory-file", type=Path, default=None,
        help="Optional pre-recorded trajectory (.json or NICE-SLAM traj.txt)",
    )
    parser.add_argument("--frame-stride", type=int, default=1, help="Subsampling stride for --trajectory-file")
    parser.add_argument(
        "--export-labels", action=argparse.BooleanOptionalAction, default=True,
        help="Export 2D semantic polygon labels when info_semantic.json exists",
    )
    parser.add_argument("--label-every", type=int, default=32, help="Export semantic polygons every Kth frame")
    parser.add_argument("--min-polygon-area", type=int, default=200, help="Minimum instance mask area (px^2)")
    parser.add_argument("--jpeg-quality", type=int, default=95, help="JPEG quality for rendered frames")
    parser.add_argument("--gpu-device-id", type=int, default=0, help="Habitat-Sim EGL device ID (-1 for auto/CPU)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing staged output directory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    adapt_replica_scene(
        replica_root=args.replica_root,
        scene=args.scene,
        output_root=args.output_root,
        num_frames=args.num_frames,
        width=args.width,
        height=args.height,
        hfov_deg=args.hfov,
        camera_height=args.camera_height,
        seed=args.seed,
        trajectory_file=args.trajectory_file,
        frame_stride=args.frame_stride,
        export_labels=args.export_labels,
        label_every=args.label_every,
        min_polygon_area=args.min_polygon_area,
        jpeg_quality=args.jpeg_quality,
        gpu_device_id=args.gpu_device_id,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
