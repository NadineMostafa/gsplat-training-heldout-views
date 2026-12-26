import importlib.util
import json
import math
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_PYCOLMAP = importlib.util.find_spec("pycolmap") is not None
if not HAS_PYCOLMAP and "pycolmap" not in sys.modules:
    stub = types.ModuleType("pycolmap")
    stub.Reconstruction = object
    sys.modules["pycolmap"] = stub

from scripts import adapt_replica  # noqa: E402
from src.cameras import Frame, camera_center  # noqa: E402
from src.config import ExtrapolationReview, load_config  # noqa: E402
from src.datasets.lerf_ovs import annotation_previews, check_images, read_annotations  # noqa: E402
from src.datasets.prepare import check_not_placeholder_sparse, prepare_replica  # noqa: E402
from src.datasets.splits import capture_order  # noqa: E402


def _parse_colmap_text_frames(model_dir: Path) -> dict[str, Frame]:
    """Pure-Python parser for COLMAP text models used to validate prepare_replica without pycolmap."""
    cameras = {}
    for line in (model_dir / "cameras.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id, model, w, h = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        assert model == "PINHOLE"
        fx, fy, cx, cy = (float(v) for v in parts[4:8])
        k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
        cameras[cam_id] = (w, h, k)

    points = [
        line for line in (model_dir / "points3D.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(points) >= 4

    frames = {}
    raw_lines = [
        line.strip() for line in (model_dir / "images.txt").read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith("#")
    ]
    idx = 0
    while idx < len(raw_lines):
        if not raw_lines[idx]:
            idx += 1
            continue
        parts = raw_lines[idx].split()
        qw, qx, qy, qz = (float(v) for v in parts[1:5])
        tx, ty, tz = (float(v) for v in parts[5:8])
        cam_id = int(parts[8])
        name = parts[9]
        r_w2c = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = r_w2c
        w2c[:3, 3] = [tx, ty, tz]
        w, h, k = cameras[cam_id]
        frames[name] = Frame(w, h, k, w2c)
        idx += 2
    return frames


class ReplicaAdapterMathTests(unittest.TestCase):
    def test_intrinsics_match_hfov_and_enforce_height_cap(self):
        fx, fy, cx, cy = adapt_replica.compute_pinhole_intrinsics(960, 540, 90.0)
        self.assertAlmostEqual(fx, 480.0, places=9)
        self.assertAlmostEqual(fy, 480.0, places=9)
        self.assertAlmostEqual(cx, 480.0, places=9)
        self.assertAlmostEqual(cy, 270.0, places=9)

        # Point on right edge of 90-deg frustum (x=z, y=0, z=2) projects to u=width, v=height/2.
        u = fx * (2.0 / 2.0) + cx
        v = fy * (0.0 / 2.0) + cy
        self.assertAlmostEqual(u, 960.0, places=9)
        self.assertAlmostEqual(v, 270.0, places=9)

        with self.assertRaisesRegex(ValueError, "1080"):
            adapt_replica.compute_pinhole_intrinsics(1920, 1200, 90.0)

    def test_habitat_opengl_to_colmap_opencv_roundtrip_and_projection(self):
        position = np.array([1.5, 1.35, -2.2], dtype=np.float64)
        target = np.array([1.5, 1.35, -5.2], dtype=np.float64)  # Looking down -Z in world
        rot_gl = adapt_replica.look_at_gl(position, target)

        qvec, tvec = adapt_replica.habitat_to_colmap_w2c(position, rot_gl)
        recovered = adapt_replica.colmap_w2c_to_habitat_c2w(qvec, tvec)
        np.testing.assert_allclose(recovered.position, position, atol=1e-12)
        np.testing.assert_allclose(recovered.rotation_c2w_gl, rot_gl, atol=1e-12)

        # Build Frame and check world-point projection and camera_center().
        r_w2c = Rotation.from_quat([qvec[1], qvec[2], qvec[3], qvec[0]]).as_matrix()
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = r_w2c
        w2c[:3, 3] = tvec
        fx, fy, cx, cy = adapt_replica.compute_pinhole_intrinsics(640, 480, 90.0)
        frame = Frame(640, 480, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32), w2c)
        np.testing.assert_allclose(camera_center(frame), position, atol=1e-5)

        # Target in front of OpenGL camera (-Z) must have positive Z in OpenCV camera coordinates.
        p_cam = r_w2c @ target + tvec
        np.testing.assert_allclose(p_cam, [0.0, 0.0, 3.0], atol=1e-12)

        # A point 1 m above target (+Y world) should map to negative Y in OpenCV camera coords (upper image).
        p_above = r_w2c @ (target + np.array([0.0, 1.0, 0.0])) + tvec
        np.testing.assert_allclose(p_above, [0.0, -1.0, 3.0], atol=1e-12)

        # A point 1 m to the right (+X world when looking -Z) should map to +X in OpenCV camera coords.
        p_right = r_w2c @ (target + np.array([1.0, 0.0, 0.0])) + tvec
        np.testing.assert_allclose(p_right, [1.0, 0.0, 3.0], atol=1e-12)

    def test_trajectory_resampling_and_file_loaders(self):
        square = np.array([[0, 0, 0], [2, 0, 0], [2, 0, 2], [0, 0, 2]], dtype=np.float64)
        resampled = adapt_replica.resample_polyline(square, 16, closed=True)
        self.assertEqual(resampled.shape, (16, 3))
        step_lengths = np.linalg.norm(np.diff(np.vstack([resampled, resampled[0:1]]), axis=0), axis=1)
        np.testing.assert_allclose(step_lengths, 0.5, atol=1e-9)

        smoothed = adapt_replica.smooth_positions(resampled, sigma=1.5, closed=True)
        self.assertEqual(smoothed.shape, (16, 3))
        self.assertTrue(np.isfinite(smoothed).all())

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            poses = [
                adapt_replica.CameraPose(
                    position=np.array([float(i), 1.3, 0.0]),
                    rotation_c2w_gl=adapt_replica.look_at_gl(
                        np.array([float(i), 1.3, 0.0]), np.array([float(i), 1.3, -2.0]),
                    ),
                )
                for i in range(6)
            ]
            json_path = root / "trajectory.json"
            adapt_replica.save_trajectory_json(json_path, poses, source="unit_test")
            reloaded = adapt_replica.load_trajectory_file(json_path, frame_stride=2)
            self.assertEqual(len(reloaded), 3)
            np.testing.assert_allclose(reloaded[1].position, poses[2].position, atol=1e-12)

            # Test NICE-SLAM / Semantic-NeRF 16-float OpenCV c2w traj.txt loading.
            txt_path = root / "traj.txt"
            lines = []
            for pose in poses:
                c2w_cv = np.eye(4, dtype=np.float64)
                c2w_cv[:3, :3] = pose.rotation_c2w_gl @ adapt_replica.OPENGL_TO_OPENCV
                c2w_cv[:3, 3] = pose.position
                lines.append(" ".join(f"{v:.17g}" for v in c2w_cv.ravel()))
            txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            loaded_txt = adapt_replica.load_trajectory_file(txt_path, frame_stride=3)
            self.assertEqual(len(loaded_txt), 2)
            np.testing.assert_allclose(loaded_txt[1].rotation_c2w_gl, poses[3].rotation_c2w_gl, atol=1e-12)

    def test_semantic_class_map_and_polygon_extraction(self):
        with TemporaryDirectory() as tmp:
            info_path = Path(tmp) / "info_semantic.json"
            info_path.write_text(json.dumps({
                "classes": [{"id": 1, "name": "wall"}, {"id": 2, "name": "chair"}],
                "id_to_label": [0, 1, 2],
            }), encoding="utf-8")
            mapping = adapt_replica.load_semantic_class_map(info_path)
            self.assertEqual(mapping, {1: "wall", 2: "chair"})

            mask = np.zeros((120, 160), dtype=np.int32)
            mask[:, :40] = 1  # wall -> excluded by default
            mask[30:80, 60:120] = 2  # chair -> 50x60 = 3000 px^2
            objects = adapt_replica.extract_semantic_polygons(mask, mapping, min_area_px=200)
            self.assertEqual(len(objects), 1)
            self.assertEqual(objects[0]["category"], "chair")
            self.assertEqual(objects[0]["group"], 2)
            self.assertGreaterEqual(len(objects[0]["segmentation"]), 3)

            label_dir = Path(tmp) / "label"
            rgb = np.full((120, 160, 3), 120, dtype=np.uint8)
            adapt_replica.write_label_annotation(label_dir, "frame_00001.jpg", rgb, objects)

            fx, fy, cx, cy = adapt_replica.compute_pinhole_intrinsics(160, 120, 90.0)
            frame = Frame(160, 120, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32), np.eye(4, dtype=np.float32))
            frames = {"frame_00001.jpg": frame}
            annotations = read_annotations(label_dir, frames)
            self.assertIn("frame_00001.jpg", annotations)

            image_dir = Path(tmp) / "images"
            image_dir.mkdir()
            Image.fromarray(rgb, mode="RGB").save(image_dir / "frame_00001.jpg")
            previews = annotation_previews(label_dir, image_dir, frames)
            self.assertEqual(set(previews), {"frame_00001.jpg"})
            self.assertEqual(previews["frame_00001.jpg"].size, (160, 120))


class ReplicaStagingAndPrepareTests(unittest.TestCase):
    def _stage_synthetic_replica_scene(self, root: Path, *, with_labels: bool) -> Path:
        scene = root / "room_0"
        images_dir = scene / "images"
        images_dir.mkdir(parents=True)
        width, height = 160, 120
        intrinsics = adapt_replica.compute_pinhole_intrinsics(width, height, 90.0)

        colmap_frames = []
        positions = []
        for idx in range(1, 17):
            name = f"frame_{idx:05d}.jpg"
            pos = np.array([math.cos(idx * 0.2), 1.35, math.sin(idx * 0.2)], dtype=np.float64)
            rot_gl = adapt_replica.look_at_gl(pos, np.array([0.0, 1.35, 0.0]))
            qvec, tvec = adapt_replica.habitat_to_colmap_w2c(pos, rot_gl)
            colmap_frames.append((name, qvec, tvec))
            positions.append(pos)
            rgb = np.full((height, width, 3), (idx * 10) % 255, dtype=np.uint8)
            Image.fromarray(rgb, mode="RGB").save(images_dir / name)

            if with_labels and idx == 1:
                objects = [{
                    "category": "chair",
                    "group": 7,
                    "segmentation": [[20.0, 20.0], [80.0, 20.0], [80.0, 80.0], [20.0, 80.0]],
                }]
                adapt_replica.write_label_annotation(root / "label" / "room_0", name, rgb, objects)

        adapt_replica.write_colmap_text_model(
            scene / "sparse" / "0", width, height, intrinsics, colmap_frames, np.stack(positions),
        )
        (scene / "adapter_metadata.json").write_text(json.dumps({
            "dataset": "replica",
            "scene": "room_0",
            "sparse_points_type": "placeholder",
        }), encoding="utf-8")
        return scene

    def test_colmap_text_writer_and_prepare_replica_without_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            workspace = Path(tmp) / "workspace"
            scene = self._stage_synthetic_replica_scene(root, with_labels=False)
            manifest = workspace / "splits" / "interp.json"

            # Must reject supplied initialization when placeholder points are present.
            with self.assertRaisesRegex(ValueError, "training_only"):
                check_not_placeholder_sparse(scene, "supplied")

            reader = _parse_colmap_text_frames
            with patch("src.datasets.prepare.read_frames", side_effect=reader):
                prepare_replica(
                    scene, manifest, "interpolation", workspace / "prep",
                    create_manifest=True, colmap_initialization="training_only",
                )
                prepare_replica(
                    scene, manifest, "interpolation", workspace / "prep",
                    create_manifest=False, colmap_initialization="training_only",
                )

            split = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(split["train"]), 14)
            self.assertEqual(len(split["test"]), 2)
            self.assertEqual(split["test"], ["frame_00001.jpg", "frame_00009.jpg"])

            # Extrapolation split with 16 frames -> block_length = (16 + 4) // 8 = 2.
            extrap_manifest = workspace / "splits" / "extrap.json"
            review = ExtrapolationReview("frame_00005.jpg", "frame_00006.jpg", "unit-test")
            with patch("src.datasets.prepare.read_frames", side_effect=reader):
                prepare_replica(
                    scene, extrap_manifest, "extrapolation", workspace / "prep_extrap",
                    create_manifest=True, review=review, colmap_initialization="training_only",
                )
            review_record = json.loads((workspace / "prep_extrap" / "split_review.json").read_text(encoding="utf-8"))
            self.assertEqual(review_record["test_count"], 2)
            self.assertEqual(review_record["labeled_test_count"], 0)

    def test_prepare_replica_with_labels_writes_overlays(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            workspace = Path(tmp) / "workspace"
            scene = self._stage_synthetic_replica_scene(root, with_labels=True)
            manifest = workspace / "splits" / "interp.json"

            with patch("src.datasets.prepare.read_frames", side_effect=_parse_colmap_text_frames):
                prepare_replica(
                    scene, manifest, "interpolation", workspace / "prep",
                    create_manifest=True, colmap_initialization="training_only",
                )
            self.assertTrue((workspace / "prep" / "annotation_overlays" / "frame_00001.png").is_file())

    @unittest.skipUnless(HAS_PYCOLMAP, "requires pycolmap")
    def test_pycolmap_roundtrip_on_written_text_model(self):
        from src.datasets.colmap import read_frames
        from src.datasets.rebuild_colmap import model_fingerprints

        with TemporaryDirectory() as tmp:
            scene = self._stage_synthetic_replica_scene(Path(tmp) / "dataset", with_labels=False)
            frames = read_frames(scene / "sparse" / "0")
            self.assertEqual(len(frames), 16)
            self.assertEqual(capture_order(frames)[0], "frame_00001.jpg")
            check_images(scene / "images", frames)
            fps = model_fingerprints(scene / "sparse" / "0")
            self.assertEqual(set(fps), {"cameras.txt", "images.txt", "points3D.txt"})

    def test_replica_run_configs_load_cleanly(self):
        interp_paths = sorted((REPO_ROOT / "configs/runs/replica/interpolation").glob("*.yaml"))
        self.assertGreaterEqual(len(interp_paths), 10)
        for path in interp_paths:
            cfg = load_config(path)
            self.assertEqual(cfg.dataset, "replica")
            self.assertEqual(cfg.scene_name, path.stem)
            self.assertEqual(cfg.split, "interpolation")
            self.assertEqual(cfg.colmap.initialization, "training_only")
            self.assertTrue(cfg.manifest.is_file(), f"Missing manifest for {path.stem}: {cfg.manifest}")

        extrap_cfg = load_config(REPO_ROOT / "configs/runs/replica/extrapolation/room_0.yaml")
        self.assertEqual(extrap_cfg.dataset, "replica")
        self.assertEqual(extrap_cfg.split, "extrapolation")
        self.assertEqual(extrap_cfg.colmap.initialization, "training_only")

    def test_workflow_prepare_and_train_guard_for_replica(self):
        from src import workflow
        from src.config import ColmapConfig, RunConfig

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            workspace = Path(tmp) / "workspace"
            self._stage_synthetic_replica_scene(root, with_labels=False)
            manifest = workspace / "splits" / "interp.json"

            cfg_training_only = RunConfig(
                dataset="replica", scene_name="room_0", split="interpolation",
                dataset_root=root, workspace=workspace, manifest=manifest,
                iterations=100, checkpoint_every=50, resume=False, compare_renderers=False,
                device="cpu", lift_views=None, preview_train_views=None,
                preview_all_views=False, preview_recover_occlusion=False,
                colmap=ColmapConfig("training_only", "sequential", 2, 10),
            )
            with patch("src.datasets.prepare.read_frames", side_effect=_parse_colmap_text_frames):
                workflow.make_split(cfg_training_only)
            self.assertTrue(manifest.is_file())

            cfg_supplied = RunConfig(
                dataset="replica", scene_name="room_0", split="interpolation",
                dataset_root=root, workspace=workspace, manifest=manifest,
                iterations=100, checkpoint_every=50, resume=False, compare_renderers=False,
                device="cpu", lift_views=None, preview_train_views=None,
                preview_all_views=False, preview_recover_occlusion=False,
                colmap=ColmapConfig("supplied", "sequential", 2, 10),
            )
            with self.assertRaisesRegex(ValueError, "training_only"):
                workflow.prepare(cfg_supplied)
            with self.assertRaisesRegex(ValueError, "training_only"):
                workflow.train(cfg_supplied)

    def test_one_bit_coverage_png_saves_mode_1_and_binary_values(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame_00001.png"
            raw = np.array([[0, 1], [1, 0]], dtype=np.uint8)
            Image.fromarray(raw.astype(bool)).save(path)
            with Image.open(path) as image:
                self.assertEqual(image.format, "PNG")
                self.assertEqual(image.mode, "1")
                mask = np.asarray(image)
            self.assertFalse(np.any((mask != 0) & (mask != 1)))
            np.testing.assert_array_equal(mask.astype(np.uint8), raw)


if __name__ == "__main__":
    unittest.main()
