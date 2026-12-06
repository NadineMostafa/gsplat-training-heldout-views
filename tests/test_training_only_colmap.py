import unittest

import numpy as np
import pycolmap

from src.datasets.rebuild_colmap import check_rebuilt_model


TRAIN = ["train_a.jpg", "train_b.jpg"]
TEST = ["held_out.jpg"]


def reconstruction() -> pycolmap.Reconstruction:
    model = pycolmap.Reconstruction()
    camera = pycolmap.Camera.create_from_model_name(1, "PINHOLE", 80.0, 64, 64)
    model.add_camera_with_trivial_rig(camera)
    xyz = np.array([[0, 0, 5], [1, 0, 5], [0, 1, 5], [1, 1, 5]], dtype=np.float64)
    for index, name in enumerate(TRAIN + TEST, start=1):
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([0.1 * index, 0.0, 0.0]))
        keypoints = camera.img_from_cam(pose * xyz) if name in TRAIN else np.empty((0, 2))
        image = pycolmap.Image(name=name, keypoints=keypoints, camera_id=1, image_id=index)
        model.add_image_with_trivial_frame(image, pose)
    for index, point in enumerate(xyz):
        track = pycolmap.Track()
        track.add_element(1, index)
        track.add_element(2, index)
        model.add_point3D(point, track)
    model.update_point_3d_errors()
    return model


@unittest.skipUnless(
    hasattr(pycolmap.Reconstruction, "add_image_with_trivial_frame"), "requires current PyCOLMAP"
)
class TrainingOnlyColmapTests(unittest.TestCase):
    def setUp(self):
        source = reconstruction()
        self.original = {image.name: image for image in source.images.values()}
        self.source = source  # Keep the camera and frame pointers owned by the source model alive.
        self.rebuilt = reconstruction()

    def test_accepts_training_tracks_and_empty_held_out_camera(self):
        result = check_rebuilt_model(self.rebuilt, self.original, TRAIN, TEST)
        self.assertEqual(result["points3d"], 4)
        self.assertEqual(result["observations"], 8)

    def test_rejects_features_on_a_held_out_image(self):
        self.rebuilt.images[3].points2D = pycolmap.Point2DList([pycolmap.Point2D([10.0, 20.0])])
        with self.assertRaisesRegex(ValueError, "Held-out camera has feature observations"):
            check_rebuilt_model(self.rebuilt, self.original, TRAIN, TEST)

    def test_rejects_track_linking_to_held_out_camera(self):
        point = next(iter(self.rebuilt.points3D.values()))
        point.track.add_element(3, 0)
        with self.assertRaisesRegex(ValueError, "training-only track"):
            check_rebuilt_model(self.rebuilt, self.original, TRAIN, TEST)
