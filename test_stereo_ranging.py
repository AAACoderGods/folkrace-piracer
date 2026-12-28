"""Depth camera tests, including ranging on the recorded frames in this repo."""
import glob
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from config import DepthCameraConfig
from depth_camera import DepthCamera
from test_stereo_calib import fit_calibration

HERE = os.path.dirname(os.path.abspath(__file__))


class RecordedFrameRangingTests(unittest.TestCase):
    def setUp(self):
        self.cam = DepthCamera(DepthCameraConfig())

    def depth(self, frame):
        scale = self.cam._scale_for_eye_width(
            self.cam._stereo_effective_scale(), frame.shape[1] // 2)
        return self.cam._stereo_frame_to_depth(frame, scale)

    def frames(self, mm):
        paths = sorted(glob.glob(os.path.join(HERE, f"stereo_record_{mm}mm", "0000[0-5].jpg")))
        if not paths:
            self.skipTest("recorded frames are not available")
        return [cv2.imread(p) for p in paths]

    def test_box_distance(self):
        for mm in (500, 800, 1200):
            for i, frame in enumerate(self.frames(mm)):
                near = self.cam.measure_obstacle_mm(self.depth(frame))
                self.assertIsNotNone(near)
                self.assertLess(abs(near - mm) / mm, 0.12, f"{mm} mm frame {i}: {near:.0f}")

    def test_background_is_behind_the_box(self):
        """Its disparity is negative before alignment."""
        for frame in self.frames(1200):
            depth = self.depth(frame)
            for side in (depth[80:150, :60], depth[80:150, 290:]):
                self.assertGreater(float(np.median(side[side > 0.0])), 1800.0)

    def test_blank_scene_has_no_reading(self):
        blank = np.full((1080, 2560, 3), 128, dtype=np.uint8)
        self.assertIsNone(self.cam.measure_obstacle_mm(self.depth(blank)))


class ObstacleInPathTests(unittest.TestCase):
    """measure_obstacle_mm on computed depth maps: camera 130 mm up, floor, open end."""

    F = 255.0       # Focal length in px at 320 wide: stereo_scale / stereo_baseline.
    EYE_X = -32.5   # The left eye sits half a baseline left of the car's centre.

    def setUp(self):
        self.cam = DepthCamera(DepthCameraConfig())

    def measure(self, boxes=(), wall_x=None, horizon=0.31):
        x = (np.arange(320) + 0.5 - 160.0)[None, :] / self.F
        y = (np.arange(240) + 0.5 - 240.0 * horizon)[:, None] / self.F
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.broadcast_to(np.where(y > 0, 130.0 / y, 4000.0), (240, 320)).copy()
            if wall_x is not None:
                wall = np.broadcast_to((wall_x - self.EYE_X) / x, depth.shape)
                hit = (wall > 0) & (y * wall > -70.0)
                depth[hit] = np.minimum(depth, wall)[hit]
        for left, right, z in boxes:
            lateral = self.EYE_X + x * z
            hit = (lateral > left) & (lateral < right) & (y * z > -90.0) & (depth > z)
            depth[hit] = z
        return self.cam.measure_obstacle_mm(np.minimum(depth, 4000.0).astype(np.float32))

    def assert_clear(self, distance):
        if distance is not None:
            self.assertGreater(distance, self.cam.config.warning_mm)

    def test_empty_floor_is_not_an_obstacle(self):
        for horizon in (0.25, 0.31, 0.42):
            self.assert_clear(self.measure(horizon=horizon))

    def test_wall_or_hand_5_cm_beside_the_car_is_ignored(self):
        for side in (-1, 1):
            self.assert_clear(self.measure(wall_x=side * 130.0))
            for z in (160.0, 220.0, 290.0):
                self.assert_clear(self.measure([sorted((side * 130.0, side * 220.0)) + [z]]))

    def test_anything_in_the_path_is_measured(self):
        for box in ((-300, 300), (10, 300), (-300, -10), (-30, 30)):
            for z in (180.0, 250.0, 290.0, 500.0):
                distance = self.measure([(*box, z)])
                self.assertIsNotNone(distance, (box, z))
                # The strip of floor at its foot may count too: early, never late.
                self.assertGreater(distance, z * 0.87, (box, z))
                self.assertLess(distance, z * 1.03, (box, z))


class AngledWallTests(unittest.TestCase):
    """A flat wall to the right, `side_mm` from the car's centre, met at `angle` degrees."""

    F, EYE_X = 255.0, -32.5

    def measure(self, side_mm, angle):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        ray = (np.arange(320) + 0.5 - 160.0) / self.F
        row = (side_mm - c * self.EYE_X) / np.maximum(c * ray + s, 1e-6)
        row = np.where((row >= 135.0) & (row < 5000.0), row, 0.0)
        return DepthCamera(DepthCameraConfig()).measure_obstacle_mm(
            np.tile(row, (240, 1)).astype(np.float32))

    def test_converging_on_a_side_wall_is_left_to_the_steering(self):
        for side_mm, angle in ((70, 20), (100, 20), (150, 20), (100, 30), (150, 30)):
            near = self.measure(side_mm, angle)
            self.assertTrue(near is None or near >= 300.0, f"{side_mm} mm {angle} deg: {near}")

    def test_heading_into_a_wall_still_stops(self):
        for side_mm, angle in ((150, 50), (200, 60), (220, 75), (240, 90)):
            near = self.measure(side_mm, angle)
            self.assertIsNotNone(near, f"{side_mm} mm {angle} deg")
            self.assertLess(near, 300.0)


class DepthCameraUnitTests(unittest.TestCase):
    def test_fit_recovers_scale_and_offset(self):
        scale, offset = 24000.0, 1.5
        samples = [(distance, scale / distance + offset)
                   for distance in (400.0, 600.0, 900.0, 1400.0)]

        fitted_scale, fitted_offset, r_squared = fit_calibration(samples)

        self.assertAlmostEqual(fitted_scale, scale, places=7)
        self.assertAlmostEqual(fitted_offset, offset, places=7)
        self.assertAlmostEqual(r_squared, 1.0, places=7)

    def test_fit_requires_three_distances(self):
        with self.assertRaises(ValueError):
            fit_calibration([(500.0, 40.0), (1000.0, 20.0)])

    def test_depth_grid_uses_cell_median_not_a_single_outlier(self):
        cam = DepthCamera.__new__(DepthCamera)
        cam.config = SimpleNamespace(
            ui_grid_width=2,
            ui_grid_height=2,
            min_depth_mm=150.0,
            max_depth_mm=5000.0,
        )
        depth = np.full((20, 20), 1000.0, dtype=np.float32)
        depth[0, 0] = 1350.0
        depth[10, 10] = 760.0

        grid = cam.depth_grid(depth)

        self.assertEqual(grid["mm"], [1000, 1000, 1000, 1000])

    def test_record_saves_frame_and_index(self):
        with tempfile.TemporaryDirectory() as out_dir:
            cam = DepthCamera.__new__(DepthCamera)
            cam.config = SimpleNamespace(
                stereo_record_dir=out_dir,
                stereo_record_every=1,
                stereo_record_max=3,
            )
            frame = np.zeros((8, 16, 3), dtype=np.uint8)
            cam._maybe_record(frame, None, 0)

            with open(os.path.join(out_dir, "index.csv"), encoding="utf-8") as file:
                contents = file.read()
            self.assertIn("00000.jpg", contents)
            self.assertEqual(cam._record_saved, 1)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "00000.jpg")))

            restarted_cam = DepthCamera.__new__(DepthCamera)
            restarted_cam.config = cam.config
            restarted_cam._maybe_record(frame, None, 0)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "00001.jpg")))

    def test_record_warns_if_opencv_cannot_write_frame(self):
        with tempfile.TemporaryDirectory() as out_dir:
            cam = DepthCamera.__new__(DepthCamera)
            cam.config = SimpleNamespace(
                stereo_record_dir=out_dir,
                stereo_record_every=1,
                stereo_record_max=3,
            )
            frame = np.zeros((8, 16, 3), dtype=np.uint8)
            with patch.object(cv2, "imwrite", return_value=False), \
                    self.assertLogs(level="WARNING") as logs:
                cam._maybe_record(frame, None, 0)

            self.assertIn("debug recording failed", logs.output[0])
            self.assertFalse(os.path.exists(os.path.join(out_dir, "index.csv")))
            self.assertEqual(getattr(cam, "_record_saved", 0), 0)

    def test_record_warns_when_existing_frames_reach_limit(self):
        with tempfile.TemporaryDirectory() as out_dir:
            open(os.path.join(out_dir, "00000.jpg"), "wb").close()
            cam = DepthCamera.__new__(DepthCamera)
            cam.config = SimpleNamespace(
                stereo_record_dir=out_dir,
                stereo_record_every=1,
                stereo_record_max=1,
            )
            frame = np.zeros((8, 16, 3), dtype=np.uint8)
            with self.assertLogs(level="WARNING") as logs:
                cam._maybe_record(frame, None, 0)

            self.assertIn("recording limit reached", logs.output[0])

    def test_start_creates_record_directory_before_camera_is_available(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            record_dir = os.path.join(temp_dir, "stereo_record")
            config = DepthCameraConfig()
            config.backend = "stereo"
            config.stereo_record_dir = record_dir
            cam = DepthCamera(config)

            with patch.object(cam, "_start_stereo", return_value=False), \
                    self.assertLogs(level="INFO") as logs:
                cam.start()

            self.assertTrue(os.path.isdir(record_dir))
            self.assertTrue(any("debug recording configured" in line for line in logs.output))
            self.assertEqual(cam.backend, "mock")

    def test_stop_waits_for_stereo_inference_after_initial_timeout(self):
        class InferenceThread:
            def __init__(self):
                self.joins = []
                self.alive = True

            def join(self, timeout=None):
                self.joins.append(timeout)
                if timeout is None:
                    self.alive = False

            def is_alive(self):
                return self.alive

        cam = DepthCamera.__new__(DepthCamera)
        cam._stereo_stop_event = threading.Event()
        cam._stereo_thread = InferenceThread()
        cam._stereo_lock = threading.Lock()
        cam._pipeline = None
        cam._uvc_lock = threading.Lock()
        cam._uvc = None
        with self.assertLogs(level="WARNING") as logs:
            cam.stop()

        self.assertIn("still processing a frame", logs.output[0])
        self.assertEqual(cam._stereo_thread, None)


if __name__ == "__main__":
    unittest.main()
