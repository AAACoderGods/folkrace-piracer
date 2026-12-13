import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from depth_camera import DepthCamera
from test_hitnet_debug import _fit_calibration


class HitNetCalibrationTests(unittest.TestCase):
    def test_fit_recovers_scale_and_offset(self):
        scale, offset = 24000.0, 1.5
        samples = [(distance, scale / distance + offset)
                   for distance in (400.0, 600.0, 900.0, 1400.0)]

        fitted_scale, fitted_offset, r_squared = _fit_calibration(samples)

        self.assertAlmostEqual(fitted_scale, scale, places=7)
        self.assertAlmostEqual(fitted_offset, offset, places=7)
        self.assertAlmostEqual(r_squared, 1.0, places=7)

    def test_fit_requires_three_distances(self):
        with self.assertRaises(ValueError):
            _fit_calibration([(500.0, 40.0), (1000.0, 20.0)])

    def test_applies_hitnet_offset_and_model_resolution_scale(self):
        cam = DepthCamera.__new__(DepthCamera)
        cam.config = SimpleNamespace(
            stereo_swap_eyes=False,
            stereo_median_blur=0,
            stereo_fast_stereonet_offset_px=1.0,
        )
        cam._using_fast_stereonet = True
        cam._fast_stereonet_input_width = 4
        cam._disparity_from_fast_stereonet = lambda left, right: np.full(
            (2, 2), 5.0, dtype=np.float32)

        depth = cam._stereo_frame_to_depth(np.zeros((8, 16, 3), dtype=np.uint8), 1000.0)

        np.testing.assert_allclose(depth, 125.0)

    def test_sgbm_fallback_keeps_native_scale_when_hitnet_fails(self):
        class Matcher:
            def compute(self, left, right):
                return np.full(left.shape, 1600, dtype=np.int16)

        cam = DepthCamera.__new__(DepthCamera)
        cam.config = SimpleNamespace(
            stereo_swap_eyes=False,
            stereo_median_blur=0,
            stereo_fast_stereonet_offset_px=1.0,
            stereo_clahe_clip_limit=0.0,
            stereo_num_disparities=16,
            stereo_block_size=5,
            stereo_pre_filter_cap=31,
            stereo_use_sgbm=True,
            stereo_min_disparity=0,
            stereo_disp12_max_diff=0,
            stereo_uniqueness_ratio=0,
            stereo_speckle_window_size=0,
            stereo_speckle_range=0,
            stereo_sgbm_mode="3way",
        )
        cam._using_fast_stereonet = True
        cam._fast_stereonet_input_width = 4
        cam._disparity_from_fast_stereonet = lambda left, right: None

        with patch.object(cv2, "StereoSGBM_create", return_value=Matcher()):
            depth = cam._stereo_frame_to_depth(
                np.zeros((8, 16, 3), dtype=np.uint8), 1000.0)

        np.testing.assert_allclose(depth, 10.0)

    def test_record_saves_frame_and_index(self):
        with tempfile.TemporaryDirectory() as out_dir:
            cam = DepthCamera.__new__(DepthCamera)
            cam.config = SimpleNamespace(
                stereo_record_dir=out_dir,
                stereo_record_every=1,
                stereo_record_max=3,
            )
            cam._using_fast_stereonet = True
            frame = np.zeros((8, 16, 3), dtype=np.uint8)
            cam._maybe_record(frame, None, 0)

            with open(os.path.join(out_dir, "index.csv"), encoding="utf-8") as file:
                contents = file.read()
            self.assertIn("00000.jpg", contents)
            self.assertEqual(cam._record_saved, 1)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "00000.jpg")))

            restarted_cam = DepthCamera.__new__(DepthCamera)
            restarted_cam.config = cam.config
            restarted_cam._using_fast_stereonet = True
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


if __name__ == "__main__":
    unittest.main()
