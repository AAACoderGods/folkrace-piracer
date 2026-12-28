"""Offline tests for side_guide.py, including the recorded frames in this repo."""
import os
import unittest

import cv2
import numpy as np

from config import DepthCameraConfig, SideGuideConfig
from side_guide import SideGuide

HERE = os.path.dirname(os.path.abspath(__file__))


def closeness(left, right):
    m = np.full((240, 320), 10.0, np.float32)
    m[:, :160], m[:, 160:] = left, right
    return m


def mirror(frame):
    """
    The same scene seen in a mirror: flip each eye and exchange them. Exchanging
    the eyes also reverses the sign of their vertical offset.
    """
    half = frame.shape[1] // 2
    return np.hstack([frame[:, half:][:, ::-1], frame[:, :half][:, ::-1]])


class SideGuideTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SideGuideConfig()
        self.stereo = DepthCameraConfig()
        self.guide = SideGuide(self.cfg, self.stereo, None)

    def test_steers_away_from_the_closer_side(self):
        self.assertAlmostEqual(self.guide.side_balance(closeness(30, 10)), 0.5)
        self.assertAlmostEqual(self.guide.side_balance(closeness(10, 30)), -0.5)
        self.assertEqual(self.guide.side_balance(closeness(20, 20)), 0.0)

    def test_far_sides_fade_out_and_missing_side_gives_no_answer(self):
        self.assertLess(self.guide.side_balance(closeness(3, 1)), 0.15)
        self.assertIsNone(self.guide.side_balance(closeness(30, np.nan)))

    def test_blend_is_smooth_and_falls_back_to_vision_when_stale(self):
        self.guide._sample = (0.0, 1.0)
        first, _ = self.guide.blend(0.0, True, now=0.0)
        second, _ = self.guide.blend(0.0, True, now=0.033)
        self.assertEqual(first, 0.0)
        self.assertLess(second, 0.05)
        for i in range(300):
            now = 0.033 * i
            self.guide._sample = (now, 1.0)
            error, _ = self.guide.blend(0.0, True, now=now)
        self.assertAlmostEqual(error, self.cfg.weight, places=2)
        for i in range(300):
            error, usable = self.guide.blend(0.2, True, now=now + 1 + 0.033 * i)
        self.assertAlmostEqual(error, 0.2, places=3)
        self.assertEqual(self.guide.blend(0.0, False, now=now + 100), (0.0, False))

    def test_recorded_background_is_farther_than_the_box(self):
        """Box at 1.2 m, room behind it: its disparity is negative before alignment."""
        offset = self.stereo.stereo_vertical_offset_ratio
        for i in range(6):
            path = os.path.join(HERE, "stereo_record_1200mm", f"{i:05d}.jpg")
            frame = cv2.imread(path)
            if frame is None:
                self.skipTest("recorded frames are not available")
            for view, sign in ((frame, 1), (mirror(frame), -1)):
                self.stereo.stereo_vertical_offset_ratio = sign * offset
                m = self.guide.closeness_map(view)
                # Window over one box edge: room on one side, box on the other.
                window = m[:, :160] if sign == 1 else m[:, 160:]
                balance = self.guide.side_balance(window)
                self.assertIsNotNone(balance)
                # Original view: box on the right is closer -> steer left (negative).
                self.assertLess(sign * balance, 0.0, f"frame {i}, sign {sign}")

    def test_flat_wall_reads_as_centred(self):
        for folder in ("stereo_record_500mm", "stereo_record_800mm"):
            frame = cv2.imread(os.path.join(HERE, folder, "00000.jpg"))
            if frame is None:
                self.skipTest("recorded frames are not available")
            self.assertEqual(self.guide.side_balance(self.guide.closeness_map(frame)), 0.0)


if __name__ == "__main__":
    unittest.main()
