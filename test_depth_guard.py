"""Emergency stop and recovery sequence of main.DepthGuard, on a simulated clock."""
import logging
import unittest

from config import AppConfig
from main import DepthGuard

DT = 1.0 / 30.0


class FakeDepth:
    """New depth frame every third loop, like the 10 Hz sampler."""

    def __init__(self):
        self.mm, self.calls, self.frozen, self.frame = 1000.0, 0, False, [1000.0]

    def capture_frame(self):
        self.calls += 1
        if self.calls % 3 == 0 and not self.frozen:
            self.frame = [self.mm]
        return None, self.frame

    def depth_grid(self, frame):
        return None

    def measure_obstacle_mm(self, frame):
        return frame[0]


class DepthGuardTests(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.cfg = AppConfig()
        self.cam = FakeDepth()
        self.guard = DepthGuard(self.cam, self.cfg.depth, self.cfg.control, self.cfg.remote)
        self.now = 100.0

    def run_for(self, seconds, throttle=0.3, autonomous=True, on_step=None):
        out = []
        for _ in range(round(seconds / DT)):
            self.now += DT
            _, thr, stop = self.guard.apply(0.1, throttle, autonomous, self.now)
            out.append(0.0 if stop else thr)
            if on_step:
                on_step(out[-1])
        return out

    def test_false_alarm_waits_then_drives_on_without_reversing(self):
        self.cam.mm = 200.0
        self.run_for(0.2)
        self.cam.mm = 1000.0
        out = self.run_for(2.0)
        self.assertGreaterEqual(min(out), 0.0)
        self.assertEqual(set(out[:24]), {0.0})      # Still held for most of the second.
        self.assertEqual(out[-1], 0.3)

    def test_real_obstacle_reverses_until_clear(self):
        self.cam.mm = 200.0
        self.assertEqual(self.run_for(1.0)[-1], 0.0)

        def physics(thr):
            if thr < 0.0:
                self.cam.mm += 12.0
        out = self.run_for(3.0, on_step=physics)
        reverse = [t for t in out if t < 0.0]
        # The ESC needs tap, neutral, then the normal reverse value.
        start = out.index(reverse[0])
        phases = [v for i, v in enumerate(out[start:]) if i == 0 or v != out[start + i - 1]]
        self.assertEqual(phases[:3], [self.cfg.remote.reverse_engage_pulse, 0.0, -0.25])
        self.assertGreater(self.cam.mm, self.cfg.depth.recovery_clear_mm)
        self.assertLess(self.cam.mm, 750.0)
        self.assertGreater(out[-1], 0.0)

    def test_stuck_car_gives_up_after_the_attempt_limit(self):
        self.cam.mm = 200.0
        out = self.run_for(30.0)
        starts = sum(b == -0.25 != a for a, b in zip(out, out[1:]))
        self.assertEqual(starts, 3)
        self.assertEqual(set(out[-150:]), {0.0})
        self.cam.mm = 1000.0
        self.assertEqual(self.run_for(1.0)[-1], 0.3)

    def test_no_reading_backs_off_once_only(self):
        self.cam.mm = 200.0
        self.run_for(0.2)
        self.cam.mm = None
        out = self.run_for(8.0)
        self.assertEqual(sum(b == -0.25 != a for a, b in zip(out, out[1:])), 1)
        self.assertEqual(out[-1], 0.3)

    def test_frozen_camera_never_keeps_reversing(self):
        self.cam.mm = 200.0
        self.run_for(0.2)
        self.cam.frozen = True
        self.assertEqual(set(self.run_for(5.0)), {0.0})
        self.cam.frozen = False
        while self.run_for(DT)[0] >= 0.0:
            pass
        self.cam.frozen = True
        self.assertEqual(self.run_for(1.3)[-1], 0.0)

    def test_operator_can_reverse_out_but_not_drive_in(self):
        self.cam.mm = 200.0
        self.run_for(0.2, autonomous=False)
        self.assertEqual(set(self.run_for(3.0, 0.3, autonomous=False)), {0.0})
        self.assertEqual(set(self.run_for(3.0, -0.25, autonomous=False)), {-0.25})

    def test_operator_keeps_the_steering_at_an_obstacle(self):
        self.cam.mm = 200.0
        self.run_for(0.2, autonomous=False)
        self.assertEqual(self.guard.apply(0.8, 0.3, False, self.now + DT), (0.8, 0.0, False))

    def test_leaving_autonomous_cancels_the_recovery(self):
        self.cam.mm = 200.0
        while self.run_for(DT)[0] >= 0.0:
            pass
        self.assertEqual(set(self.run_for(3.0, 0.0, autonomous=False)), {0.0})


if __name__ == "__main__":
    unittest.main()
