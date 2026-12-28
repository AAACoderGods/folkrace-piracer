"""Rear sensor tests against a simulated HC-SR04 and clock; no hardware needed."""
import logging
import math
import unittest
from unittest.mock import patch

import sensors
from config import AppConfig
from main import DepthGuard
from test_depth_guard import FakeDepth


class FakeGPIO:
    OUT, IN, BCM, LOW, HIGH, PUD_DOWN = 0, 1, 11, 0, 1, 21

    def __init__(self):
        self.time = 0.0
        self.echo_cm = {}       # echo pin -> distance; missing = not connected
        self.pulse = {}
        self.trig_to_echo = {5: 6, 16: 26}

    def output(self, pin, level):
        echo = self.trig_to_echo[pin]
        if level == self.LOW and echo in self.echo_cm:
            start = self.time + 0.0005
            self.pulse[echo] = (start, start + self.echo_cm[echo] / 17150.0)

    def input(self, pin):
        start, end = self.pulse.get(pin, (0.0, 0.0))
        return int(start <= self.time < end)

    def sleep(self, seconds):
        self.time += seconds


class RearSensorTests(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.gpio = FakeGPIO()
        for name, value in (("GPIO", self.gpio), ("_sleep", self.gpio.sleep),
                            ("_now", lambda: self.gpio.time)):
            patcher = patch.object(sensors, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.rear = sensors.RearSensors(AppConfig().sensor)

    def sample(self, rounds=2):
        for _ in range(rounds):
            for sensor in self.rear.sensors:
                sensor.sample()
                self.gpio.time += 0.06

    def test_distance_and_threshold(self):
        self.gpio.echo_cm = {6: 100.0, 26: 35.0}
        self.sample()
        self.assertAlmostEqual(self.rear.distance_cm(), 35.0, delta=2.0)
        self.assertFalse(self.rear.blocked())
        self.gpio.echo_cm[6] = 12.0
        self.sample()
        self.assertTrue(self.rear.blocked())

    def test_nothing_in_range_is_clear(self):
        self.gpio.echo_cm = {6: 650.0, 26: 650.0}
        self.sample()
        self.assertTrue(math.isinf(self.rear.distance_cm()))
        self.assertFalse(self.rear.blocked())

    def test_unconnected_sensors_never_block(self):
        self.sample()
        self.assertIsNone(self.rear.distance_cm())
        self.assertFalse(self.rear.blocked())
        self.gpio.echo_cm = {26: 10.0}      # Only one fitted: it still counts.
        self.sample()
        self.assertTrue(self.rear.blocked())

    def test_disconnected_while_running_is_dropped(self):
        self.gpio.echo_cm = {6: 10.0, 26: 100.0}
        self.sample()
        self.assertTrue(self.rear.blocked())
        del self.gpio.echo_cm[6]
        self.sample(12)
        self.assertFalse(self.rear.sensors[0].connected)
        self.assertFalse(self.rear.blocked())

    def test_blocked_recovery_waits_and_keeps_its_attempts(self):
        cfg = AppConfig()
        guard = DepthGuard(FakeDepth(), cfg.depth, cfg.control, cfg.remote)
        guard.camera.mm = 200.0
        now, reversing_steps = 100.0, 0
        with patch("main.time.monotonic", lambda: now):
            for step in range(900):
                now += 1.0 / 30.0
                _, throttle, _ = guard.apply(0.0, 0.3, True, now)
                if throttle < 0.0:
                    if step < 750:
                        guard.interrupt()       # Something is behind the car.
                    else:
                        reversing_steps += 1    # It moved away.
        self.assertGreater(reversing_steps, 0)


if __name__ == "__main__":
    unittest.main()
