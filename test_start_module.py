"""Start module sequence on simulated pins; no hardware needed."""
import logging
import unittest
from unittest.mock import patch

import start_module
from config import AppConfig, StartModuleConfig
from start_module import StartModule


class FakeGPIO:
    BCM, IN, PUD_DOWN = 11, 1, 21

    def __init__(self):
        self.levels = {}

    def input(self, pin):
        return self.levels.get(pin, 0)      # Pulled down when nothing is connected.

    def setwarnings(self, flag): pass
    def setmode(self, mode): pass
    def setup(self, pin, direction, pull_up_down=None): pass


class StartModuleTests(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.gpio = FakeGPIO()
        patcher = patch.object(start_module, "GPIO", self.gpio)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cfg = StartModuleConfig(enable=True, start_delay_s=5.0)
        self.now = 100.0
        self.module = StartModule(self.cfg)
        self.module.start()

    def run_for(self, seconds, start=None, kill=None):
        """Set the pins, poll at 30 Hz, and return how often movement was allowed."""
        if start is not None:
            self.gpio.levels = {self.cfg.start_pin: start, self.cfg.kill_pin: kill}
        moves = 0
        for _ in range(round(seconds * 30)):
            self.now += 1 / 30
            moves += self.module.poll(self.now)
        return moves

    def test_disabled_by_default_and_then_never_holds_the_car(self):
        self.assertFalse(AppConfig().start_module.enable)
        self.assertTrue(StartModule(StartModuleConfig()).poll())

    def test_waits_for_start_then_five_seconds(self):
        self.assertEqual(self.run_for(3.0, 0, 1), 0)
        self.assertEqual(self.run_for(4.9, 1, 1), 0)
        self.assertGreater(self.run_for(0.5), 5)

    def test_stop_is_immediate_and_final(self):
        self.run_for(1.0, 0, 1)
        self.run_for(6.0, 1, 1)
        self.assertLessEqual(self.run_for(1.0, 0, 0), 1)
        self.run_for(1.0, 0, 1)
        self.assertEqual(self.run_for(10.0, 1, 1), 0)

    def test_stop_during_the_countdown(self):
        self.run_for(1.0, 0, 1)
        self.run_for(2.0, 1, 1)
        self.assertEqual(self.run_for(10.0, 0, 0), 0)

    def test_module_still_started_from_the_last_match_does_not_go(self):
        self.assertEqual(self.run_for(10.0, 1, 1), 0)

    def test_nothing_connected_does_not_go(self):
        self.assertEqual(self.run_for(10.0), 0)

    def test_single_noisy_read_is_ignored(self):
        self.run_for(1.0, 0, 1)
        self.run_for(6.0, 1, 1)
        self.run_for(1 / 30, 0, 0)
        self.assertEqual(self.run_for(1.0, 1, 1), 30)

    def test_kill_pin_is_optional(self):
        self.cfg.kill_pin = -1
        self.run_for(1.0, 0, 0)
        self.assertGreater(self.run_for(6.0, 1, 0), 0)

    def test_missing_gpio_holds_the_car(self):
        with patch.object(start_module, "GPIO", None):
            module = StartModule(self.cfg)
            module.start()
            self.assertFalse(module.poll())


if __name__ == "__main__":
    unittest.main()
