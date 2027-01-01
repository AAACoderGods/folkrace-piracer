"""
Competition start module (startmodule.com, also called Robot Start Module).

The referee starts and stops all robots with one infrared remote. The module turns
that into two logic levels:

                 START   KILL
    powered on     0       1
    started        1       1
    stopped        0       0

While StartModuleConfig.enable is set, the car does not move in any driving mode until
START has risen and the start delay is over. A stop is final until the program is
restarted; the module itself also needs a power cycle before it accepts a new start.

Both inputs are pulled down, so a loose wire reads as "stopped".

Wiring: power the module from 3.3 V, never 5 V. Its outputs follow its supply and the
Pi's inputs do not tolerate 5 V. Run `python3 start_module.py` for a live readout.
"""

import logging
import time
from typing import Optional

from config import StartModuleConfig

try:
    import RPi.GPIO as GPIO
except (ImportError, RuntimeError):
    GPIO = None


class StartModule:
    """Call poll() once per loop; the car may move only when it returns True."""

    NOT_READY, READY, COUNTDOWN, RUNNING, STOPPED = (
        "not ready", "ready", "countdown", "running", "stopped")

    _CONFIRM = 2    # Equal reads in a row, so motor noise cannot start or stop the car.

    def __init__(self, config: StartModuleConfig):
        self.config = config
        self.state = self.NOT_READY if config.enable else self.RUNNING
        self._available = False
        self._levels = None         # Last confirmed (start, kill).
        self._candidate = None
        self._repeats = 0
        self._go_at = 0.0

    def start(self):
        if not self.config.enable:
            return
        if GPIO is None:
            logging.error("Start module is enabled but RPi.GPIO is missing: the car will not move.")
            return
        try:
            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.config.start_pin, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
            if self.config.kill_pin >= 0:
                GPIO.setup(self.config.kill_pin, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
        except Exception as e:
            logging.error("Start module GPIO setup failed, the car will not move: %s", e)
            return
        self._available = True
        logging.info("Start module enabled (START GPIO %d, KILL GPIO %d).",
                     self.config.start_pin, self.config.kill_pin)

    def poll(self, now: Optional[float] = None) -> bool:
        if not self.config.enable:
            return True
        if not self._available:
            return False
        now = time.monotonic() if now is None else now
        self._read()
        if self._levels is None:
            return False
        started, alive = self._levels

        if self.state == self.NOT_READY:
            # START already high means the module still remembers the last match.
            if alive and not started:
                self._enter(self.READY)
        elif self.state == self.READY:
            if not alive:
                self._enter(self.NOT_READY)
            elif started:
                self._go_at = now + self.config.start_delay_s
                self._enter(self.COUNTDOWN)
        elif self.state in (self.COUNTDOWN, self.RUNNING):
            if not (started and alive):
                self._enter(self.STOPPED)
            elif self.state == self.COUNTDOWN and now >= self._go_at:
                self._enter(self.RUNNING)
        return self.state == self.RUNNING

    def _read(self):
        try:
            levels = (bool(GPIO.input(self.config.start_pin)),
                      self.config.kill_pin < 0 or bool(GPIO.input(self.config.kill_pin)))
        except Exception as e:
            logging.error("Start module read failed: %s", e)
            levels = (False, False)
        self._repeats = self._repeats + 1 if levels == self._candidate else 1
        self._candidate = levels
        if self._repeats >= self._CONFIRM:
            self._levels = levels

    def _enter(self, state: str):
        self.state = state
        logging.warning("Start module: %s.", state)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = StartModuleConfig()
    settings.enable = True      # Readout only; this never drives the car.
    module = StartModule(settings)
    module.start()
    try:
        while module._available:
            module.poll()
            time.sleep(0.05)
            if module._levels is not None:
                print("START %d  KILL %d  %-10s" % (*module._levels, module.state),
                      end="\r", flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        if module._available:
            GPIO.cleanup()
