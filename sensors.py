"""
Rear ultrasonic sensors (HC-SR04) for PiRacer Pro.

The camera covers the front; these answer the one question it cannot: is there room
to reverse? They only ever stop a reverse. They do not steer and do not affect
driving forward.

There is no enable switch. An HC-SR04 raises ECHO after every trigger whether or not
it sees anything, so a sensor that never does is not connected and is ignored. With
none connected the car reverses exactly as it would without this module.

Wiring (plain 5 V HC-SR04): ECHO must go through a 1k / 2k divider, never straight to
a GPIO. Run `python3 sensors.py` for a live readout.
"""

import logging
import math
import threading
import time
from typing import List, Optional

from config import SensorConfig

try:
    import RPi.GPIO as GPIO
except (ImportError, RuntimeError):
    GPIO = None

# Replaced by the tests with a simulated clock.
_now = time.monotonic
_sleep = time.sleep

_CM_PER_S = 34300.0 / 2.0       # There and back.
_RISE_TIMEOUT_S = 0.010         # A connected sensor answers within about 1 ms.
_MAX_ECHO_S = 0.025             # About 4 m, the limit of the sensor.
_POLL_S = 0.00005               # Yield while polling: a busy loop would starve vision.
_LOST_AFTER = 10                # Consecutive unanswered triggers.


class UltrasonicSensor:
    """One HC-SR04."""

    def __init__(self, name: str, trig_pin: int, echo_pin: int):
        self.name = name
        self.trig_pin = trig_pin
        self.echo_pin = echo_pin
        self.connected = False
        self._misses = 0
        self._readings: List[float] = []

    def setup(self):
        GPIO.setup(self.trig_pin, GPIO.OUT, initial=GPIO.LOW)
        # Pull-down: an unconnected ECHO must read as silence, not as noise.
        GPIO.setup(self.echo_pin, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)

    def measure(self) -> Optional[float]:
        """Distance in cm, inf when nothing is in range, None when it did not answer."""
        if GPIO.input(self.echo_pin):
            return None         # Still busy with the previous pulse.
        GPIO.output(self.trig_pin, GPIO.HIGH)
        _sleep(0.00001)
        GPIO.output(self.trig_pin, GPIO.LOW)

        triggered = _now()
        while not GPIO.input(self.echo_pin):
            if _now() - triggered > _RISE_TIMEOUT_S:
                return None
            _sleep(_POLL_S)
        rise = _now()
        while GPIO.input(self.echo_pin):
            if _now() - rise > _MAX_ECHO_S:
                return math.inf
            _sleep(_POLL_S)
        return (_now() - rise) * _CM_PER_S

    def sample(self):
        """Take one measurement and update the state read by distance()."""
        reading = self.measure()
        if reading is None:
            self._misses += 1
            if self.connected and self._misses >= _LOST_AFTER:
                self.connected = False
                self._readings = []
                logging.warning("Rear sensor (%s) stopped answering; check its wiring. "
                                "Reversing is no longer guarded on that side.", self.name)
            return
        self._misses = 0
        # Rebind instead of mutating: the main loop reads this from another thread.
        self._readings = (self._readings + [reading])[-2:]
        if not self.connected:
            self.connected = True
            logging.info("Rear sensor (%s) detected.", self.name)

    def distance(self) -> Optional[float]:
        # The nearer of the last two: a delayed thread or a glancing echo makes a
        # reading too long, so the shorter one is the safer one to believe.
        readings = self._readings
        return min(readings) if readings else None


class RearSensors:
    """Both rear sensors, sampled in turn on a background thread."""

    def __init__(self, config: SensorConfig):
        self.config = config
        self.sensors = [
            UltrasonicSensor("left", config.rear_left_trig_pin, config.rear_left_echo_pin),
            UltrasonicSensor("right", config.rear_right_trig_pin, config.rear_right_echo_pin),
        ]
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._was_blocked = False

    def start(self):
        if GPIO is None:
            logging.warning("RPi.GPIO not available: reversing is not guarded.")
            return
        try:
            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            for sensor in self.sensors:
                sensor.setup()
        except Exception as e:
            logging.error("Rear sensor GPIO setup failed, reversing is not guarded: %s", e)
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="rear-sensors", daemon=True)
        self._thread.start()

    def _loop(self):
        rounds = 0
        idle_s = 0.0
        error_logged = False
        while not self._stop_event.is_set():
            for sensor in self.sensors:
                try:
                    sensor.sample()
                except Exception as e:
                    if not error_logged:
                        error_logged = True
                        logging.warning("Rear sensor (%s) failed: %s", sensor.name, e)
                # One at a time, with a pause, so neither hears the other's echo.
                if self._stop_event.wait(self.config.rear_ping_interval_s):
                    return
            if idle_s and any(s.connected for s in self.sensors):
                idle_s = 0.0
            if idle_s and self._stop_event.wait(idle_s):
                return
            rounds += 1
            if rounds == 5:
                missing = [s.name for s in self.sensors if not s.connected]
                if len(missing) == len(self.sensors):
                    # Waiting for answers costs CPU time. Look again now and then only.
                    idle_s = 1.0
                if missing:
                    logging.warning("Rear sensor not detected: %s. Reversing is not "
                                    "guarded there.", ", ".join(missing))

    def distance_cm(self) -> Optional[float]:
        """Nearest obstacle behind the car; inf = clear, None = no sensor connected."""
        distances = [d for d in (s.distance() for s in self.sensors) if d is not None]
        return min(distances) if distances else None

    def blocked(self) -> bool:
        """True when reversing would hit something. Non-blocking."""
        distance = self.distance_cm()
        blocked = distance is not None and distance < self.config.rear_stop_cm
        if blocked and not self._was_blocked:
            logging.warning("Rear obstacle at %.0f cm: reverse blocked.", distance)
        self._was_blocked = blocked
        return blocked

    def cleanup(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
            try:
                GPIO.cleanup()
            except Exception as e:
                logging.error("Error during GPIO cleanup: %s", e)


def _format(distance: Optional[float]) -> str:
    if distance is None:
        return "not connected"
    return "clear" if math.isinf(distance) else f"{distance:5.1f} cm"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rear = RearSensors(SensorConfig())
    rear.start()
    try:
        while GPIO is not None:
            time.sleep(0.3)
            left, right = (_format(s.distance()) for s in rear.sensors)
            print(f"left: {left:>13} | right: {right:>13} | "
                  f"{'BLOCKED' if rear.blocked() else 'ok'}")
    except KeyboardInterrupt:
        pass
    finally:
        rear.cleanup()
