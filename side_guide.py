"""
Left/right clearance guidance from the dual-lens camera.

Answers one question for the line follower: which side is closer? The answer has
the same meaning and sign as RoadPerception's error (positive = steer right), so
the two are blended before the PID and every later safety layer still applies.

It matches on its own thread (see stereo_match.py) instead of reading
depth_camera.py's map, so it works without DepthCameraConfig.enable_depth and regardless of
the disparity engine selected there.

Closeness (disparity minus the disparity at infinity) is proportional to
1/distance. With a wall at distance L on the left and R on the right,
(1/L - 1/R) / (1/L + 1/R) = (R - L) / (R + L): the car's offset from the middle of
the corridor. The mm*px scale cancels out, so a poor distance calibration does not
affect it; only the lens offsets in DepthCameraConfig do.
"""

import logging
import math
import threading
import time
from typing import Optional, Tuple

import numpy as np

from config import DepthCameraConfig, SideGuideConfig
from stereo_match import CALIBRATED_ASPECT, MATCH_W, aligned_disparity

try:
    import cv2
except ImportError:
    cv2 = None

# Nearest resolvable distance is roughly 0.3 m; closer still reads as very close
# or as no match, and a small range keeps this cheap.
_NUM_DISPARITIES = 64


class SideGuide:
    """Background sampler plus a smooth, non-blocking blend for the main loop."""

    def __init__(self, config: SideGuideConfig, stereo: DepthCameraConfig, frame_source):
        self.config = config
        self._source = frame_source
        self._stereo = stereo   # Lens offsets and matcher settings.
        self._lock = threading.Lock()
        self._sample: Optional[Tuple[float, float]] = None   # (monotonic time, balance)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._aspect_checked = False
        # Main-loop side only: low-passed guidance and blend weight.
        self._value = 0.0
        self._weight = 0.0
        self._last_blend: Optional[float] = None

    def start(self):
        if cv2 is None:
            logging.warning("Side guide: OpenCV is missing; steering uses vision only.")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="side-guide", daemon=True)
        self._thread.start()
        logging.info("Side guide started (%d Hz, weight %.2f).",
                     self.config.target_fps, self.config.weight)

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    # ------------------------------------------------------------------
    # Main loop side
    # ------------------------------------------------------------------

    def blend(self, error: float, detected: bool,
              now: Optional[float] = None) -> Tuple[float, bool]:
        """
        Merge the side guidance into the vision error.

        Returns (error, usable). Both the guidance and its weight are low-passed:
        samples arrive slower than the main loop runs, and feeding the steps
        straight to the PID would kick the derivative term on every new sample.
        """
        now = time.monotonic() if now is None else now
        with self._lock:
            sample = self._sample
        fresh = sample is not None and now - sample[0] <= self.config.max_age_s

        dt = 0.0 if self._last_blend is None else max(0.0, now - self._last_blend)
        self._last_blend = now
        alpha = 1.0 - math.exp(-dt / max(1e-3, self.config.smoothing_s))
        if fresh:
            self._value += alpha * (sample[1] - self._value)
        self._weight += alpha * ((self.config.weight if fresh else 0.0) - self._weight)

        if not detected:
            # Vision has no opinion, so there is nothing to weigh against.
            return (self._value, True) if fresh else (error, False)
        return (1.0 - self._weight) * error + self._weight * self._value, True

    @property
    def balance(self) -> Optional[float]:
        """Latest raw sample for display, or None when missing or stale."""
        with self._lock:
            sample = self._sample
        if sample is None or time.monotonic() - sample[0] > self.config.max_age_s:
            return None
        return sample[1]

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------

    def closeness_map(self, frame: np.ndarray) -> np.ndarray:
        """Per-pixel closeness (proportional to 1/distance); NaN = no match."""
        return aligned_disparity(frame, self._stereo, _NUM_DISPARITIES)

    def side_balance(self, closeness: np.ndarray) -> Optional[float]:
        """
        (left - right) / (left + right) closeness in [-1, 1]; positive = left side
        is closer = steer right. None when either side has too few matches.
        """
        h, w = closeness.shape
        band = closeness[int(h * self.config.band_top_ratio):
                         int(h * self.config.band_bottom_ratio)]
        side_w = max(1, int(w * self.config.side_width_ratio))
        sides = []
        for patch in (band[:, :side_w], band[:, w - side_w:]):
            valid = patch[np.isfinite(patch)]
            if patch.size == 0 or valid.size < patch.size * self.config.min_valid_ratio:
                return None
            sides.append(float(np.percentile(valid, self.config.closeness_percentile)))

        left, right = sides
        # The floor fades the guidance out when both sides are far away, where the
        # ratio of two tiny numbers would be noise.
        total = max(left + right, 2.0 * self.config.far_closeness_ratio * MATCH_W)
        balance = (left - right) / total
        if abs(balance) < self.config.deadband:
            return 0.0
        return float(np.clip(balance, -1.0, 1.0))

    def _check_aspect(self, frame: np.ndarray):
        if self._aspect_checked:
            return
        self._aspect_checked = True
        h, w = frame.shape[:2]
        if abs(w / h / CALIBRATED_ASPECT - 1.0) > 0.05:
            logging.warning(
                "Side guide: stereo frame is %dx%d but the lens offsets were measured "
                "at 2560x1080. Check that a centred car reads about 0 before driving.",
                w, h)

    def _loop(self):
        period = 1.0 / max(1, self.config.target_fps)
        last_frame = None
        error_logged = False
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                frame = self._source.latest_stereo_frame()
                # The same object means the camera stalled: let the sample go stale.
                if frame is not None and frame is not last_frame:
                    last_frame = frame
                    self._check_aspect(frame)
                    balance = self.side_balance(self.closeness_map(frame))
                    with self._lock:
                        self._sample = None if balance is None else (started, balance)
            except Exception as e:
                if not error_logged:
                    error_logged = True
                    logging.warning("Side guide: sample failed: %s", e)
            self._stop_event.wait(max(0.0, period - (time.monotonic() - started)))
