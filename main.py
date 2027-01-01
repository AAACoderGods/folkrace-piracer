#!/usr/bin/env python3
"""
Main entry point for PiRacer Pro Folkrace Autonomous Vehicle.
Integrates OpenCV vision, Picamera2 capture, PID motion control, and sensor avoidance.
"""

import argparse
import logging
import math
import signal
import sys
import time

from config import AppConfig
from camera import Camera
from depth_camera import DepthCamera
from side_guide import SideGuide
from vision import RoadPerception
from controller import VehicleController
from sensors import RearSensors
from start_module import StartModule
from streamer import WebStreamer
from webcontrol import RemoteState, reverse_engage_throttle, SOURCE_AUTO, SOURCE_MANUAL, SOURCE_PAUSED
from oled import OLEDDisplay

try:
    import cv2
except ImportError:
    cv2 = None

DETECTION_MODES = ("edge_contours", "lane_line", "color_mask")

# Global running state flag
running = True


def signal_handler(signum, frame):
    """Handle termination signals safely."""
    global running
    logging.info(f"Termination signal {signum} received. Stopping vehicle...")
    running = False


def resolve_drive(remote: RemoteState, vehicle: VehicleController,
                  auto_steering: float, auto_throttle: float):
    """
    Pick the drive command for this frame.

    Priority: autonomous PID -> operator command -> deadman (0,0) -> paused (0,0).
    The last two are the safety net around an operator who stopped sending.
    """
    command = remote.resolve(time.monotonic())

    # A transition between driving modes must not inherit the integrator and
    # derivative history of the previous one.
    if remote.consume_pid_reset():
        vehicle.reset_pid()

    if command is None:
        return auto_steering, auto_throttle, SOURCE_AUTO
    return command.steering, command.throttle, command.source


def draw_mode_banner(frame, source: str):
    """
    Stamp the driving mode across the top of the video frame.

    The stream is where people actually look during a run, so an overlay is the
    most reliable way to make "this car is not driving itself" impossible to miss.
    Autonomous driving draws nothing, keeping a race-day feed clean.
    """
    if source == SOURCE_AUTO or cv2 is None:
        return

    if source == SOURCE_MANUAL:
        text, colour = "MANUAL CONTROL - NOT AUTONOMOUS", (0, 0, 220)
    elif source == SOURCE_PAUSED:
        text, colour = "PAUSED - CAR HELD", (0, 140, 255)
    else:
        text, colour = "DEADMAN - COMMANDS LOST", (0, 0, 220)

    width = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (width, 46), colour, -1)
    (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.putText(frame, text, (max(0, (width - text_width) // 2), 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


class DepthGuard:
    """
    Forward-obstacle guard built on the depth camera.

    Watches what is directly ahead; sensors.py watches behind.

    An emergency stop while driving autonomously is followed by a recovery:

        CLEAR --too close--> HOLD --still blocked--> REVERSE --far enough--> CLEAR
                              |  ^                      |
                 false alarm  |  +---- time limit ------+
                              +--> CLEAR

    It never moves the car in any other driving mode. There the guard only blocks
    forward throttle, so an operator can still back away from the obstacle.
    """

    CLEAR, HOLD, REVERSE = "clear", "hold", "reverse"

    _RECHECK_SAMPLES = 3    # New depth frames needed to judge after the wait.
    _STALE_S = 1.0          # Reversing without a new depth frame for this long stops.

    def __init__(self, camera: DepthCamera, config, control, remote):
        self.camera = camera
        self.config = config
        self.control = control
        self.remote = remote
        self.state = self.CLEAR
        self._since = 0.0
        self._samples = []
        self._attempts = 0
        self._clear_streak = 0
        self.last_frame = None
        self._last_fresh = 0.0
        self._last_log_ts = float("-inf")
        # Latest reading, also shown on the web console; None means "no usable depth
        # right now". The map behind it is in last_frame.
        self.last_distance_mm = None

    def interrupt(self):
        """The reverse was blocked from behind: wait and try again, at no cost."""
        if self.state == self.REVERSE:
            self._attempts -= 1
            self._hold(time.monotonic())

    def apply(self, steering: float, throttle: float, autonomous: bool = True, now=None):
        """
        Return (steering, throttle, is_emergency) after the depth guard has run.

        Steering is never used to dodge: this layer cannot see the walls the car
        would be steered into. Recovery reverses straight back.
        """
        now = time.monotonic() if now is None else now
        depth_frame = None
        try:
            _, depth_frame = self.camera.capture_frame()
        except Exception as e:
            logging.debug(f"Depth capture failed: {e}")

        # The sampler hands out the same array until it has a new one, and judging
        # one frame three times is not a re-check.
        fresh = depth_frame is not None and depth_frame is not self.last_frame
        if fresh:
            self.last_frame = depth_frame
            self._last_fresh = now
            self.last_distance_mm = self.camera.measure_obstacle_mm(depth_frame)
        elif depth_frame is None:
            self.last_distance_mm = None
        distance = self.last_distance_mm
        too_close = distance is not None and distance < self.config.emergency_stop_mm

        if not autonomous or not self.config.recovery_enable:
            self.state = self.CLEAR
            if too_close and (autonomous or throttle >= 0.0):
                self._log_stop(distance, now)
                # An operator keeps the steering: centring it here would make the servo
                # twitch every time the reading crosses the threshold.
                return (0.0, 0.0, True) if autonomous else (steering, 0.0, False)
            return self._limit(steering, throttle, distance)

        if self.state == self.CLEAR:
            if not too_close:
                return self._limit(steering, throttle, distance)
            self._log_stop(distance, now)
            self._attempts = 0
            self._hold(now)
            return 0.0, 0.0, True

        if self.state == self.HOLD:
            if now - self._since < self.config.recovery_wait_s:
                return 0.0, 0.0, True
            if fresh:
                self._samples.append(distance)
            if len(self._samples) < self._RECHECK_SAMPLES:
                return 0.0, 0.0, True
            if not self._still_blocked():
                logging.info("Depth guard: path is clear, driving on.")
                self.state = self.CLEAR
                return self._limit(steering, throttle, distance)
            if self._attempts >= self.config.recovery_max_attempts:
                self._samples = []      # Stay put, keep looking.
                return 0.0, 0.0, True
            self._attempts += 1
            self._clear_streak = 0
            self._since = now
            self.state = self.REVERSE
            logging.warning("Depth guard: obstacle confirmed, reversing (attempt %d/%d).",
                            self._attempts, self.config.recovery_max_attempts)

        # REVERSE
        if fresh:
            far_enough = distance is not None and distance > self.config.recovery_clear_mm
            self._clear_streak = self._clear_streak + 1 if far_enough else 0
        if self._clear_streak >= 2:
            logging.info("Depth guard: backed off to %.0f mm, driving on.", distance)
            self.state = self.CLEAR
            return 0.0, 0.0, True       # One neutral frame before going forward.
        if (now - self._since >= self.config.recovery_reverse_max_s
                or now - self._last_fresh > self._STALE_S):
            self._hold(now)
            return 0.0, 0.0, True

        # HOLD has just kept the ESC in neutral, so the engage sequence starts clean.
        # Clamped so config can never mean forward.
        reverse = reverse_engage_throttle(self.remote, now - self._since)
        if reverse is None:
            reverse = self.control.reverse_throttle
        reverse = max(-1.0, min(0.0, reverse))
        return 0.0, -reverse if self.control.invert_throttle else reverse, False

    def _hold(self, now: float):
        self.state = self.HOLD
        self._since = now
        self._samples = []

    def _still_blocked(self) -> bool:
        readings = sorted(d for d in self._samples if d is not None)
        if len(readings) * 2 > len(self._samples):
            return readings[len(readings) // 2] < self.config.emergency_stop_mm
        # No reading. Something nearer than min_depth_mm looks exactly like that, so
        # back off once; if there is still nothing to see after that, drive on.
        return self._attempts == 0

    def _limit(self, steering: float, throttle: float, distance):
        if distance is not None and distance < self.config.warning_mm:
            throttle = min(throttle, self.config.warning_throttle)
        return steering, throttle, False

    def _log_stop(self, distance: float, now: float):
        # At most once a second: a car held at a wall would log on every frame.
        if now - self._last_log_ts > 1.0:
            self._last_log_ts = now
            logging.warning("Depth guard: emergency stop, obstacle at %.0f mm.", distance)


def resolve_split_mode(config: AppConfig) -> str:
    """
    Decide how Camera should treat a side-by-side stereo frame.

    When the depth backend is "stereo", the module is known to be a dual-lens
    device, and the same device feeds the track camera. The auto heuristic can be
    defeated by a capture path that rescales the double-wide pair down to a normal
    aspect ratio before Camera sees it, so the split is forced in that case. The
    operator can still opt out with "never".
    """
    mode = (config.camera.split_stereo_frame or "auto").lower()
    if mode == "never":
        return mode
    stereo_depth = (config.depth.enable_depth
                    and (config.depth.backend or "").lower() == "stereo")
    if stereo_depth or config.side_guide.enable:
        if mode != "always":
            logging.info("Camera: forcing split_stereo_frame='always' because "
                         "stereo depth or side guidance is on -- the same dual-lens "
                         "device feeds the track camera.")
        return "always"
    return mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Folkrace Autonomous Driving on PiRacer Pro")
    # The only flag on purpose: everything else lives in config.py. Remote control is
    # the exception because it has to be a deliberate choice for this one run, not a
    # setting left on by accident in a competition.
    parser.add_argument("--debug", action="store_true",
                        help="Testing only: serve the web page with live tuning and manual "
                             "drive; the car starts PAUSED. Everything else is set in config.py")
    return parser.parse_args()


def main():
    global running

    if cv2 is not None:
        # Leave two of the four cores to the camera and the control loop. Stereo
        # matching would otherwise take all of them ten times a second.
        cv2.setNumThreads(2)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )

    # Register system signals for graceful exit
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    args = parse_args()

    # Load configuration
    config = AppConfig()
    if args.debug:
        config.remote.allow_tuning = True
        config.remote.allow_manual = True
        config.stream.enable_stream = True      # The controls live on the web page.
    if config.show_window or config.stream.enable_stream:
        config.vision.show_debug_window = True  # Draw the vision overlay they display.
    if config.vision.detection_mode not in DETECTION_MODES:
        # vision.py would silently fall back to edge_contours.
        sys.exit(f"config.py: VisionConfig.detection_mode is "
                 f"'{config.vision.detection_mode}', must be one of {', '.join(DETECTION_MODES)}")

    logging.info("=" * 50)
    logging.info(" Starting Folkrace PiRacer Pro Autonomous System")
    logging.info(f" Mode: {config.vision.detection_mode}")
    logging.info(f" Base Throttle: {config.control.base_throttle}")
    logging.info(f" Local GUI Display: {config.show_window}")
    logging.info(f" Web Browser Stream: {config.stream.enable_stream} (Port: {config.stream.port})")
    logging.info(f" Depth Camera: {config.depth.enable_depth} "
                 f"(backend: {config.depth.backend}, device: {config.depth.uvc_device})")
    logging.info(f" Stereo Side Guidance: {config.side_guide.enable}")
    logging.info(f" Web Live Tuning: {config.remote.allow_tuning} | Web Manual Control: {config.remote.allow_manual}")
    logging.info(f" Start Module: {config.start_module.enable}")
    logging.info(f" OLED Display: {config.oled.enable_oled}")
    logging.info("=" * 50)

    if config.remote.allow_manual:
        logging.warning("=" * 50)
        logging.warning(" MANUAL CONTROL ENABLED - TESTING ONLY")
        logging.warning(" The car starts PAUSED and waits for someone to hold ARM.")
        logging.warning(" A competition run must not use --debug.")
        logging.warning("=" * 50)

    # Initialize subsystems
    camera = Camera(
        width=config.camera.width,
        height=config.camera.height,
        framerate=config.camera.framerate,
        format=config.camera.format,
        split_stereo_frame=resolve_split_mode(config),
        stereo_eye=config.camera.stereo_eye,
        stereo_capture_width=config.camera.stereo_capture_width,
        stereo_capture_height=config.camera.stereo_capture_height,
        prefer_v4l2=config.camera.prefer_v4l2,
        # V4L2 节点与采集格式。
        #
        # v4l2_device 空串表示自动扫描 USB 节点。在这台 Pi 上必须让 Camera 跳过
        # /dev/video0（CSI/unicam，打开成功但永远读不出帧），否则它会认为相机
        # 正常、实际每帧都落到合成假图。camera.py 现在会读一帧验证后才宣告成功。
        #
        # 这 4 个格式/曝光参数也必须显式转发：Camera 用的是显式关键字传参，
        # 不是 **vars(config.camera)，任何漏传的字段都会静默使用 Camera.__init__
        # 的默认值。
        v4l2_device=config.camera.v4l2_device,
        v4l2_fourcc=config.camera.v4l2_fourcc,
        v4l2_auto_exposure_mode=config.camera.v4l2_auto_exposure_mode,
        v4l2_exposure_absolute=config.camera.v4l2_exposure_absolute,
        v4l2_gain=config.camera.v4l2_gain,
    )
    # Constructed only when enabled in config.py. Otherwise the depth camera is
    # simply absent, which is the same shape as "constructed but fell back to mock
    # with no obstacle ever in range".
    #
    # frame_source=camera：stereo 后端从 camera.py 取未切割的双目原始帧，而不是
    # 再打开一次同一块 UVC 设备。webui 显示的是 camera.py 切出来的单眼图，
    # 距离计算用的是完整双目帧——同一时刻的同一帧，两边不冲突。
    depth_camera = DepthCamera(config.depth, frame_source=camera) if config.depth.enable_depth else None
    depth_guard = DepthGuard(depth_camera, config.depth, config.control,
                             config.remote) if depth_camera is not None else None
    side_guide = SideGuide(config.side_guide, config.depth, camera) if config.side_guide.enable else None
    perception = RoadPerception(config.vision)
    vehicle = VehicleController(config.control)
    rear_sensors = RearSensors(config.sensor)
    start_module = StartModule(config.start_module)
    # Always constructed: without a streamer it is inert (resolve() returns None on
    # every frame), so the main loop never needs an "if remote is not None" branch.
    remote = RemoteState(config, config.remote)
    streamer = WebStreamer(
        host=config.stream.host,
        port=config.stream.port,
        jpeg_quality=config.stream.jpeg_quality,
        fps=config.stream.fps,
        remote=remote,
    ) if config.stream.enable_stream else None
    oled = OLEDDisplay(config.oled)

    try:
        camera.start()
        if depth_camera is not None:
            depth_camera.start()
        if side_guide is not None:
            side_guide.start()
        vehicle.start()
        rear_sensors.start()
        start_module.start()
        if streamer is not None:
            streamer.start()
        oled.start()
        logging.info("All subsystems initialized. Starting main control loop...")

        loop_period = 1.0 / config.target_loop_hz
        frame_count = 0
        fps_start_time = time.time()
        current_fps = 0.0

        max_frame_errors = config.max_consecutive_frame_errors
        consecutive_errors = 0
        was_allowed = False
        depth_grid, depth_grid_ts = None, 0.0
        wait_s = work_s = 0.0           # Waiting for the camera / everything else.

        while running:
            loop_start = time.time()

            # 0. Referee start module. Checked before the camera, so that a stop still
            #    works when frames fail.
            may_move = start_module.poll()
            if not may_move:
                vehicle.stop()
            elif not was_allowed:
                vehicle.reset_pid()     # Forget what was seen while waiting.
            was_allowed = may_move

            try:
                # 1. Capture camera frame
                frame = camera.capture_frame()
                captured = time.time()

                # Drawing and encoding cost more than driving: only when watched.
                draw = config.show_window or (streamer is not None and streamer.wants_frame())
                config.vision.show_debug_window = draw

                # 2. Vision perception: process road condition & calculate steering offset
                error, detected, debug_frame = perception.process_frame(frame)

                # 2b. Blend in which side is closer, in the same units as the vision
                #     error, so trim, invert and the PID treat both alike.
                vision_detected = detected
                if side_guide is not None:
                    error, detected = side_guide.blend(error, detected)

                # 3. Motion control calculation (PID + dynamic speed scaling).
                #    Computed on every frame even when a remote mode is in charge:
                #    a stale dt would fire a derivative spike on the switch back,
                #    and the tuning page wants the numbers. Nothing is actuated
                #    from it while a remote mode owns the car.
                auto_steering, auto_throttle = vehicle.compute_control(error, detected)
                if detected and not vision_detected:
                    # Steering on the side comparison alone: hold searching speed.
                    limit = max(config.control.min_throttle, config.control.throttle_deadband)
                    auto_throttle = max(-limit, min(limit, auto_throttle))

                # 4. Remote override (operator command, deadman hold, or paused)
                steering, throttle, drive_source = resolve_drive(
                    remote, vehicle, auto_steering, auto_throttle
                )

                if not may_move:
                    steering, throttle = 0.0, 0.0

                # 5. Depth guard (front): speed limit, emergency stop, recovery.
                is_emergency = False
                if depth_guard is not None:
                    steering, throttle, is_emergency = depth_guard.apply(
                        steering, throttle, autonomous=may_move and drive_source == SOURCE_AUTO)

                # 5b. Rear sensors have the last word on reversing, in every mode,
                #     including the reverse the depth guard just asked for.
                reversing = throttle != 0.0 and (
                    (throttle < 0.0) != config.control.invert_throttle)
                if reversing and rear_sensors.blocked():
                    throttle = 0.0
                    if depth_guard is not None:
                        depth_guard.interrupt()

                # 6. Apply actuator commands
                if is_emergency or not may_move:
                    vehicle.stop()
                else:
                    vehicle.set_drive(steering, throttle)

                # 6b. Update OLED display with current stats
                oled.update(throttle)

                # 7. Publish telemetry to the web console.
                #    The coarse depth grid rides along so the page can answer "how
                #    far is the wall under the cursor" without a second endpoint or
                #    a full-depth frame on the wire. It is a few kB and the page
                #    only polls it once a second, so this costs the drive link
                #    nothing measurable -- which matters, because that link is
                #    what the deadman timeout is counting.
                telemetry = {
                    "fps": round(current_fps, 1),
                    "steering": round(steering, 3),
                    "throttle": round(throttle, 3),
                    "detected": bool(detected),
                    "source": drive_source,
                }
                side_balance = side_guide.balance if side_guide is not None else None
                if side_guide is not None:
                    telemetry["side_balance"] = (round(side_balance, 3)
                                                 if side_balance is not None else None)
                rear_cm = rear_sensors.distance_cm()
                # inf (clear) is not valid JSON.
                telemetry["rear_cm"] = (round(rear_cm, 1) if rear_cm is not None
                                        and math.isfinite(rear_cm) else None)
                if depth_guard is not None:
                    nearest = depth_guard.last_distance_mm
                    telemetry["depth_mm"] = round(nearest, 1) if nearest is not None else None
                    if (streamer is not None and streamer.output.viewers > 0
                            and captured - depth_grid_ts >= 0.5):
                        depth_grid_ts = captured
                        depth_grid = depth_camera.depth_grid(depth_guard.last_frame)
                    telemetry["depth_grid"] = depth_grid
                remote.publish_telemetry(telemetry)

                # 8. Compose telemetry visual frame for GUI and/or Web Stream
                visual_output_frame = debug_frame if draw else None
                if visual_output_frame is not None and cv2 is not None:
                    overlay_text = f"FPS: {current_fps:.1f} | Steer: {steering:+.2f} | Thr: {throttle:.2f}"
                    if side_guide is not None:
                        # Positive: left side closer, steering right.
                        overlay_text += (" | Side: n/a" if side_balance is None
                                         else f" | Side: {side_balance:+.2f}")
                    if rear_cm is not None:
                        overlay_text += (f" | Rear: {rear_cm:.0f}cm" if math.isfinite(rear_cm)
                                         else " | Rear: clear")
                    cv2.putText(visual_output_frame, overlay_text, (20, visual_output_frame.shape[0] - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    draw_mode_banner(visual_output_frame, drive_source)
                    if not may_move:
                        cv2.putText(visual_output_frame, f"START MODULE: {start_module.state.upper()}",
                                    (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                    if depth_guard is not None and depth_guard.state != DepthGuard.CLEAR:
                        cv2.putText(visual_output_frame, f"OBSTACLE: {depth_guard.state.upper()}",
                                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                # Push to Web Streamer (browser view on PC/phone)
                if streamer is not None and visual_output_frame is not None:
                    streamer.update_frame(visual_output_frame)

                # Local OpenCV GUI window display (if enabled)
                if config.show_window and visual_output_frame is not None and cv2 is not None:
                    cv2.imshow("PiRacer Folkrace Vision", visual_output_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:  # 'q' or ESC
                        logging.info("Exit requested via GUI key press.")
                        break

                # FPS calculation (only counts fully processed frames)
                frame_count += 1
                wait_s += captured - loop_start
                work_s += time.time() - captured
                elapsed_fps = time.time() - fps_start_time
                if elapsed_fps >= 1.0:
                    current_fps = frame_count / elapsed_fps
                    logging.info(f"Running @ {current_fps:.1f} FPS | Steer: {steering:+.2f} | "
                                 f"Throttle: {throttle:.2f} | per frame: camera wait "
                                 f"{wait_s / frame_count * 1000:.0f} ms, decode "
                                 f"{camera.decode_ms:.0f} ms, work {work_s / frame_count * 1000:.0f} ms")
                    frame_count = 0
                    wait_s = work_s = 0.0
                    fps_start_time = time.time()

            except Exception as e:
                # A single dropped frame must not end the run — only sustained failure should.
                consecutive_errors += 1
                vehicle.stop()      # Do not keep driving on the last command.
                logging.error(f"Frame processing error ({consecutive_errors}/{max_frame_errors}): {e}", exc_info=True)
                if consecutive_errors >= max_frame_errors:
                    logging.error("Persistent frame errors detected. Stopping vehicle for safety.")
                    break
            else:
                consecutive_errors = 0

            # Sleep to maintain target loop frequency (also throttles the error path)
            process_duration = time.time() - loop_start
            sleep_time = loop_period - process_duration
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        logging.info("KeyboardInterrupt received.")
    except Exception as e:
        logging.error(f"Unexpected error in main loop: {e}", exc_info=True)
    finally:
        logging.info("Cleaning up and stopping vehicle...")
        vehicle.stop()
        if side_guide is not None:
            side_guide.stop()
        camera.stop()
        if depth_camera is not None:
            depth_camera.stop()
        rear_sensors.cleanup()
        if streamer is not None:
            streamer.stop()
        oled.stop()
        if cv2 is not None:
            cv2.destroyAllWindows()
        logging.info("System terminated safely.")


if __name__ == "__main__":
    main()
