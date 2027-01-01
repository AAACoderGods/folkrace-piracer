"""
Aligned SGBM matching for the dual-lens camera, shared by depth_camera.py (ranging),
side_guide.py (left/right comparison) and the calibration scripts.

The two lenses are neither parallel nor level. Two offsets describe that:

* infinity_disparity_ratio: disparity of an infinitely distant point, as a fraction
  of the eye width. It is negative here, so everything beyond about 2 m has a
  negative disparity that a matcher starting at 0 cannot find. The right eye is
  shifted before matching to bring those back into range.
* vertical_offset_ratio: how much lower a point sits in the left eye, as a fraction
  of the frame height.

After removing both, distance is simply
    depth_mm = stereo_scale_mm_px * (MATCH_W / stereo_width) / disparity
"""

from typing import Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

MATCH_W, MATCH_H = 320, 240     # Matching resolution per eye.
# Pair aspect ratio the lens offsets were measured at (2560x1080).
CALIBRATED_ASPECT = 2560.0 / 1080.0
_MIN_INFINITY_PX = 4            # Head room for noise around infinity.


def _preshift(config) -> int:
    return max(0, int(np.ceil(_MIN_INFINITY_PX
                              - config.stereo_infinity_disparity_ratio * MATCH_W)))


def max_disparity(config, num_disparities: Optional[int] = None) -> float:
    """Largest disparity aligned_disparity() can return; sets the nearest distance."""
    count = int(num_disparities or config.stereo_num_disparities)
    return count - 1 - _preshift(config) - config.stereo_infinity_disparity_ratio * MATCH_W


def _sgbm_mode_flag(name: str) -> int:
    """Resolve "sgbm"/"3way"/"hh"/"hh4"; anything unknown means "3way"."""
    return {
        "sgbm": cv2.STEREO_SGBM_MODE_SGBM,
        "hh": cv2.STEREO_SGBM_MODE_HH,
        "hh4": cv2.STEREO_SGBM_MODE_HH4,
    }.get((name or "").strip().lower(), cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def split_eyes(frame: np.ndarray, swap_eyes: bool = False):
    half = frame.shape[1] // 2
    left, right = frame[:, :half], frame[:, half:2 * half]
    return (right, left) if swap_eyes else (left, right)


def aligned_disparity(frame: np.ndarray, config,
                      num_disparities: Optional[int] = None,
                      rows: Tuple[int, int] = (0, MATCH_H)) -> np.ndarray:
    """
    Match one side-by-side frame. `config` is a DepthCameraConfig.

    Returns a MATCH_H x MATCH_W float32 map of disparity relative to infinity, so
    it is proportional to 1/distance. 0 = at or beyond infinity, NaN = no match.
    Only `rows` (first, last + 1) are matched; the others are NaN. Time scales with them.
    """
    size = (MATCH_W, MATCH_H)
    left, right = (cv2.cvtColor(cv2.resize(eye, size, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
                   for eye in split_eyes(frame, config.stereo_swap_eyes))

    preshift = _preshift(config)
    shift = np.float32([[1, 0, -preshift],
                        [0, 1, config.stereo_vertical_offset_ratio * MATCH_H]])
    right = cv2.warpAffine(right, shift, size, borderMode=cv2.BORDER_REPLICATE)

    clip = float(config.stereo_clahe_clip_limit)
    if clip > 0.0:
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        left, right = clahe.apply(left), clahe.apply(right)

    # SGBM never matches the first numDisparities columns. Unpadded, that would
    # blind the left part of the picture.
    count = max(16, int(num_disparities or config.stereo_num_disparities) // 16 * 16)
    top, bottom = max(0, rows[0]), min(MATCH_H, rows[1])
    left, right = (cv2.copyMakeBorder(eye[top:bottom], 0, 0, count, 0, cv2.BORDER_REPLICATE)
                   for eye in (left, right))
    block = max(3, int(config.stereo_block_size) | 1)
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=count, blockSize=block,
        P1=8 * block * block, P2=32 * block * block,
        disp12MaxDiff=int(config.stereo_disp12_max_diff),
        uniquenessRatio=int(config.stereo_uniqueness_ratio),
        speckleWindowSize=int(config.stereo_speckle_window_size),
        speckleRange=int(config.stereo_speckle_range),
        preFilterCap=int(config.stereo_pre_filter_cap),
        mode=_sgbm_mode_flag(config.stereo_sgbm_mode))
    raw = matcher.compute(left, right)[:, count:]

    at_infinity = preshift + config.stereo_infinity_disparity_ratio * MATCH_W
    disparity = np.maximum(raw.astype(np.float32) / 16.0 - at_infinity, 0.0)
    # Reject matches against padding: near the frame edges a point is visible to
    # one eye only, and what SGBM finds in the replicated border is fiction.
    matched_x = np.arange(MATCH_W) - raw / 16.0
    disparity[(raw <= 0) | (matched_x < 0) | (matched_x >= MATCH_W - preshift)] = np.nan
    if (top, bottom) == (0, MATCH_H):
        return disparity
    full = np.full((MATCH_H, MATCH_W), np.nan, dtype=np.float32)
    full[top:bottom] = disparity
    return full
