#!/usr/bin/env python3
"""
双目深度相机诊断工具。

当"测距不准"或"经常读不出"时，跑一下这个脚本。它会完整走一遍运行时的管线
（对齐 -> CLAHE -> SGBM -> 深度换算，见 stereo_match.py），并把每一步的
中间结果保存成 PNG，同时打印统计。

生成的图（默认保存在 ./stereo_debug/ 目录下）：
    left.png      原始左眼图（灰度化前）
    right.png     原始右眼图（灰度化前）
    disparity.png 视差图（伪彩色，越亮表示视差越大即越近）
    depth.png     深度图（伪彩色，红色越深越近）
    overlay.png   左右图并排，并画 5 条水平参考线

如果 disparity.png 一片黑 → SGBM 匹配失败，问题在图像或参数
overlay.png 里左右眼有固定的上下错位是正常的，由 stereo_vertical_offset_ratio 校正
如果 disparity.png 有内容但 depth.png 颜色不对 → 标定值不准
如果 left/right 有内容但 overlay 里左右眼"看起来一模一样" → 相机是单目的

用法：
    python3 test_stereo_debug.py
    python3 test_stereo_debug.py --distance 800
    python3 test_stereo_debug.py --swap-eyes
    python3 test_stereo_debug.py --out-dir /tmp/stereo_dbg --samples 10
"""

import argparse
import os
import sys
import time

try:
    import cv2
except ImportError:
    print("缺少 OpenCV：pip install opencv-python")
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    print("缺少 numpy：pip install numpy")
    sys.exit(1)

# 从 config.py 读取参数，保证诊断与运行时完全一致。
try:
    from config import DepthCameraConfig
    from stereo_match import MATCH_W, aligned_disparity, max_disparity, split_eyes
    _CFG = DepthCameraConfig()
except ImportError as e:
    print("需要与 config.py、stereo_match.py 放在同一目录：%s" % e)
    sys.exit(1)


def _cfg(name, default):
    if _CFG is not None and hasattr(_CFG, name):
        return getattr(_CFG, name)
    return default


def parse_args():
    p = argparse.ArgumentParser(description="双目相机诊断")
    p.add_argument("--device", type=str, default="",
                   help="V4L2 节点，默认扫描第一个能出帧的 USB 视频节点")
    p.add_argument("--width", type=int, default=1280, help="总帧宽，默认 1280")
    p.add_argument("--height", type=int, default=480, help="帧高，默认 480")
    p.add_argument("--distance", type=float, default=None,
                   help="已知目标距离（mm），用来核对 scale")
    p.add_argument("--samples", type=int, default=5,
                   help="采样几帧，取有效像素最多的一帧保存，默认 5")
    p.add_argument("--out-dir", type=str, default="stereo_debug")
    p.add_argument("--swap-eyes", action="store_true",
                   default=bool(_cfg("stereo_swap_eyes", False)),
                   help="翻转左右眼（默认随 config.depth.stereo_swap_eyes）")
    p.add_argument("--clahe-clip", type=float, default=None,
                   help="CLAHE 强度，默认取 config.depth.stereo_clahe_clip_limit")
    return p.parse_args()


def _compute(frame, scale):
    """与实车相同的匹配与换算，返回 left, right, disparity, depth。"""
    left, right = split_eyes(frame, _CFG.stereo_swap_eyes)
    disparity = np.nan_to_num(aligned_disparity(frame, _CFG), nan=0.0)
    depth = np.zeros_like(disparity)
    valid = disparity > 0.0
    depth[valid] = np.minimum(
        scale * MATCH_W / _CFG.stereo_width / disparity[valid], 65535.0)
    return left, right, disparity, depth


def _colorize_depth(depth, min_mm, max_mm):
    """深度图伪彩色：红=近，蓝=远，白=无读数。"""
    if depth is None or depth.size == 0:
        return None
    clipped = np.clip(depth, min_mm, max_mm)
    norm = ((clipped - min_mm) / max(1.0, (max_mm - min_mm)) * 255.0).astype(np.uint8)
    norm = np.where(depth > 0.0, norm, 255)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    colored = np.where(depth[..., None] > 0.0, colored, 255)
    return colored.astype(np.uint8)


def _colorize_disparity(disp, max_disp):
    if disp is None or disp.size == 0:
        return None
    norm = np.clip(disp / max(1.0, max_disp) * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    colored[disp <= 0] = 0
    return colored


def _print_stats(disp, depth, scale):
    if disp is None:
        print("  ⚠️  视差图为 None —— SGBM 或灰度化失败")
        return
    total = disp.size
    nz = int(np.count_nonzero(disp > 0.0))
    ratio = nz / max(1, total)
    print("  有效像素比  : %.1f%% (%d / %d)" % (ratio * 100.0, nz, total))
    if nz == 0:
        print("  ⚠️  整幅视差图没有任何有效匹配 —— 这就是'读不出'的直接原因")
        return
    valid_disp = disp[disp > 0.0]
    print("  视差分布    : 中位数 %.1f, P10 %.1f, P90 %.1f (px)"
          % (float(np.median(valid_disp)),
             float(np.percentile(valid_disp, 10)),
             float(np.percentile(valid_disp, 90))))
    print("  视差近端上界: %.1f px（SGBM 搜索范围上限）"
          % max_disparity(_CFG))

    if depth is not None:
        valid_depth = depth[depth > 0.0]
        if valid_depth.size:
            print("  深度分布    : 中位数 %.0f, P10 %.0f, P90 %.0f (mm)"
                  % (float(np.median(valid_depth)),
                     float(np.percentile(valid_depth, 10)),
                     float(np.percentile(valid_depth, 90))))

    print("  配置 scale  : %.1f mm*px" % scale)


def _print_obstacle_reading(depth):
    """用运行时的 measure_obstacle_mm 逻辑读一次，确认整条链路通。"""
    if depth is None:
        print("  障碍测量    : None（没有深度图）")
        return
    h, w = depth.shape
    cy = int(np.clip(_cfg("obstacle_scan_y_ratio", 0.70), 0.0, 1.0) * (h - 1))
    band_half = max(1, int(round(h * float(_cfg("obstacle_scan_band_height_ratio", 0.15)))))
    y0 = max(0, cy - band_half)
    y1 = min(h, cy + band_half + 1)
    hw = int(np.clip(_cfg("obstacle_scan_width_ratio", 0.50), 0.0, 1.0) * w / 2.0)
    x0 = max(0, w // 2 - hw)
    x1 = min(w, w // 2 + hw)
    band = depth[y0:y1, x0:x1]
    vmin = float(_cfg("min_depth_mm", 150.0))
    vmax = float(_cfg("max_depth_mm", 5000.0))
    valid = band[(band >= vmin) & (band <= vmax)]
    min_px = int(_cfg("obstacle_min_valid_pixels", 100))
    pct = float(_cfg("obstacle_percentile", 10.0))
    if valid.size < min_px:
        print("  障碍测量    : None（带内有效像素 %d < %d）" % (valid.size, min_px))
        return
    near = float(np.percentile(valid, max(1.0, min(99.0, pct))))
    print("  障碍测量    : %.0f mm（%d 个有效像素，取第 %.0f 百分位）"
          % (near, valid.size, pct))


def main():
    args = parse_args()

    _CFG.stereo_swap_eyes = args.swap_eyes
    if args.clahe_clip is not None:
        _CFG.stereo_clahe_clip_limit = args.clahe_clip

    scale = float(_cfg("stereo_scale_mm_px", 0.0))
    if scale <= 0.0:
        focal = float(_cfg("stereo_focal_px", 0.0))
        baseline = float(_cfg("stereo_baseline_mm", 0.0))
        if focal > 0.0 and baseline > 0.0:
            scale = focal * baseline
    print("=" * 64)
    print("双目相机诊断")
    print("  scale          : %.1f mm*px（0 表示未标定）" % scale)
    print("  numDisparities : %d，blockSize %d，uniqueness %d"
          % (int(_cfg("stereo_num_disparities", 128)),
             int(_cfg("stereo_block_size", 5)),
             int(_cfg("stereo_uniqueness_ratio", 8))))
    print("  disp12MaxDiff  : %d，preFilterCap %d，SGBM mode %s"
          % (int(_cfg("stereo_disp12_max_diff", 2)),
             int(_cfg("stereo_pre_filter_cap", 31)),
             _cfg("stereo_sgbm_mode", "3way")))
    print("  CLAHE clip     : %.1f（0 = 关闭）" % _CFG.stereo_clahe_clip_limit)
    print("  swap_eyes      : %s（命令行 --swap-eyes 覆盖配置）"
          % args.swap_eyes)
    print("=" * 64)

    if scale <= 0.0:
        print("⚠️  scale 为 0，深度会算不出来。先跑 test_stereo_calib.py。")
        print("   （诊断图仍会生成，但 depth.png 和障碍测量会是无效的）")

    # 找节点
    devices = sorted(__import__("glob").glob("/dev/video*")) if not args.device else [args.device]
    chosen = None
    for dev in devices:
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            chosen = dev
            break
    if chosen is None:
        print("没有找到能出帧的 USB 视频节点。先确认：")
        print("  v4l2-ctl --list-devices")
        print("  ls -l /dev/video*")
        sys.exit(2)
    print("使用节点：%s" % chosen)

    cap = cv2.VideoCapture(chosen, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("打不开 %s" % chosen)
        sys.exit(2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    raw_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    fourcc = "".join(chr((raw_fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip()
    print("协商：%dx%d @ %.1ffps, fourcc '%s'（请求 %dx%d）"
          % (actual_w, actual_h, actual_fps, fourcc or "(未报告)",
             args.width, args.height))

    # 丢弃前几帧，等自动曝光稳定
    for _ in range(10):
        cap.read()
        time.sleep(0.05)

    # 采样若干帧，保存有效像素最多的那一帧
    best = None
    best_ratio = -1.0
    try:
        for _ in range(max(1, args.samples)):
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            result = _compute(frame, scale)
            ratio = float(np.count_nonzero(result[2] > 0.0)) / float(result[2].size)
            if ratio > best_ratio:
                best = result
                best_ratio = ratio
            time.sleep(0.05)
    finally:
        cap.release()

    if best is None:
        print("没有任何一帧能出片，检查一下相机和线缆。")
        sys.exit(2)

    left, right, disparity, depth = best

    print()
    print("统计：")
    _print_stats(disparity, depth, scale)
    if depth is not None:
        _print_obstacle_reading(depth)

    if args.distance is not None and disparity is not None:
        nz = disparity[disparity > 0.0]
        if nz.size:
            med = float(np.median(nz))
            expected = (scale * MATCH_W / _CFG.stereo_width
                        / max(1.0, float(args.distance)))
            print()
            print("对于已知距离 %d mm：" % int(args.distance))
            if scale > 0:
                print("  预期视差    : %.1f px（scale / distance）" % expected)
            print("  实测中位视差: %.1f px" % med)
            if scale > 0 and abs(expected) > 0.1:
                err = (med - expected) / expected * 100.0
                print("  偏差        : %+.1f%%" % err)
                if abs(err) > 15.0:
                    print("  ⚠️  偏差过大。可尝试：")
                    print("     - test_stereo_calib.py 重新测量 scale")
                    print("     - 如果目标距离 <0.3m 或 >3m，SGBM 精度都会下降")
                    print("     - 检查目标是否与镜头正对，是否平整")

    # 保存诊断图
    out_dir = args.out_dir
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as e:
        print("无法创建 %s: %s" % (out_dir, e))
        sys.exit(2)

    cv2.imwrite(os.path.join(out_dir, "left.png"), left)
    cv2.imwrite(os.path.join(out_dir, "right.png"), right)

    if disparity is not None:
        max_disp = max_disparity(_CFG)
        colored_disp = _colorize_disparity(disparity, max_disp)
        if colored_disp is not None:
            cv2.imwrite(os.path.join(out_dir, "disparity.png"), colored_disp)

    if depth is not None:
        vmin = float(_cfg("min_depth_mm", 150.0))
        vmax = float(_cfg("max_depth_mm", 5000.0))
        colored_depth = _colorize_depth(depth, vmin, vmax)
        if colored_depth is not None:
            cv2.imwrite(os.path.join(out_dir, "depth.png"), colored_depth)

    # overlay：左右图并排 + 5 条水平参考线，用于检查极线对齐
    try:
        hh = min(left.shape[0], right.shape[0])
        overlay = np.hstack([left[:hh], right[:hh]])
        oh, ow = overlay.shape[:2]
        for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
            y = int(oh * frac)
            cv2.line(overlay, (0, y), (ow, y), (0, 0, 255), 1)
        cv2.imwrite(os.path.join(out_dir, "overlay.png"), overlay)
    except Exception as e:
        print("生成 overlay 失败：%s" % e)

    print()
    print("诊断图已保存到：%s/" % os.path.abspath(out_dir))
    print("  left.png      左眼原图")
    print("  right.png     右眼原图")
    print("  disparity.png 视差图（黑 = 匹配失败，亮 = 视差大即近）")
    print("  depth.png     深度图（红近蓝远，白 = 无读数）")
    print("  overlay.png   左右并排 + 水平参考线（检查极线对齐）")
    print()
    print("判读建议：")
    print("  - disparity.png 一片黑 → 匹配失败。先试 --swap-eyes；无效则检查光照/纹理。")
    print("  - overlay.png 中左右眼有固定的上下错位是正常的，由")
    print("    stereo_vertical_offset_ratio 校正；错位变了就需要重新测这个值。")
    print("  - disparity.png 有内容但 depth.png 颜色明显不对 → scale 不准，重跑")
    print("    test_stereo_calib.py。")


if __name__ == "__main__":
    main()
