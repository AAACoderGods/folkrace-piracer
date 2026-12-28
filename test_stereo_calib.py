#!/usr/bin/env python3
"""
DECXIN 双目深度相机标定工具（SGBM，与实车使用同一份匹配代码）。

    depth_mm = scale / (disparity - disparity_at_infinity)

scale 和 offset 必须一起标定，至少需要 3 个不同的已知距离：

1. 实时观察读数：      python3 test_stereo_calib.py
2. 单一距离核对误差：  python3 test_stereo_calib.py --distance 1000
3. 用照片拟合标定值：  python3 test_stereo_calib.py --calibration-csv calibration.csv
   CSV 两列 frame,distance_mm，格式见仓库里的 calibration.csv。
"""

import argparse
import csv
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

# ==================== 1. 尝试读取生产环境配置 ====================
try:
    from config import DepthCameraConfig
    _CFG = DepthCameraConfig()
    print("成功加载 config.py 生产配置。")
except Exception:
    print("⚠️ 未找到 config.py 或加载失败，将使用默认参数运行。")
    _CFG = None


from stereo_match import MATCH_W, aligned_disparity

if _CFG is None:
    sys.exit("需要 config.py 才能标定")
DEFAULT_SWAP_EYES = _CFG.stereo_swap_eyes


# ==================== 2. 工具函数与核心算法 ====================
def parse_args():
    p = argparse.ArgumentParser(description="双目相机测距核对与标定")
    p.add_argument("--distance", type=float, default=None,
                   help="目标到相机的实际距离，单位毫米（如 1000）。核对该距离的测距误差；不给则实时观察。")
    p.add_argument("--device", type=str, default="",
                   help="V4L2 节点，默认自动寻找。")
    p.add_argument("--width", type=int, default=1280, help="总帧宽（双眼），默认 1280")
    p.add_argument("--height", type=int, default=480, help="帧高（单眼高），默认 480")
    p.add_argument("--samples", type=int, default=30, help="采样帧数，默认 30")
    p.add_argument("--swap-eyes", action="store_true", default=DEFAULT_SWAP_EYES,
                   help=f"翻转左右眼（默认随 config: {DEFAULT_SWAP_EYES}）")
    p.add_argument("--calibration-csv", default=None,
                   help="用多距离照片拟合标定值，列为 frame,distance_mm；frame 可相对 CSV")
    return p.parse_args()


def candidate_devices(preferred):
    if preferred:
        return [preferred]
    import glob
    import platform
    if platform.system() == "Linux":
        return sorted(glob.glob("/dev/video*"))
    return [0, 1, 2]


def test_device(device, width, height):
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        return False
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok, frame = cap.read()
    cap.release()
    return ok and frame is not None


def pick_device(preferred, width, height):
    for device in candidate_devices(preferred):
        if test_device(device, width, height):
            return device
    return None


def center_disparity(frame):
    """中心区域相对无穷远的视差 (中位数, 标准差)，匹配太少时返回 None。"""
    disparity = aligned_disparity(frame, _CFG)
    h, w = disparity.shape
    patch = disparity[h // 3:2 * h // 3, w // 3:2 * w // 3]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size < patch.size * 0.2:
        return None
    low, high = np.percentile(valid, [10, 90])
    stable = valid[(valid >= low) & (valid <= high)]
    return float(np.median(stable)), float(np.std(stable))


def to_mm(disparity):
    return _CFG.stereo_scale_mm_px * MATCH_W / _CFG.stereo_width / disparity


def fit_calibration(samples):
    """Fit disparity = scale / distance + offset."""
    distances = np.asarray([sample[0] for sample in samples], dtype=np.float64)
    disparities = np.asarray([sample[1] for sample in samples], dtype=np.float64)
    if len(np.unique(distances)) < 3:
        raise ValueError("至少需要 3 个不同的已知距离，建议覆盖实际使用范围")
    if (not np.all(np.isfinite(distances)) or np.any(distances <= 0.0)
            or not np.all(np.isfinite(disparities))):
        raise ValueError("距离必须为正数，视差必须为有限值")

    design = np.column_stack((1.0 / distances, np.ones_like(distances)))
    scale, offset = np.linalg.lstsq(design, disparities, rcond=None)[0]
    if scale <= 0.0:
        raise ValueError("拟合得到的视差尺度非正，请检查左右眼顺序和样本")
    predicted = design @ np.array([scale, offset])
    residual = disparities - predicted
    total = float(np.sum((disparities - np.mean(disparities)) ** 2))
    r_squared = 1.0 - float(np.sum(residual ** 2)) / total if total > 0.0 else 0.0
    return float(scale), float(offset), r_squared


def fit_from_csv(csv_path):
    at_infinity = _CFG.stereo_infinity_disparity_ratio * MATCH_W
    base = os.path.dirname(os.path.abspath(csv_path))
    samples = []
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            path = os.path.join(base, row["frame"].strip())
            distance = float(row["distance_mm"])
            frame = cv2.imread(path)
            result = None if frame is None else center_disparity(frame)
            if result is None:
                print(f"跳过 {row['frame']}：读不出图或匹配太少")
                continue
            # 还原成未减 offset 的视差，这样拟合结果与当前配置无关。
            samples.append((distance, result[0] + at_infinity))
            print(f"{row['frame']}: 实测 {distance:.0f} mm，当前标定读数 {to_mm(result[0]):.0f} mm")
    scale, offset, r_squared = fit_calibration(samples)
    print(f"\n拟合 R^2={r_squared:.4f}，写入 config.py 的 DepthCameraConfig：")
    print(f"  stereo_scale_mm_px = {scale * _CFG.stereo_width / MATCH_W:.2f}")
    print(f"  stereo_infinity_disparity_ratio = {offset / MATCH_W:.5f}")
    print("拟合后各样本的读数：")
    for distance, measured in samples:
        print(f"  实测 {distance:.0f} mm -> {scale / (measured - offset):.0f} mm")


# ==================== 3. 主逻辑控制 ====================
def main():
    args = parse_args()
    _CFG.stereo_swap_eyes = args.swap_eyes
    if args.calibration_csv:
        try:
            fit_from_csv(args.calibration_csv)
        except (OSError, KeyError, ValueError) as exc:
            sys.exit(f"标定失败：{exc}")
        return

    device = pick_device(args.device, args.width, args.height)
    if device is None:
        print("❌ 未找到可正常输出的双目视频节点。请检查连线。")
        sys.exit(2)
        
    print(f"打开视频节点: {device}")
    cap = cv2.VideoCapture(device)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("-" * 50)
    print(f"scale={_CFG.stereo_scale_mm_px}, 无穷远视差比例={_CFG.stereo_infinity_disparity_ratio}")
    print("-" * 50)

    try:
        # 1. 自动采样标定模式
        if args.distance is not None:
            target_dist = args.distance
            print(f"🎯 进入【距离核对模式】: 目标距离设为 {target_dist} mm")
            print(f"正在采集 {args.samples} 帧有效数据，请保持目标静止...")
            
            valid_disparities = []
            consecutive_failures = 0
            
            while len(valid_disparities) < args.samples:
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                    
                res = center_disparity(frame)
                if res is not None:
                    median_disp, std_disp = res
                    if std_disp < 1.5:
                        valid_disparities.append(median_disp)
                        print(f"  [采样进度 {len(valid_disparities):2d}/{args.samples}] 视差: {median_disp:6.2f} px | Std: {std_disp:4.2f}")
                        consecutive_failures = 0
                    else:
                        print(f"  ⚠️ 视差离散度过高 (Std: {std_disp:4.2f})，抛弃此帧。请平正对齐目标！")
                else:
                    consecutive_failures += 1
                    if consecutive_failures > 50:
                        print("\n❌ 错误: 持续无法找到有效视差匹配。请检查目标纹理与左右眼设置。")
                        sys.exit(3)
                time.sleep(0.03)

            final_disp = float(np.median(valid_disparities))
            measured = to_mm(final_disp)
            print("=" * 60)
            print("采集完成")
            print(f"▶ 采样平均视差: {final_disp:.3f} px")
            print(f"▶ 读数 {measured:.0f} mm，实际 {target_dist:.0f} mm，"
                  f"误差 {(measured / target_dist - 1) * 100:+.1f}%")
            print("单一距离不能标定；误差大时请拍 3 个以上距离，用 --calibration-csv 拟合。")
            print("=" * 60)

        # 2. 纯命令行实时观察模式
        else:
            print("👀 进入【命令行实时观察模式】（按 Ctrl+C 退出）\n")
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                res = center_disparity(frame)
                if res is not None:
                    median_disp, std_disp = res
                    # ASCII 可视化视差条（最大长度 40 字符）
                    bar_len = int(min(median_disp, 200) / 5)
                    bar_str = "█" * bar_len
                    
                    # 稳定性指示灯：Std < 1.5 显示 OK，否则显示 ⚠️
                    status = "🟢 OK" if std_disp < 1.5 else "🔴 波动"

                    # 行内实时刷新
                    sys.stdout.write(
                        f"\r[实时] {to_mm(median_disp):5.0f} mm | {median_disp:6.2f} px | Std: {std_disp:4.2f} | 状态: {status} | [{bar_str:<40s}]"
                    )
                    sys.stdout.flush()
                else:
                    sys.stdout.write("\r[实时视差] 正在寻找有效视差匹配...                                 ")
                    sys.stdout.flush()

                time.sleep(0.03)

    except KeyboardInterrupt:
        print("\n\n用户手动退出程序。")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
