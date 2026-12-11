#!/usr/bin/env python3
"""Extract synchronized stereo RGB pairs from a ROS1 bag and apply stereo rectification.

Runs with system Python 3.8 (ROS Noetic `rosbag` + OpenCV).
Saves rectified left/right PNGs, exact timestamps, rectified intrinsics, baseline,
and rectified camera-to-LiDAR / camera-to-IMU extrinsics for downstream FoundationStereo
and FAST-LIO2 2D->3D alignment.
"""

import argparse
import json
import os
import cv2
import numpy as np
import rosbag
import yaml


def load_calib(calib_path):
    with open(calib_path, "r") as f:
        cfg = yaml.safe_load(f)

    W = int(cfg["image_width"])
    H = int(cfg["image_height"])

    def make_K(c):
        return np.array(
            [[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    K0 = make_K(cfg["cam0"])
    D0 = np.array(cfg["cam0"]["dist_coeffs"], dtype=np.float64)
    K1 = make_K(cfg["cam1"])
    D1 = np.array(cfg["cam1"]["dist_coeffs"], dtype=np.float64)

    T_rgb0_rgb1 = np.array(cfg["T_rgb0_rgb1"], dtype=np.float64)
    T_rgb0_livox = np.array(cfg["T_rgb0_livox"], dtype=np.float64)
    T_imu_livox = np.array(cfg["T_imu_livox"], dtype=np.float64)

    # OpenCV stereoRectify expects R, T transforming from cam0 (left) to cam1 (right):
    # p_rgb1 = R * p_rgb0 + T  =>  T_rgb1_rgb0 = inv(T_rgb0_rgb1)
    T_rgb1_rgb0 = np.linalg.inv(T_rgb0_rgb1)
    R = T_rgb1_rgb0[:3, :3]
    T = T_rgb1_rgb0[:3, 3]

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K0, D0, K1, D1, (W, H), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )

    # Rectified left camera intrinsic K_rect and baseline B (meters)
    K_rect = P1[:3, :3]
    baseline = float(-P2[0, 3] / P2[0, 0])

    # Extrinsic chain:
    # p_crect = R1 * p_rgb0  =>  p_rgb0 = R1^T * p_crect
    T_rgb0_crect = np.eye(4, dtype=np.float64)
    T_rgb0_crect[:3, :3] = R1.T

    T_livox_rgb0 = np.linalg.inv(T_rgb0_livox)
    T_livox_crect = T_livox_rgb0 @ T_rgb0_crect
    T_crect_livox = np.linalg.inv(T_livox_crect)
    T_imu_crect = T_imu_livox @ T_livox_crect

    return {
        "W": W,
        "H": H,
        "K0": K0,
        "D0": D0,
        "K1": K1,
        "D1": D1,
        "R1": R1,
        "R2": R2,
        "P1": P1,
        "P2": P2,
        "Q": Q,
        "K_rect": K_rect,
        "baseline": baseline,
        "T_rgb0_livox": T_rgb0_livox,
        "T_livox_crect": T_livox_crect,
        "T_crect_livox": T_crect_livox,
        "T_imu_crect": T_imu_crect,
    }


def img_msg_to_bgr(msg):
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    if msg.encoding == "bgr8":
        return arr
    elif msg.encoding == "rgb8":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError(f"Unsupported image encoding: {msg.encoding}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True, help="Input ROS1 bag path")
    parser.add_argument("--calib", required=True, help="botanic_calib.yaml path")
    parser.add_argument("--out_dir", required=True, help="Output directory for rectified frames")
    parser.add_argument("--left_topic", default="/dalsa_color/left/image_raw")
    parser.add_argument("--right_topic", default="/dalsa_color/right/image_raw")
    parser.add_argument("--max_dt", type=float, default=0.005, help="Max left/right sync diff (s)")
    parser.add_argument("--max_frames", type=int, default=0, help="0 = extract all frames")
    args = parser.parse_args()

    calib = load_calib(args.calib)
    W, H = calib["W"], calib["H"]
    print(f"Rectified K_rect:\n{calib['K_rect']}")
    print(f"Baseline: {calib['baseline']:.6f} m")
    print(f"T_livox_crect:\n{calib['T_livox_crect']}")

    map1_l, map2_l = cv2.initUndistortRectifyMap(
        calib["K0"], calib["D0"], calib["R1"], calib["P1"], (W, H), cv2.CV_32FC1
    )
    map1_r, map2_r = cv2.initUndistortRectifyMap(
        calib["K1"], calib["D1"], calib["R2"], calib["P2"], (W, H), cv2.CV_32FC1
    )

    left_dir = os.path.join(args.out_dir, "left_rect")
    right_dir = os.path.join(args.out_dir, "right_rect")
    os.makedirs(left_dir, exist_ok=True)
    os.makedirs(right_dir, exist_ok=True)

    # Save rectified calibration JSON and FoundationStereo K.txt
    meta = {
        "image_width": W,
        "image_height": H,
        "K_rect": calib["K_rect"].tolist(),
        "P1": calib["P1"].tolist(),
        "R1": calib["R1"].tolist(),
        "baseline": calib["baseline"],
        "T_livox_crect": calib["T_livox_crect"].tolist(),
        "T_crect_livox": calib["T_crect_livox"].tolist(),
        "T_imu_crect": calib["T_imu_crect"].tolist(),
        "frames": [],
    }

    with open(os.path.join(args.out_dir, "K_rect.txt"), "w") as f:
        flat_K = " ".join(f"{v:.8f}" for v in calib["K_rect"].reshape(-1))
        f.write(flat_K + "\n")
        f.write(f"{calib['baseline']:.8f}\n")

    left_buf = {}
    right_buf = {}
    idx = 0
    vis_saved = False

    with rosbag.Bag(args.bag, "r") as bag:
        for topic, msg, bag_t in bag.read_messages(topics=[args.left_topic, args.right_topic]):
            stamp_ns = msg.header.stamp.to_nsec()
            if topic == args.left_topic:
                left_buf[stamp_ns] = (msg, bag_t.to_nsec())
            else:
                right_buf[stamp_ns] = (msg, bag_t.to_nsec())

            # Match by exact or nearest timestamp within max_dt
            if left_buf and right_buf:
                l_keys = sorted(left_buf.keys())
                r_keys = sorted(right_buf.keys())
                li, ri = 0, 0
                while li < len(l_keys) and ri < len(r_keys):
                    dt = (l_keys[li] - r_keys[ri]) * 1e-9
                    if abs(dt) <= args.max_dt:
                        l_msg, l_bag_ns = left_buf.pop(l_keys[li])
                        r_msg, _ = right_buf.pop(r_keys[ri])

                        img_l = img_msg_to_bgr(l_msg)
                        img_r = img_msg_to_bgr(r_msg)
                        rect_l = cv2.remap(img_l, map1_l, map2_l, cv2.INTER_LINEAR)
                        rect_r = cv2.remap(img_r, map1_r, map2_r, cv2.INTER_LINEAR)

                        fname = f"{idx:06d}.png"
                        cv2.imwrite(os.path.join(left_dir, fname), rect_l)
                        cv2.imwrite(os.path.join(right_dir, fname), rect_r)

                        if not vis_saved and idx == 10:
                            vis = np.hstack([rect_l, rect_r])
                            for y in range(40, H, 40):
                                cv2.line(vis, (0, y), (2 * W - 1, y), (0, 255, 0), 1)
                            cv2.imwrite(os.path.join(args.out_dir, "rectify_check.png"), vis)
                            vis_saved = True

                        meta["frames"].append(
                            {
                                "idx": idx,
                                "file": fname,
                                "header_stamp_ns": l_keys[li],
                                "bag_time_ns": l_bag_ns,
                            }
                        )
                        idx += 1
                        if idx % 100 == 0:
                            print(f"Extracted {idx} stereo pairs...")
                        if args.max_frames > 0 and idx >= args.max_frames:
                            break
                        li += 1
                        ri += 1
                    elif dt < 0:
                        li += 1
                    else:
                        ri += 1
                if args.max_frames > 0 and idx >= args.max_frames:
                    break

    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Done! Extracted {idx} rectified stereo pairs to {args.out_dir}")


if __name__ == "__main__":
    main()
