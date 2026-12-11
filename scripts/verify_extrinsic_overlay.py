#!/usr/bin/env python3
"""Quickly verify BotanicGarden official extrinsic T_crect_livox by projecting
Livox LiDAR scans (nearest timestamp to a rectified left frame) onto left_rect image.
"""

import argparse
import json
import os
import cv2
import numpy as np
import rosbag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True)
    parser.add_argument("--work_dir", required=True)
    parser.add_argument("--frame_idx", type=int, default=10)
    parser.add_argument("--window_s", type=float, default=0.15, help="LiDAR accumulation window (s)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(os.path.join(args.work_dir, "meta.json"), "r") as f:
        meta = json.load(f)

    fr = meta["frames"][args.frame_idx]
    t_img = fr["header_stamp_ns"] * 1e-9
    K = np.array(meta["K_rect"], dtype=np.float64)
    T_crect_livox = np.array(meta["T_crect_livox"], dtype=np.float64)
    W, H = meta["image_width"], meta["image_height"]

    img = cv2.imread(os.path.join(args.work_dir, "left_rect", fr["file"]), cv2.IMREAD_COLOR)

    pts = []
    with rosbag.Bag(args.bag, "r") as bag:
        for _, msg, _ in bag.read_messages(topics=["/livox/lidar"]):
            t_l = msg.header.stamp.to_sec()
            if abs(t_l - t_img) <= args.window_s:
                for p in msg.points:
                    if p.x > 0.2:
                        pts.append([p.x, p.y, p.z])
            elif t_l > t_img + args.window_s:
                break

    pts = np.asarray(pts, dtype=np.float64)
    print(f"Collected {len(pts)} Livox points within +/-{args.window_s}s of frame {args.frame_idx}")

    # Transform Livox -> rectified left camera
    pts_c = (T_crect_livox[:3, :3] @ pts.T).T + T_crect_livox[:3, 3]
    in_front = pts_c[:, 2] > 0.3
    pts_c = pts_c[in_front]

    uv = (K @ pts_c.T).T
    u = (uv[:, 0] / uv[:, 2]).astype(np.int32)
    v = (uv[:, 1] / uv[:, 2]).astype(np.int32)
    z = pts_c[:, 2]

    mask = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[mask], v[mask], z[mask]
    print(f"Projected {len(u)} points onto image (depth range {z.min():.2f}m - {z.max():.2f}m)")

    vis = img.copy()
    z_norm = np.clip((z - 1.0) / 20.0, 0.0, 1.0)
    colors = cv2.applyColorMap((z_norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)

    # Draw farthest first so closer objects occlude background
    order = np.argsort(-z)
    for i in order:
        cv2.circle(vis, (int(u[i]), int(v[i])), 1, tuple(int(c) for c in colors[i]), -1)

    out_path = args.out or os.path.join(args.work_dir, f"lidar_overlay_{args.frame_idx:06d}.png")
    cv2.imwrite(out_path, vis)
    print(f"Saved overlay to {out_path}")


if __name__ == "__main__":
    main()
