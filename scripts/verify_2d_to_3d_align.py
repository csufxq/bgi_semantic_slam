#!/usr/bin/env python3
"""Quantitative + visual verification of FoundationStereo 2D->3D depth vs Livox LiDAR.

For selected frames in `work_dir`:
  1. Lifts FoundationStereo `depth_npy` pixels to 3D in C_rect -> transforms via T_livox_crect
     to Livox frame -> compares against nearest-timestamp Livox LiDAR scan:
       - Per-pixel depth error |z_fs - z_lidar| at projected LiDAR pixels (in 2-5m, 5-10m, 10-20m, 20-35m)
       - 3D nearest-neighbor distance from FoundationStereo 3D points to LiDAR points
  2. Saves a side-by-side diagnostic PNG (rectified RGB | FoundationStereo depth | error map)
     and a fused PLY point cloud (colored FoundationStereo cloud + red LiDAR scan) for inspection.
"""

import argparse
import json
import os
import cv2
import numpy as np
import rosbag
from scipy.spatial import cKDTree


def save_pcd(path, pts, colors_rgb):
    """Save XYZRGB point cloud in standard PCL binary .pcd (VERSION 0.7) for pcl_viewer."""
    n = len(pts)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z rgb\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    )
    r = colors_rgb[:, 0].astype(np.uint32)
    g = colors_rgb[:, 1].astype(np.uint32)
    b = colors_rgb[:, 2].astype(np.uint32)
    rgb_u32 = (r << 16) | (g << 8) | b
    rgb_f32 = rgb_u32.view(np.float32)

    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    data = np.empty(n, dtype=dtype)
    data["x"] = pts[:, 0].astype(np.float32)
    data["y"] = pts[:, 1].astype(np.float32)
    data["z"] = pts[:, 2].astype(np.float32)
    data["rgb"] = rgb_f32
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        data.tofile(f)


def save_ply(path, pts, colors_rgb):
    n = len(pts)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
    )
    data = np.empty(n, dtype=dtype)
    data["x"] = pts[:, 0].astype(np.float32)
    data["y"] = pts[:, 1].astype(np.float32)
    data["z"] = pts[:, 2].astype(np.float32)
    data["r"] = colors_rgb[:, 0].astype(np.uint8)
    data["g"] = colors_rgb[:, 1].astype(np.uint8)
    data["b"] = colors_rgb[:, 2].astype(np.uint8)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        data.tofile(f)


def evaluate_frame(bag_path, meta, work_dir, frame_idx, window_s=0.10, save_ply_flag=True):
    fr = meta["frames"][frame_idx]
    stem = os.path.splitext(fr["file"])[0]
    t_img = fr["header_stamp_ns"] * 1e-9
    W, H = meta["image_width"], meta["image_height"]
    K = np.array(meta["K_rect"], dtype=np.float64)
    T_livox_crect = np.array(meta["T_livox_crect"], dtype=np.float64)
    T_crect_livox = np.array(meta["T_crect_livox"], dtype=np.float64)

    img_bgr = cv2.imread(os.path.join(work_dir, "left_rect", fr["file"]), cv2.IMREAD_COLOR)
    depth_fs = np.load(os.path.join(work_dir, "depth_npy", f"{stem}.npy"))

    # Collect nearby Livox points
    pts_l = []
    with rosbag.Bag(bag_path, "r") as bag:
        for _, msg, _ in bag.read_messages(topics=["/livox/lidar"]):
            t_l = msg.header.stamp.to_sec()
            if abs(t_l - t_img) <= window_s:
                for p in msg.points:
                    if p.x > 0.3:
                        pts_l.append([p.x, p.y, p.z])
            elif t_l > t_img + window_s:
                break
    pts_l = np.asarray(pts_l, dtype=np.float64)

    # Project LiDAR points to C_rect for direct depth comparison
    pts_c_lidar = (T_crect_livox[:3, :3] @ pts_l.T).T + T_crect_livox[:3, 3]
    in_front = pts_c_lidar[:, 2] > 0.5
    pts_c_lidar = pts_c_lidar[in_front]
    pts_l_valid = pts_l[in_front]

    uv = (K @ pts_c_lidar.T).T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(np.int32)
    v = np.round(uv[:, 1] / uv[:, 2]).astype(np.int32)
    z_lidar = pts_c_lidar[:, 2]

    in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z_lidar = u[in_img], v[in_img], z_lidar[in_img]
    pts_l_in = pts_l_valid[in_img]

    z_fs_at_lidar = depth_fs[v, u]
    valid = z_fs_at_lidar > 0.3
    abs_err = np.abs(z_fs_at_lidar[valid] - z_lidar[valid])
    rel_err = abs_err / z_lidar[valid]
    z_l_v = z_lidar[valid]

    print(f"\n=== Frame {frame_idx} ({fr['file']}) | {valid.sum()} overlapping LiDAR pixels ===")
    for lo, hi in [(2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 35.0)]:
        m = (z_l_v >= lo) & (z_l_v < hi)
        if m.sum() > 0:
            print(
                f"  Range [{lo:4.1f}m, {hi:4.1f}m): n={m.sum():5d} | "
                f"median_abs={np.median(abs_err[m]):.3f}m | mean_abs={np.mean(abs_err[m]):.3f}m | "
                f"median_rel={100*np.median(rel_err[m]):.2f}%"
            )

    # Lift 2D FoundationStereo depth -> C_rect -> Livox frame (2D->3D)
    step = 2  # downsample 2x for fast 3D NN check
    vv, uu = np.meshgrid(np.arange(0, H, step), np.arange(0, W, step), indexing="ij")
    zz = depth_fs[vv, uu]
    good = (zz > 0.5) & (zz < 25.0)
    uu_g, vv_g, zz_g = uu[good], vv[good], zz[good]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xc = (uu_g - cx) * zz_g / fx
    yc = (vv_g - cy) * zz_g / fy
    pts_c_fs = np.stack([xc, yc, zz_g], axis=1)
    pts_l_fs = (T_livox_crect[:3, :3] @ pts_c_fs.T).T + T_livox_crect[:3, 3]
    rgb_fs = img_bgr[vv_g, uu_g][:, ::-1]  # BGR -> RGB

    # 3D nearest-neighbor distance from LiDAR points (within 20m) to FoundationStereo 3D cloud
    tree_fs = cKDTree(pts_l_fs)
    lidar_near = pts_l_in[z_lidar < 20.0]
    dists, _ = tree_fs.query(lidar_near, k=1)
    print(
        f"  3D NN dist (LiDAR<20m -> FS 3D cloud): "
        f"median={np.median(dists):.3f}m | p75={np.percentile(dists, 75):.3f}m | "
        f"<0.15m ratio={100*np.mean(dists < 0.15):.1f}% | <0.30m ratio={100*np.mean(dists < 0.30):.1f}%"
    )

    # Save visual diagnostic image
    out_dir = os.path.join(work_dir, "align_verify")
    os.makedirs(out_dir, exist_ok=True)
    depth_vis = np.clip((depth_fs - 1.0) / 25.0, 0.0, 1.0)
    depth_cm = cv2.applyColorMap((depth_vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    depth_cm[depth_fs <= 0] = 0

    err_overlay = img_bgr.copy()
    u_v, v_v = u[valid], v[valid]
    e_norm = np.clip(abs_err / 1.0, 0.0, 1.0)  # 0m=green/blue, >=1.0m=red
    e_colors = cv2.applyColorMap((e_norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)
    for idx_p in range(0, len(u_v), 2):
        cv2.circle(err_overlay, (int(u_v[idx_p]), int(v_v[idx_p])), 1, tuple(int(c) for c in e_colors[idx_p]), -1)

    panel = np.hstack([img_bgr, depth_cm, err_overlay])
    cv2.putText(panel, "Rectified RGB", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(panel, "FoundationStereo Depth (1-26m)", (W + 15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(panel, "|Z_FS - Z_LiDAR| (blue=0m, red>=1m)", (2 * W + 15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(out_dir, f"verify_{stem}.png"), panel)

    if save_ply_flag:
        lidar_rgb = np.tile(np.array([[255, 30, 30]], dtype=np.uint8), (len(lidar_near), 1))
        fused_pts = np.vstack([pts_l_fs, lidar_near])
        fused_rgb = np.vstack([rgb_fs, lidar_rgb])
        save_ply(os.path.join(out_dir, f"fused_{stem}.ply"), fused_pts, fused_rgb)
        save_pcd(os.path.join(out_dir, f"fused_{stem}.pcd"), fused_pts, fused_rgb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True)
    parser.add_argument("--work_dir", required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[10, 200, 500, 800])
    args = parser.parse_args()

    with open(os.path.join(args.work_dir, "meta.json"), "r") as f:
        meta = json.load(f)

    for fi in args.frames:
        if fi < len(meta["frames"]):
            evaluate_frame(args.bag, meta, args.work_dir, fi)


if __name__ == "__main__":
    main()
