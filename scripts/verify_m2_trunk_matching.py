#!/usr/bin/env python3
"""Offline end-to-end verification for M2 (Steps 1-3):
  1. Zero-shot Tree-Trunk 2D Instance Segmentation (YOLOE)
  2. 2D Mask erosion + depth filtering -> per-object camera-frame 3D point cloud
  3. Transform to Livox frame -> 3D-3D cross-modal matching & coloring with Livox LiDAR

Outputs per evaluated frame in `out_dir`:
  - m2_panel_XXXXXX.jpg    (2D segmented image | matched colored LiDAR points overlaid on RGB)
  - m2_matched_XXXXXX.ply  (gray background LiDAR + vividly colored matched tree-trunk LiDAR points)
"""

import argparse
import json
import os
import time

for _k in ("ALL_PROXY", "all_proxy"):
    if os.environ.get(_k, "").startswith("socks://"):
        os.environ.pop(_k, None)

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from ultralytics import YOLOE


PALETTE_RGB = np.array(
    [
        [255, 65, 54],
        [46, 204, 64],
        [0, 140, 255],
        [255, 220, 0],
        [240, 50, 230],
        [0, 230, 220],
        [255, 133, 27],
        [170, 255, 60],
        [177, 13, 201],
        [255, 105, 180],
        [60, 240, 160],
        [255, 195, 113],
    ],
    dtype=np.uint8,
)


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
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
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


def mask_to_camera_cloud(mask_bool, depth, K, erode_px=3, min_d=0.8, max_d=12.0, stride=2):
    if erode_px > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px))
        me = cv2.erode(mask_bool.astype(np.uint8), ker, iterations=1) > 0
        if me.sum() >= 30:
            mask_bool = me

    ys, xs = np.where(mask_bool)
    if len(xs) < 20:
        return np.empty((0, 3), dtype=np.float64)
    if stride > 1:
        keep = ((ys % stride) == 0) & ((xs % stride) == 0)
        ys, xs = ys[keep], xs[keep]

    zs = depth[ys, xs]
    valid = (zs >= min_d) & (zs <= max_d) & np.isfinite(zs)
    ys, xs, zs = ys[valid], xs[valid], zs[valid]
    if len(zs) < 15:
        return np.empty((0, 3), dtype=np.float64)

    q25, med, q75 = np.percentile(zs, [25, 50, 75])
    iqr = max(float(q75 - q25), 0.15)
    inlier = np.abs(zs - med) <= max(0.40, 1.5 * iqr)
    ys, xs, zs = ys[inlier], xs[inlier], zs[inlier]
    if len(zs) < 15:
        return np.empty((0, 3), dtype=np.float64)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xc = (xs.astype(np.float64) - cx) * zs / fx
    yc = (ys.astype(np.float64) - cy) * zs / fy
    return np.stack([xc, yc, zs.astype(np.float64)], axis=1)


def filter_duplicate_masks(masks_raw, boxes, confs, H, W, overlap_thresh=0.40, min_area=350):
    order = np.argsort(-confs)
    kept_masks, kept_boxes, kept_confs = [], [], []
    for idx in order:
        m = cv2.resize(masks_raw[idx], (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
        area = int(m.sum())
        if area < min_area:
            continue
        is_dup = False
        for km in kept_masks:
            inter = int(np.logical_and(m, km).sum())
            if inter / max(1, min(area, int(km.sum()))) > overlap_thresh:
                is_dup = True
                break
        if not is_dup:
            kept_masks.append(m)
            kept_boxes.append(boxes[idx])
            kept_confs.append(float(confs[idx]))
    return kept_masks, kept_boxes, kept_confs


def match_object_to_lidar_isotropic(pts_obj, pts_lidar, radius=0.22):
    """Baseline Plan A: single-stage fixed-radius isotropic spherical 3D KD-Tree match."""
    if len(pts_obj) == 0 or len(pts_lidar) == 0:
        return np.empty(0, dtype=np.int64), 0.0

    mn = pts_obj.min(axis=0) - radius
    mx = pts_obj.max(axis=0) + radius
    in_box = np.where(
        (pts_lidar[:, 0] >= mn[0]) & (pts_lidar[:, 0] <= mx[0])
        & (pts_lidar[:, 1] >= mn[1]) & (pts_lidar[:, 1] <= mx[1])
        & (pts_lidar[:, 2] >= mn[2]) & (pts_lidar[:, 2] <= mx[2])
    )[0]
    if len(in_box) == 0:
        return np.empty(0, dtype=np.int64), 0.0

    tree = cKDTree(pts_obj)
    dists, _ = tree.query(pts_lidar[in_box], k=1, distance_upper_bound=radius)
    return in_box[np.isfinite(dists)], 0.0


def match_object_to_lidar_radial(pts_obj, pts_lidar, cam_origin, lat_tol=0.14, tight_radius=0.16):
    """Two-stage ray-aware 3D-3D cross-modal matching:
    1. Anisotropic (tight lateral, depth-adaptive radial) search to estimate 1-DoF stereo depth bias dz.
    2. Shift camera object cloud along camera viewing ray by dz, then perform tight isotropic 3D KD-Tree match.
    """
    if len(pts_obj) == 0 or len(pts_lidar) == 0:
        return np.empty(0, dtype=np.int64), 0.0

    centroid = np.median(pts_obj, axis=0)
    ray = centroid - cam_origin
    dist_c = float(np.linalg.norm(ray))
    if dist_c < 0.3:
        return np.empty(0, dtype=np.int64), 0.0
    r_hat = ray / dist_c

    # Distance-adaptive radial tolerance (matches stereo delta_Z ~ Z^2)
    rad_tol = float(np.clip(0.09 * dist_c, 0.30, 1.40))

    # Coarse AABB crop padded by rad_tol
    mn = pts_obj.min(axis=0) - rad_tol
    mx = pts_obj.max(axis=0) + rad_tol
    in_box = np.where(
        (pts_lidar[:, 0] >= mn[0]) & (pts_lidar[:, 0] <= mx[0])
        & (pts_lidar[:, 1] >= mn[1]) & (pts_lidar[:, 1] <= mx[1])
        & (pts_lidar[:, 2] >= mn[2]) & (pts_lidar[:, 2] <= mx[2])
    )[0]
    if len(in_box) == 0:
        return np.empty(0, dtype=np.int64), 0.0

    cand = pts_lidar[in_box]

    # Compress radial axis by (lat_tol / rad_tol) so Euclidean ball of radius lat_tol
    # equals an ellipsoid with lateral radius=lat_tol and radial radius=rad_tol!
    scale_r = lat_tol / rad_tol
    def compress(P):
        d = P - cam_origin
        proj = (d @ r_hat)[:, None] * r_hat[None, :]
        perp = d - proj
        return perp + scale_r * proj

    tree_aniso = cKDTree(compress(pts_obj))
    dists_a, nn_idx = tree_aniso.query(compress(cand), k=1, distance_upper_bound=lat_tol)
    hit_a = np.isfinite(dists_a)
    if hit_a.sum() < 10:
        return np.empty(0, dtype=np.int64), 0.0

    # Estimate 1-DoF radial depth bias dz (LiDAR minus camera) and snap object cloud onto LiDAR surface
    diff_vecs = cand[hit_a] - pts_obj[nn_idx[hit_a]]
    dz = float(np.median(diff_vecs @ r_hat))
    dz = float(np.clip(dz, -rad_tol, rad_tol))
    pts_obj_aligned = pts_obj + dz * r_hat[None, :]

    # Stage 2: Tight isotropic 3D KD-Tree match on aligned cloud
    tree_tight = cKDTree(pts_obj_aligned)
    dists_t, _ = tree_tight.query(cand, k=1, distance_upper_bound=tight_radius)
    return in_box[np.isfinite(dists_t)], dz


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="datasets/1018_00_stereo_work")
    parser.add_argument("--lidar_cache_dir", required=True, help="Directory with pre-extracted lidar_XXXXXX.npy")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--pe_path", required=True)
    parser.add_argument("--out_dir", default="datasets/1018_00_stereo_work/m2_verify")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--mode", choices=["radial", "isotropic"], default="radial",
                        help="Matching mode: 'radial' (Plan B ray-aware) or 'isotropic' (Plan A fixed sphere)")
    parser.add_argument("--match_radius", type=float, default=0.16)
    parser.add_argument("--lat_tol", type=float, default=0.14)
    parser.add_argument("--max_depth", type=float, default=12.0)
    parser.add_argument("--frames", type=int, nargs="+", default=[10, 200, 500, 800])
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.work_dir, "meta.json"), "r") as f:
        meta = json.load(f)

    W, H = meta["image_width"], meta["image_height"]
    K = np.array(meta["K_rect"], dtype=np.float64)
    T_livox_crect = np.array(meta["T_livox_crect"], dtype=np.float64)
    T_crect_livox = np.array(meta["T_crect_livox"], dtype=np.float64)

    model = YOLOE(args.model_path)
    pe = torch.load(args.pe_path, map_location="cpu", weights_only=True)
    model.set_classes(["tree trunk"], pe)

    # Warmup
    dummy = np.zeros((H, W, 3), dtype=np.uint8)
    _ = model.predict(dummy, conf=args.conf, imgsz=args.imgsz, iou=0.45, verbose=False, device=0)
    torch.cuda.synchronize()

    for fi in args.frames:
        stem = f"{fi:06d}"
        img_bgr = cv2.imread(os.path.join(args.work_dir, "left_rect", f"{stem}.png"))
        depth = np.load(os.path.join(args.work_dir, "depth_npy", f"{stem}.npy"))
        pts_lidar = np.load(os.path.join(args.lidar_cache_dir, f"lidar_{stem}.npy"))

        t0 = time.perf_counter()
        res = model.predict(img_bgr, conf=args.conf, imgsz=args.imgsz, iou=0.45, verbose=False, device=0)[0]
        torch.cuda.synchronize()
        seg_ms = (time.perf_counter() - t0) * 1000.0

        vis_seg = img_bgr.copy()
        vis_match = (img_bgr.astype(np.float32) * 0.55).astype(np.uint8)  # darkened bg so colored LiDAR pops

        # Background LiDAR in neutral gray
        lidar_colors = np.full((len(pts_lidar), 3), 150, dtype=np.uint8)
        matched_summary = []

        t_m0 = time.perf_counter()
        if res.masks is not None and len(res.masks) > 0:
            masks, boxes, confs = filter_duplicate_masks(
                res.masks.data.cpu().numpy(),
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                H,
                W,
            )

            for i, m in enumerate(masks):
                rgb_col = PALETTE_RGB[i % len(PALETTE_RGB)]
                bgr_col = (int(rgb_col[2]), int(rgb_col[1]), int(rgb_col[0]))

                # Draw 2D seg mask
                vis_seg[m] = (0.45 * vis_seg[m] + 0.55 * np.array(bgr_col, dtype=np.float32)).astype(np.uint8)
                contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis_seg, contours, -1, bgr_col, 2)

                # Step 2: 2D mask + depth -> camera 3D cloud -> Livox frame
                pts_c = mask_to_camera_cloud(m, depth, K, max_d=args.max_depth)
                n_matched = 0
                med_z = 0.0
                if len(pts_c) >= 15:
                    med_z = float(np.median(pts_c[:, 2]))
                    pts_l_obj = (T_livox_crect[:3, :3] @ pts_c.T).T + T_livox_crect[:3, 3]

                    # Step 3: 3D-3D cross-modal matching with LiDAR
                    if args.mode == "isotropic":
                        hit_idx, dz = match_object_to_lidar_isotropic(
                            pts_l_obj, pts_lidar, radius=args.match_radius
                        )
                    else:
                        cam_origin_l = T_livox_crect[:3, 3]
                        hit_idx, dz = match_object_to_lidar_radial(
                            pts_l_obj, pts_lidar, cam_origin_l, lat_tol=args.lat_tol, tight_radius=args.match_radius
                        )
                    n_matched = len(hit_idx)
                    if n_matched > 0:
                        lidar_colors[hit_idx] = rgb_col
                        # Project matched colored LiDAR points onto right panel for crisp visual proof
                        pts_hit_c = (T_crect_livox[:3, :3] @ pts_lidar[hit_idx].T).T + T_crect_livox[:3, 3]
                        front = pts_hit_c[:, 2] > 0.3
                        pts_hit_c = pts_hit_c[front]
                        uv = (K @ pts_hit_c.T).T
                        uu = np.round(uv[:, 0] / uv[:, 2]).astype(np.int32)
                        vv = np.round(uv[:, 1] / uv[:, 2]).astype(np.int32)
                        ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                        for u0, v0 in zip(uu[ok], vv[ok]):
                            cv2.circle(vis_match, (int(u0), int(v0)), 2, bgr_col, -1)

                x1, y1, _, _ = [int(v) for v in boxes[i]]
                cv2.putText(
                    vis_seg,
                    f"T{i} {confs[i]:.2f} z={med_z:.1f}m ({n_matched}L)",
                    (x1, max(18, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    bgr_col,
                    2,
                )
                matched_summary.append((i, float(confs[i]), round(med_z, 2), len(pts_c), n_matched))

        match_ms = (time.perf_counter() - t_m0) * 1000.0
        print(
            f"[Frame {fi:4d}] seg={seg_ms:.1f}ms | match={match_ms:.1f}ms | "
            f"trunks={len(matched_summary)} | details(id,conf,z,n_cam,n_lidar)={matched_summary}"
        )

        # Save side-by-side diagnostic image
        mode_tag = (
            f"Plan A Isotropic r={args.match_radius:.2f}m"
            if args.mode == "isotropic"
            else f"Plan B Ray-Aware r={args.match_radius:.2f}m"
        )
        cv2.putText(vis_seg, f"Frame {fi} | 2D Tree-Trunk Seg ({seg_ms:.1f}ms)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(vis_match, f"{mode_tag} ({match_ms:.1f}ms)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        panel = np.hstack([vis_seg, vis_match])
        cv2.imwrite(os.path.join(args.out_dir, f"m2_panel_{stem}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Save colored 3D PLY + PCD (keep points within 25m for clean inspection)
        near = np.linalg.norm(pts_lidar, axis=1) < 25.0
        save_ply(os.path.join(args.out_dir, f"m2_matched_{stem}.ply"), pts_lidar[near], lidar_colors[near])
        save_pcd(os.path.join(args.out_dir, f"m2_matched_{stem}.pcd"), pts_lidar[near], lidar_colors[near])


if __name__ == "__main__":
    main()
