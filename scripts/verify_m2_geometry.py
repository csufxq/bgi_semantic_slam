#!/usr/bin/env python3
"""Offline M2-Part2 verification & cross-modal diameter/PCA/DBH benchmark on 4 frames.

Evaluates on Frame 10, 200, 500, 800:
  1. Option A: 2D skeleton pruning & fork removal -> fork-cleaned main-trunk mask
  2. Ray-aware 1-DoF radial alignment + tight 3D LiDAR matching
  3. 3D Semantic Geometry Attributes:
       - 3D PCA principal direction `v` (Z-up), inclination, linearity
       - Diameter comparison: Vision normal-ray (`D_vis_mm`) vs LiDAR multi-slice circle fit
         (`D_lidar_mm`) vs raw LiDAR chord (`D_chord_mm`)
       - Fixed breast-height DBH 3D spatial anchor `p0` at `z_gnd + 1.3 m`
  4. Detailed per-stage latency breakdown (ms) to verify real-time budget.

Outputs:
  - Formatted comparison table (stdout + CSV in `out_dir/m2_geom_table.csv`)
  - Per-frame visualization PNGs (`out_dir/geom_panel_XXXXXX.jpg`) showing:
      Left:  2D main-trunk mask + pruned skeleton + junction points + normal diameter rays
      Right: Matched LiDAR trunk points + projected 3D fitted cylinder & PCA axis + DBH point
"""

import argparse
import csv
import json
import os
import sys
import time

for _k in ("ALL_PROXY", "all_proxy"):
    if os.environ.get(_k, "").startswith("socks://"):
        os.environ.pop(_k, None)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "FAST_LIO", "scripts")))

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from ultralytics import YOLOE

from trunk_geometry import (
    TrunkGeomConfig,
    estimate_trunk_3d_geometry,
    extract_main_trunk_skeleton_and_vis_diam,
)


PALETTE_RGB = np.array(
    [
        [255, 65, 54],
        [46, 204, 64],
        [0, 140, 255],
        [255, 220, 0],
        [240, 50, 230],
        [0, 230, 220],
    ],
    dtype=np.uint8,
)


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
    return np.stack([(xs - cx) * zs / fx, (ys - cy) * zs / fy, zs], axis=1).astype(np.float64)


def match_radial(pts_obj, pts_lidar, cam_origin, lat_tol=0.14, tight_radius=0.16):
    if len(pts_obj) == 0 or len(pts_lidar) == 0:
        return np.empty((0, 3), dtype=np.float64)
    centroid = np.median(pts_obj, axis=0)
    ray = centroid - cam_origin
    dist_c = float(np.linalg.norm(ray))
    if dist_c < 0.3:
        return np.empty((0, 3), dtype=np.float64)
    r_hat = ray / dist_c
    rad_tol = float(np.clip(0.09 * dist_c, 0.30, 1.40))
    mn = pts_obj.min(axis=0) - rad_tol
    mx = pts_obj.max(axis=0) + rad_tol
    in_box = (
        (pts_lidar[:, 0] >= mn[0]) & (pts_lidar[:, 0] <= mx[0])
        & (pts_lidar[:, 1] >= mn[1]) & (pts_lidar[:, 1] <= mx[1])
        & (pts_lidar[:, 2] >= mn[2]) & (pts_lidar[:, 2] <= mx[2])
    )
    cand = pts_lidar[in_box]
    if len(cand) == 0:
        return np.empty((0, 3), dtype=np.float64)

    scale_r = lat_tol / rad_tol

    def compress(P):
        d = P - cam_origin
        proj = (d @ r_hat)[:, None] * r_hat[None, :]
        return (d - proj) + scale_r * proj

    tree_a = cKDTree(compress(pts_obj))
    da, nn = tree_a.query(compress(cand), k=1, distance_upper_bound=lat_tol)
    hit = np.isfinite(da)
    if hit.sum() < 10:
        return np.empty((0, 3), dtype=np.float64)

    dz = float(np.clip(np.median((cand[hit] - pts_obj[nn[hit]]) @ r_hat), -rad_tol, rad_tol))
    tree_t = cKDTree(pts_obj + dz * r_hat[None, :])
    dt, _ = tree_t.query(cand, k=1, distance_upper_bound=tight_radius)
    return cand[np.isfinite(dt)].astype(np.float64)


def project_3d_to_2d(pts_l, T_crect_livox, K):
    pts_c = (T_crect_livox[:3, :3] @ pts_l.T).T + T_crect_livox[:3, 3]
    valid = pts_c[:, 2] > 0.3
    uv = np.zeros((len(pts_l), 2), dtype=np.float64)
    if np.any(valid):
        p = (K @ pts_c[valid].T).T
        uv[valid, 0] = p[:, 0] / p[:, 2]
        uv[valid, 1] = p[:, 1] / p[:, 2]
    return uv, valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="datasets/1018_00_stereo_work")
    parser.add_argument("--lidar_cache_dir", default="datasets/1018_00_stereo_work/lidar_cache")
    parser.add_argument("--model_path", default="third_party/weights/yoloe-11s-seg.pt")
    parser.add_argument("--pe_path", default="config/tree_trunk_pe.pt")
    parser.add_argument("--out_dir", default="datasets/1018_00_stereo_work/m2_geom_verify")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--frames", type=int, nargs="+", default=[10, 200, 500, 800])
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.work_dir, "meta.json"), "r") as f:
        meta = json.load(f)

    W, H = meta["image_width"], meta["image_height"]
    K = np.array(meta["K_rect"], dtype=np.float64)
    T_livox_crect = np.array(meta["T_livox_crect"], dtype=np.float64)
    T_crect_livox = np.array(meta["T_crect_livox"], dtype=np.float64)
    cam_origin_l = T_livox_crect[:3, 3]

    cfg = TrunkGeomConfig()

    model = YOLOE(args.model_path)
    pe = torch.load(args.pe_path, map_location="cpu", weights_only=True)
    model.set_classes(["tree trunk"], pe)

    # Warmup GPU
    _ = model.predict(np.zeros((H, W, 3), dtype=np.uint8), conf=args.conf, imgsz=args.imgsz, iou=0.45, verbose=False, device=0)
    torch.cuda.synchronize()

    rows = []
    print(
        f"\n{'Frame':>5} {'ID':>3} {'Conf':>5} {'Dist':>6} {'nL':>5} | "
        f"{'D_vis(mm)':>9} {'D_lid(mm)':>9} {'D_chd(mm)':>9} {'Src':>13} {'RMSE':>5} {'Slc':>5} | "
        f"{'Inc°':>5} {'Lin':>5} {'p0_DBH (x,y,z)':>24} | "
        f"{'Skel':>5} {'Vdia':>5} {'PCA':>5} {'Circ':>5} {'DBH':>5} {'Tot3D':>6}"
    )
    print("-" * 155)

    for fi in args.frames:
        stem = f"{fi:06d}"
        img_bgr = cv2.imread(os.path.join(args.work_dir, "left_rect", f"{stem}.png"))
        depth = np.load(os.path.join(args.work_dir, "depth_npy", f"{stem}.npy"))
        pts_lidar = np.load(os.path.join(args.lidar_cache_dir, f"lidar_{stem}.npy")).astype(np.float64)

        t_seg0 = time.perf_counter()
        res = model.predict(img_bgr, conf=args.conf, imgsz=args.imgsz, iou=0.45, verbose=False, device=0)[0]
        torch.cuda.synchronize()
        seg_ms = (time.perf_counter() - t_seg0) * 1000.0

        vis_2d = img_bgr.copy()
        vis_3d = (img_bgr.astype(np.float32) * 0.55).astype(np.uint8)

        if res.masks is None or len(res.masks) == 0:
            continue

        masks, boxes, confs = filter_duplicate_masks(
            res.masks.data.cpu().numpy(),
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            H,
            W,
        )

        frame_skel_ms, frame_match_ms, frame_3d_ms = 0.0, 0.0, 0.0

        for i, m in enumerate(masks):
            rgb_col = PALETTE_RGB[i % len(PALETTE_RGB)]
            bgr_col = (int(rgb_col[2]), int(rgb_col[1]), int(rgb_col[0]))

            # 1. Option A: 2D skeleton + fork clipping + Vision normal-ray 3D diameter
            skel_info = extract_main_trunk_skeleton_and_vis_diam(m, boxes[i], depth, K, cfg)
            main_mask = skel_info["main_mask"]
            frame_skel_ms += skel_info["t_skel_ms"] + skel_info["t_vis_diam_ms"]

            # 2. Fork-cleaned mask -> camera 3D cloud -> Livox frame -> ray-aware LiDAR match
            t_m0 = time.perf_counter()
            pts_c = mask_to_camera_cloud(main_mask, depth, K, max_d=cfg.max_depth_m)
            pts_l_obj = (T_livox_crect[:3, :3] @ pts_c.T).T + T_livox_crect[:3, 3] if len(pts_c) >= 15 else np.empty((0, 3))
            matched_l = match_radial(pts_l_obj, pts_lidar, cam_origin_l)
            match_ms = (time.perf_counter() - t_m0) * 1000.0
            frame_match_ms += match_ms

            # 3. 3D Semantic Geometry Attributes (PCA + multi-slice circle fit + DBH anchor)
            geom = estimate_trunk_3d_geometry(
                matched_l, pts_lidar, cam_origin_l, d_vis_mm=skel_info["d_vis_mm"], cfg=cfg
            )
            frame_3d_ms += geom["t_total_3d_ms"]

            p0 = geom["p0_dbh"]
            v = geom["v"]
            dist_c = float(np.linalg.norm(p0 - cam_origin_l)) if geom["valid"] else 0.0

            print(
                f"{fi:5d} T{i:2d} {confs[i]:5.2f} {dist_c:5.2f}m {geom['n_lidar']:5d} | "
                f"{geom['diam_vis_mm']:9.1f} {geom['diam_lidar_mm']:9.1f} {geom['diam_chord_mm']:9.1f} "
                f"{geom['diam_source']:>13s} {geom['fit_rmse_mm']:5.1f} {geom['n_slices_circle']}/{geom['n_slices_total']:<3d} | "
                f"{geom['inclination_deg']:5.1f} {geom['linearity']:5.2f} "
                f"({p0[0]:6.2f},{p0[1]:6.2f},{p0[2]:5.2f}) | "
                f"{skel_info['t_skel_ms']:5.1f} {skel_info['t_vis_diam_ms']:5.1f} "
                f"{geom['t_pca_ms']:5.1f} {geom['t_circle_ms']:5.1f} {geom['t_dbh_ms']:5.1f} {geom['t_total_3d_ms']:6.2f}"
            )

            rows.append(
                {
                    "frame": fi,
                    "trunk_id": f"T{i}",
                    "conf": round(confs[i], 3),
                    "dist_cam_m": round(dist_c, 2),
                    "n_lidar": geom["n_lidar"],
                    "d_vis_mm": round(geom["diam_vis_mm"], 1),
                    "d_lidar_mm": round(geom["diam_lidar_mm"], 1),
                    "d_chord_mm": round(geom["diam_chord_mm"], 1),
                    "d_final_mm": round(geom["diam_mm"], 1),
                    "diam_source": geom["diam_source"],
                    "fit_rmse_mm": round(geom["fit_rmse_mm"], 1),
                    "n_slices_circle": geom["n_slices_circle"],
                    "n_slices_total": geom["n_slices_total"],
                    "inclination_deg": round(geom["inclination_deg"], 2),
                    "linearity": round(geom["linearity"], 3),
                    "p0_x": round(p0[0], 3),
                    "p0_y": round(p0[1], 3),
                    "p0_z": round(p0[2], 3),
                    "z_gnd": round(geom["z_gnd"], 3),
                    "dist_origin_m": round(geom["dist_origin"], 3),
                    "t_skel_ms": round(skel_info["t_skel_ms"], 2),
                    "t_vis_diam_ms": round(skel_info["t_vis_diam_ms"], 2),
                    "t_pca_ms": round(geom["t_pca_ms"], 2),
                    "t_circle_ms": round(geom["t_circle_ms"], 2),
                    "t_dbh_ms": round(geom["t_dbh_ms"], 2),
                    "t_total_3d_ms": round(geom["t_total_3d_ms"], 2),
                }
            )

            # --- Draw Left Panel: Fork-cleaned 2D mask + pruned skeleton + junctions + normal rays ---
            # Show removed fork region faintly in dark gray, kept main trunk in vivid color
            removed_fork = np.logical_and(m, ~main_mask)
            vis_2d[removed_fork] = (0.6 * vis_2d[removed_fork] + 0.4 * np.array([90, 90, 90])).astype(np.uint8)
            vis_2d[main_mask] = (0.50 * vis_2d[main_mask] + 0.50 * np.array(bgr_col)).astype(np.uint8)
            cnts, _ = cv2.findContours(main_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_2d, cnts, -1, bgr_col, 2)

            poly = skel_info["polyline_global"]
            if len(poly) >= 2:
                cv2.polylines(vis_2d, [poly.reshape(-1, 1, 2)], False, (0, 255, 255), 2, cv2.LINE_AA)
            for p_a, p_b in skel_info["vis_rays"]:
                cv2.line(vis_2d, p_a, p_b, (255, 255, 255), 2)
            for jx, jy in skel_info["junctions_global"]:
                cv2.circle(vis_2d, (jx, jy), 5, (255, 255, 255), -1)
                cv2.circle(vis_2d, (jx, jy), 3, (0, 0, 255), -1)

            x1, y1 = int(boxes[i][0]), int(boxes[i][1])
            cv2.putText(
                vis_2d,
                f"T{i} Dv={geom['diam_vis_mm']:.0f}mm",
                (x1, max(22, y1 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            # --- Draw Right Panel: Matched LiDAR pts + 3D PCA axis + DBH circle & anchor ---
            if len(matched_l) > 0:
                uv_l, ok_l = project_3d_to_2d(matched_l, T_crect_livox, K)
                for u0, v0 in uv_l[ok_l]:
                    iu, iv = int(round(u0)), int(round(v0))
                    if 0 <= iu < W and 0 <= iv < H:
                        cv2.circle(vis_3d, (iu, iv), 2, bgr_col, -1)

            if geom["valid"]:
                # Draw 3D PCA axis from t_min to t_max
                p_bot = p0 + geom["t_min"] * v
                p_top = p0 + geom["t_max"] * v
                uv_ax, ok_ax = project_3d_to_2d(np.vstack([p_bot, p_top, p0]), T_crect_livox, K)
                if ok_ax[0] and ok_ax[1]:
                    cv2.arrowedLine(
                        vis_3d,
                        (int(round(uv_ax[0, 0])), int(round(uv_ax[0, 1]))),
                        (int(round(uv_ax[1, 0])), int(round(uv_ax[1, 1]))),
                        (0, 255, 255),
                        3,
                        tipLength=0.12,
                    )
                # Draw DBH 3D circle ring at z_gnd + 1.3m
                r_m = geom["diam_mm"] * 0.5e-3
                u_a = np.cross(v, np.array([1.0, 0.0, 0.0]))
                if np.linalg.norm(u_a) < 1e-4:
                    u_a = np.cross(v, np.array([0.0, 1.0, 0.0]))
                u_a /= np.linalg.norm(u_a)
                u_b = np.cross(v, u_a)
                angs = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                ring_3d = p0[None, :] + r_m * (np.cos(angs)[:, None] * u_a[None, :] + np.sin(angs)[:, None] * u_b[None, :])
                uv_r, ok_r = project_3d_to_2d(ring_3d, T_crect_livox, K)
                if np.all(ok_r):
                    cv2.polylines(vis_3d, [np.round(uv_r).astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 255), 2, cv2.LINE_AA)
                if ok_ax[2]:
                    cx0, cy0 = int(round(uv_ax[2, 0])), int(round(uv_ax[2, 1]))
                    cv2.circle(vis_3d, (cx0, cy0), 5, (0, 0, 255), -1)
                    cv2.circle(vis_3d, (cx0, cy0), 7, (255, 255, 255), 1)
                    lbl = f"T{i} DL={geom['diam_mm']:.0f}mm Inc={geom['inclination_deg']:.1f}d"
                    cv2.putText(vis_3d, lbl, (max(8, cx0 - 65), max(28, cy0 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

        cv2.rectangle(vis_2d, (0, 0), (W, 32), (20, 20, 20), -1)
        cv2.putText(
            vis_2d,
            f"F{fi} | 2D Fork-Clip + Skeleton + Normal Rays ({frame_skel_ms:.1f}ms)",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
        )
        cv2.rectangle(vis_3d, (0, 0), (W, 32), (20, 20, 20), -1)
        cv2.putText(
            vis_3d,
            f"F{fi} | 3D LiDAR PCA + Circle DBH (Seg:{seg_ms:.0f} Match:{frame_match_ms:.0f} Geom3D:{frame_3d_ms:.1f}ms)",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )
        panel = np.hstack([vis_2d, vis_3d])
        cv2.imwrite(os.path.join(args.out_dir, f"geom_panel_{stem}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])

    if rows:
        csv_path = os.path.join(args.out_dir, "m2_geom_table.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved benchmark CSV to {csv_path}")
        print(
            f"Mean per-trunk timing: Skel={np.mean([r['t_skel_ms'] for r in rows]):.2f}ms | "
            f"VisDiam={np.mean([r['t_vis_diam_ms'] for r in rows]):.2f}ms | "
            f"PCA={np.mean([r['t_pca_ms'] for r in rows]):.2f}ms | "
            f"CircleFit={np.mean([r['t_circle_ms'] for r in rows]):.2f}ms | "
            f"DBH={np.mean([r['t_dbh_ms'] for r in rows]):.2f}ms | "
            f"Total3D={np.mean([r['t_total_3d_ms'] for r in rows]):.2f}ms"
        )


if __name__ == "__main__":
    main()
