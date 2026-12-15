#!/usr/bin/env python3
"""Tree-Trunk 3D Semantic Geometry Extraction & Cross-Frame Tracking Library (M2-Part2).

Combines:
  1. 2D Skeleton Topology Pruning & Main-Trunk Isolation + Normal-Ray 3D Diameter
     (adapted from Vision-Chapter RGB-D branch tracking for Y-fork removal & sparse fallback).
  2. 3D LiDAR Robust PCA (Z-up gravity aligned, linearity & inclination gating).
  3. Vectorized Multi-Layer Vertical-Slice 2D Circle Fitting (with transverse chord guardrail
     and unilateral arc center-offset correction).
  4. Local Ground Estimation + Fixed Breast-Height (DBH = z_gnd + 1.3 m) 3D Axis Anchor p0.
  5. Cross-Frame Trunk3DTracker (quality-adaptive 1D Kalman Filter for diameter, weighted PCA
     axis fusion, perpendicular-plane p0 update, two-stage Hungarian association & collinear merge).
"""

from dataclasses import dataclass
import time
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.morphology import skeletonize


@dataclass
class TrunkGeomConfig:
    # --- 1. 2D Skeleton & Fork Removal ---
    min_mask_area: int = 350
    skel_max_dim: int = 220         # Downsample large crop for fast skeletonize (~2-4ms)
    mask_blur_ksize: int = 7
    min_spur_len: int = 12          # On working (possibly 0.5x) skeleton scale
    spur_radius_factor: float = 1.5
    spur_max_iters: int = 4
    smooth_win_size: int = 5
    min_seg_len: int = 10

    # --- 2. Vision Normal-Ray 3D Diameter (Fallback & Ablation Comparison) ---
    min_depth_m: float = 0.8
    max_depth_m: float = 12.0
    diam_num_samples: int = 7
    diam_half_len_px: int = 80
    diam_depth_tol_m: float = 0.18
    diam_min_mm: float = 60.0
    diam_max_mm: float = 1000.0

    # --- 3. 3D LiDAR PCA & Multi-Slice Circle Fitting ---
    min_lidar_pts: int = 35
    trim_z_frac: float = 0.10       # Trim bottom/top 10% for robust PCA
    min_linearity: float = 0.55     # (lambda1 - lambda2) / lambda1
    max_inclination_deg: float = 35.0
    num_slices: int = 6
    slice_thickness_m: float = 0.22
    min_slice_pts: int = 12
    ransac_iters: int = 35
    ransac_inlier_m: float = 0.028
    max_circle_rmse_m: float = 0.038
    chord_min_ratio: float = 0.85   # Guardrail: 0.85*w_chord <= 2R <= 1.65*w_chord
    chord_max_ratio: float = 1.65
    chord_fallback_scale: float = 1.08

    # --- 4. DBH Anchor ---
    dbh_height_m: float = 1.30
    gnd_annulus_min_m: float = 0.45
    gnd_annulus_max_m: float = 2.20
    cam_height_fallback_m: float = 0.98

    # --- 5. Cross-Frame Trunk3DTracker & Adaptive KF ---
    track_max_age: int = 45         # Keep track across brief occlusions
    track_min_hits: int = 3
    track_high_thresh: float = 0.18
    track_max_line_dist_m: float = 0.45
    track_max_angle_deg: float = 28.0
    track_cost_high: float = 0.78
    track_cost_low: float = 0.88
    merge_line_dist_m: float = 0.30
    merge_angle_deg: float = 15.0
    kf_init_p: float = 1600.0       # (40 mm)^2 initial variance
    kf_process_q: float = 4.0       # Small process noise for static tree trunks
    kf_obs_base_r: float = 400.0    # (20 mm)^2 base observation variance

    # --- 6. M3.2 Global Landmark Short-Range Deduplication & Pruning ---
    # Only merge duplicates belonging to the same pass / local visit; long-range loop
    # revisits (> dedup_max_travel_gap_m or > dedup_max_time_gap_s) are intentionally
    # preserved as distinct observations for M3.3 semantic relocalization & M4 loop closure.
    dedup_max_travel_gap_m: float = 25.0
    dedup_max_time_gap_s: float = 35.0
    dedup_max_xy_m: float = 0.55
    dedup_radius_scale: float = 1.25
    dedup_max_dz_m: float = 0.35
    dedup_max_angle_deg: float = 30.0
    dedup_max_diam_rel_diff: float = 0.45
    prune_low_hit_max: int = 4
    prune_min_linearity_low_hits: float = 0.65


# ==========================================
# 1. 2D Skeleton Pruning, Fork Removal & Vision Normal-Ray 3D Diameter
# ==========================================
def _skeleton_neighbors(skel_u8):
    k8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    return cv2.filter2D(skel_u8, cv2.CV_8U, k8, borderType=cv2.BORDER_CONSTANT)


def prune_skeleton_fast(skel_u8, dist_map, cfg: TrunkGeomConfig):
    pruned = skel_u8.copy()
    h, w = pruned.shape
    for _ in range(cfg.spur_max_iters):
        nb = _skeleton_neighbors(pruned)
        endpoints = np.argwhere((pruned == 1) & (nb == 1))
        if len(endpoints) == 0:
            break
        removed = False
        for ey, ex in endpoints:
            if pruned[ey, ex] == 0:
                continue
            path, cy, cx, prev = [(ey, ex)], int(ey), int(ex), None
            hit_junc, jpt = False, None
            while True:
                y0, y1 = max(0, cy - 1), min(h, cy + 2)
                x0, x1 = max(0, cx - 1), min(w, cx + 2)
                nxt = [
                    (y0 + int(dy), x0 + int(dx))
                    for dy, dx in np.argwhere(pruned[y0:y1, x0:x1] == 1)
                    if (y0 + int(dy), x0 + int(dx)) not in ((cy, cx), prev)
                ]
                if not nxt:
                    break
                if nb[cy, cx] >= 3:
                    hit_junc, jpt = True, (cy, cx)
                    break
                prev, (cy, cx) = (cy, cx), nxt[0]
                if nb[cy, cx] >= 3:
                    hit_junc, jpt = True, (cy, cx)
                    break
                path.append((cy, cx))
                if len(path) > max(cfg.min_spur_len, 45):
                    break
            if hit_junc and jpt is not None:
                thresh = max(cfg.min_spur_len, cfg.spur_radius_factor * float(dist_map[jpt[0], jpt[1]]))
                if len(path) < thresh:
                    for py, px in path:
                        pruned[py, px] = 0
                    removed = True
        if not removed:
            break
    return pruned


def order_and_smooth_segment(seg_mask, win_size=5):
    ys, xs = np.where(seg_mask > 0)
    if len(xs) < 3:
        return np.column_stack((xs, ys)).astype(np.float32)

    nb = _skeleton_neighbors(seg_mask)
    endpoints = np.argwhere((seg_mask == 1) & (nb == 1))
    # Prefer starting from bottom endpoint (largest y) for consistent ordering
    if len(endpoints) > 0:
        start_idx = int(np.argmax(endpoints[:, 0]))
        start = (int(endpoints[start_idx, 0]), int(endpoints[start_idx, 1]))
    else:
        start = (int(ys[0]), int(xs[0]))

    h, w = seg_mask.shape
    visited = {start}
    ordered = [start]
    cy, cx = start
    while True:
        y0, y1 = max(0, cy - 1), min(h, cy + 2)
        x0, x1 = max(0, cx - 1), min(w, cx + 2)
        found = False
        for dy, dx in np.argwhere(seg_mask[y0:y1, x0:x1] == 1):
            ny, nx = y0 + int(dy), x0 + int(dx)
            if (ny, nx) not in visited:
                visited.add((ny, nx))
                ordered.append((ny, nx))
                cy, cx = ny, nx
                found = True
                break
        if not found:
            break

    pts = np.array([[p[1], p[0]] for p in ordered], dtype=np.float32)
    if len(pts) >= win_size:
        pad = win_size // 2
        ker = np.ones(win_size, dtype=np.float32) / win_size
        xs_s = np.convolve(np.pad(pts[:, 0], pad, mode="edge"), ker, mode="valid")
        ys_s = np.convolve(np.pad(pts[:, 1], pad, mode="edge"), ker, mode="valid")
        pts = np.column_stack((xs_s, ys_s)).astype(np.float32)
    return pts


def measure_diameter_normal_3d_m(pts_smooth_crop, ox, oy, crop_mask, depth_m, K, cfg: TrunkGeomConfig):
    """Vision-chapter normal-ray 3D diameter measurement on float32 depth (meters)."""
    n = len(pts_smooth_crop)
    if n < 8:
        return 0.0, []

    ch, cw = crop_mask.shape
    dh, dw = depth_m.shape
    fx, fy, cx_cam, cy_cam = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    start_i = max(1, int(n * 0.15))
    end_i = min(n - 2, int(n * 0.85))
    sample_indices = (
        [n // 2]
        if end_i <= start_i
        else np.unique(np.linspace(start_i, end_i, cfg.diam_num_samples, dtype=int))
    )

    win = max(2, min(6, n // 5))
    diams_mm = []
    vis_rays = []

    for idx in sample_indices:
        p_prev = pts_smooth_crop[max(0, idx - win)]
        p_next = pts_smooth_crop[min(n - 1, idx + win)]
        tangent = p_next - p_prev
        tnorm = float(np.linalg.norm(tangent))
        if tnorm < 1e-5:
            continue
        tx, ty = tangent[0] / tnorm, tangent[1] / tnorm
        nx, ny = -ty, tx
        x0, y0 = float(pts_smooth_crop[idx, 0]), float(pts_smooth_crop[idx, 1])

        pos_pts, neg_pts = [], []
        for sign, bucket in ((1, pos_pts), (-1, neg_pts)):
            for step in range(1, cfg.diam_half_len_px + 1):
                xi = int(round(x0 + sign * step * nx))
                yi = int(round(y0 + sign * step * ny))
                if 0 <= xi < cw and 0 <= yi < ch and crop_mask[yi, xi] > 0:
                    bucket.append((xi, yi))
                else:
                    break

        cross_pts = neg_pts[::-1] + [(int(round(x0)), int(round(y0)))] + pos_pts
        if len(cross_pts) < 3:
            continue

        gxs = np.array([ox + p[0] for p in cross_pts], dtype=np.int32)
        gys = np.array([oy + p[1] for p in cross_pts], dtype=np.int32)
        inb = (gxs >= 0) & (gxs < dw) & (gys >= 0) & (gys < dh)
        gxs, gys = gxs[inb], gys[inb]
        if len(gxs) < 2:
            continue

        zs = depth_m[gys, gxs]
        valid = (zs >= cfg.min_depth_m) & (zs <= cfg.max_depth_m) & np.isfinite(zs)
        if valid.sum() < 2:
            continue

        gxs, gys, zs = gxs[valid], gys[valid], zs[valid]
        ref_z = float(np.median(zs))
        inl = np.abs(zs - ref_z) <= cfg.diam_depth_tol_m
        if inl.sum() < 2:
            continue

        gxs, gys, zs = gxs[inl], gys[inl], zs[inl]
        p_left = np.array([(gxs[0] - cx_cam) * zs[0] / fx, (gys[0] - cy_cam) * zs[0] / fy, zs[0]], dtype=np.float64)
        p_right = np.array([(gxs[-1] - cx_cam) * zs[-1] / fx, (gys[-1] - cy_cam) * zs[-1] / fy, zs[-1]], dtype=np.float64)
        d_mm = float(np.linalg.norm(p_left - p_right) * 1000.0)
        if cfg.diam_min_mm <= d_mm <= cfg.diam_max_mm:
            diams_mm.append(d_mm)
            vis_rays.append(((int(gxs[0]), int(gys[0])), (int(gxs[-1]), int(gys[-1]))))

    return (float(np.median(diams_mm)) if diams_mm else 0.0), vis_rays


def extract_main_trunk_skeleton_and_vis_diam(mask_bool, box, depth_m, K, cfg: TrunkGeomConfig):
    """Option A: Extract pruned 2D skeleton, split at Y-fork junctions, select the main lower trunk
    segment, produce a fork-clipped main-trunk 2D mask, and compute Vision normal-ray 3D diameter.

    Returns dict with:
      - main_mask: bool (H, W) fork-cleaned trunk mask
      - polyline_global: int32 (M, 2) ordered skeleton polyline in full image coordinates
      - junctions_global: list of (x, y) fork points
      - vis_rays: list of ((x1,y1), (x2,y2)) normal cross-section rays for visualization
      - d_vis_mm: float (0.0 if invalid)
      - t_skel_ms, t_vis_diam_ms: float timing breakdown
    """
    t0 = time.perf_counter()
    H, W = mask_bool.shape
    x1 = max(0, int(box[0]) - 4)
    y1 = max(0, int(box[1]) - 4)
    x2 = min(W, int(box[2]) + 4)
    y2 = min(H, int(box[3]) + 4)

    crop_raw = (mask_bool[y1:y2, x1:x2]).astype(np.uint8) * 255
    if cv2.countNonZero(crop_raw) < cfg.min_mask_area:
        return {
            "main_mask": mask_bool,
            "polyline_global": np.empty((0, 2), dtype=np.int32),
            "junctions_global": [],
            "vis_rays": [],
            "d_vis_mm": 0.0,
            "t_skel_ms": (time.perf_counter() - t0) * 1000.0,
            "t_vis_diam_ms": 0.0,
        }

    k = cfg.mask_blur_ksize | 1
    crop_bin = (cv2.GaussianBlur(crop_raw, (k, k), 0) > 127).astype(np.uint8)
    # Keep largest connected component
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(crop_bin, connectivity=8)
    if n_cc <= 1:
        crop = crop_bin
    else:
        best_cc = 1 + int(np.argmax(cc_stats[1:, cv2.CC_STAT_AREA]))
        crop = (cc_lbl == best_cc).astype(np.uint8)

    ch, cw = crop.shape
    max_dim = max(ch, cw)
    scale = min(1.0, cfg.skel_max_dim / float(max_dim)) if max_dim > cfg.skel_max_dim else 1.0

    if scale < 1.0:
        sw, sh = max(8, int(round(cw * scale))), max(8, int(round(ch * scale)))
        crop_s = (cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    else:
        crop_s = crop

    dist_s = cv2.distanceTransform(crop_s, cv2.DIST_L2, 5)
    skel_s = prune_skeleton_fast(skeletonize(crop_s > 0).astype(np.uint8), dist_s, cfg)

    nb = _skeleton_neighbors(skel_s)
    junc_mask = ((skel_s == 1) & (nb >= 3)).astype(np.uint8)
    junctions_crop = []
    if np.any(junc_mask):
        nj, jlbl = cv2.connectedComponents(junc_mask, connectivity=8)
        for jl in range(1, nj):
            jys, jxs = np.where(jlbl == jl)
            junctions_crop.append((float(np.mean(jxs)) / scale, float(np.mean(jys)) / scale))

    broken = skel_s.copy()
    if np.any(junc_mask):
        broken[cv2.dilate(junc_mask, np.ones((3, 3), np.uint8), iterations=1) > 0] = 0

    n_lbl, lbls = cv2.connectedComponents(broken, connectivity=8)
    best_seg_mask = None
    best_score = -1.0
    sh_s = crop_s.shape[0]
    for lbl in range(1, n_lbl):
        sm = (lbls == lbl).astype(np.uint8)
        ys_s, xs_s = np.where(sm > 0)
        seg_len = len(xs_s)
        if seg_len < max(5, int(cfg.min_seg_len * scale)):
            continue
        # Main trunk heuristic: prefers long, vertical, lower-in-image segments (below canopy forks)
        yspan = float(ys_s.max() - ys_s.min() + 1)
        mean_y_norm = float(np.mean(ys_s)) / max(1.0, float(sh_s))
        score = (0.5 * seg_len + 0.5 * yspan) * (0.35 + 0.65 * mean_y_norm)
        if score > best_score:
            best_score = score
            best_seg_mask = sm

    if best_seg_mask is None:
        best_seg_mask = skel_s

    pts_s = order_and_smooth_segment(best_seg_mask, win_size=cfg.smooth_win_size)
    pts_crop = pts_s / scale
    polyline_global = (pts_crop + np.array([x1, y1], dtype=np.float32)).astype(np.int32)
    junctions_global = [(int(round(x1 + jx)), int(round(y1 + jy))) for jx, jy in junctions_crop]

    # Build fork-cleaned 2D main-trunk mask:
    # If a fork junction exists near/above the top of the main trunk segment, clip crop above it
    # so Y-fork arms & upper foliage don't contaminate 3D PCA or diameter!
    main_crop = crop.copy()
    if len(pts_crop) >= 5 and len(junctions_crop) > 0:
        seg_y_min = float(np.min(pts_crop[:, 1]))
        seg_y_max = float(np.max(pts_crop[:, 1]))
        # Find junctions sitting above the lower 60% of the main trunk
        upper_juncs = [jy for _, jy in junctions_crop if jy < seg_y_min + 0.45 * max(1.0, seg_y_max - seg_y_min)]
        if upper_juncs:
            clip_y = int(round(max(upper_juncs)))
            if clip_y < ch - 25:
                clipped = main_crop.copy()
                clipped[:clip_y, :] = 0
                if cv2.countNonZero(clipped) >= cfg.min_mask_area:
                    main_crop = clipped

    main_mask = np.zeros((H, W), dtype=bool)
    main_mask[y1:y2, x1:x2] = main_crop > 0
    t_skel_ms = (time.perf_counter() - t0) * 1000.0

    # Vision normal-ray 3D diameter along the ordered main-trunk skeleton
    t_vd0 = time.perf_counter()
    d_vis_mm, vis_rays = measure_diameter_normal_3d_m(pts_crop, x1, y1, main_crop, depth_m, K, cfg)
    t_vis_diam_ms = (time.perf_counter() - t_vd0) * 1000.0

    return {
        "main_mask": main_mask,
        "polyline_global": polyline_global,
        "junctions_global": junctions_global,
        "vis_rays": vis_rays,
        "d_vis_mm": d_vis_mm,
        "t_skel_ms": t_skel_ms,
        "t_vis_diam_ms": t_vis_diam_ms,
    }


# ==========================================
# 2. Vectorized 2D Circle Fitting (RANSAC + Kasa LS)
# ==========================================
def _kasa_circle_fit(xy):
    """Algebraic least-squares 2D circle fit. Returns (cx, cy, r, rmse)."""
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(x), dtype=np.float64)])
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c0 = sol
    r_sq = cx * cx + cy * cy + c0
    if r_sq <= 1e-8:
        return 0.0, 0.0, 0.0, 1e9
    r = float(np.sqrt(r_sq))
    dists = np.hypot(x - cx, y - cy)
    rmse = float(np.sqrt(np.mean((dists - r) ** 2)))
    return float(cx), float(cy), r, rmse


def fit_circle_2d_ransac(xy, w_chord, cfg: TrunkGeomConfig, rng=None):
    """Fast vectorized 3-point RANSAC + Kasa LS refinement with chord-width physical guardrails.

    Basis convention: xy[:, 0] is transverse axis u1, xy[:, 1] is radial axis u2 (pointing away from camera).
    Returns (ok, cx, cy, diam_m, rmse_m).
    """
    n = len(xy)
    if n < cfg.min_slice_pts:
        return False, 0.0, 0.0, 0.0, 1e9

    if rng is None:
        rng = np.random.default_rng(42)

    r_min = max(cfg.diam_min_mm * 0.5e-3, 0.5 * cfg.chord_min_ratio * w_chord)
    r_max = min(cfg.diam_max_mm * 0.5e-3, 0.5 * cfg.chord_max_ratio * w_chord)
    if r_max <= r_min:
        return False, 0.0, 0.0, 0.0, 1e9

    # Vectorized 3-point circumcircle hypotheses
    m = cfg.ransac_iters
    idx = rng.integers(0, n, size=(m, 3))
    p1, p2, p3 = xy[idx[:, 0]], xy[idx[:, 1]], xy[idx[:, 2]]

    ax, ay = p1[:, 0], p1[:, 1]
    bx, by = p2[:, 0], p2[:, 1]
    cx, cy = p3[:, 0], p3[:, 1]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    valid_d = np.abs(d) > 1e-6

    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy

    ux = np.where(valid_d, (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / np.where(valid_d, d, 1.0), 0.0)
    uy = np.where(valid_d, (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / np.where(valid_d, d, 1.0), 0.0)
    rr = np.hypot(ax - ux, ay - uy)

    med_x = float(np.median(xy[:, 0]))
    med_y = float(np.median(xy[:, 1]))
    # Physical sanity on hypotheses: valid radius, center near transverse median & not in front of arc
    hyp_ok = (
        valid_d
        & (rr >= r_min)
        & (rr <= r_max)
        & (np.abs(ux - med_x) <= 0.65 * rr)
        & (uy >= med_y - 0.35 * rr)
    )

    best_inliers = None
    best_cnt = 0
    if np.any(hyp_ok):
        ux_v, uy_v, rr_v = ux[hyp_ok], uy[hyp_ok], rr[hyp_ok]
        # (K, N) distance matrix
        dist_mat = np.hypot(xy[None, :, 0] - ux_v[:, None], xy[None, :, 1] - uy_v[:, None])
        inl_mat = np.abs(dist_mat - rr_v[:, None]) <= cfg.ransac_inlier_m
        cnts = inl_mat.sum(axis=1)
        best_k = int(np.argmax(cnts))
        best_cnt = int(cnts[best_k])
        best_inliers = inl_mat[best_k]

    if best_inliers is not None and best_cnt >= max(cfg.min_slice_pts // 2, 8):
        fcx, fcy, fr, rmse = _kasa_circle_fit(xy[best_inliers])
    else:
        fcx, fcy, fr, rmse = _kasa_circle_fit(xy)

    if (
        r_min <= fr <= r_max
        and rmse <= cfg.max_circle_rmse_m
        and abs(fcx - med_x) <= 0.65 * fr
        and fcy >= med_y - 0.35 * fr
    ):
        return True, fcx, fcy, 2.0 * fr, rmse
    return False, 0.0, 0.0, 0.0, rmse


# ==========================================
# 3. 3D LiDAR Robust PCA + Multi-Slice Circle Fit + DBH Anchor (z_gnd + 1.3m)
# ==========================================
def estimate_local_ground_z(axis_pt_xy, ref_z, local_lidar, trunk_z_min, cam_z, cfg: TrunkGeomConfig):
    """Estimate local ground elevation z_gnd around trunk base using P10 of nearby LiDAR annulus."""
    if local_lidar is not None and len(local_lidar) > 20:
        dx = local_lidar[:, 0] - axis_pt_xy[0]
        dy = local_lidar[:, 1] - axis_pt_xy[1]
        r2 = dx * dx + dy * dy
        m = (
            (r2 >= cfg.gnd_annulus_min_m ** 2)
            & (r2 <= cfg.gnd_annulus_max_m ** 2)
            & (local_lidar[:, 2] <= ref_z + 0.5)
        )
        if m.sum() >= 20:
            return float(np.percentile(local_lidar[m, 2], 10))
    if trunk_z_min is not None:
        return float(trunk_z_min)
    return float(cam_z - cfg.cam_height_fallback_m)


def estimate_trunk_3d_geometry(
    pts_lidar,
    local_lidar,
    cam_origin,
    d_vis_mm=0.0,
    cfg: TrunkGeomConfig = None,
):
    """Compute the 3 semantic geometric attributes of a matched tree trunk point cloud:
      1. 3D PCA principal direction `v` (Z-up: v_z >= 0), inclination_deg, linearity
      2. Diameter `diam_mm` (primary: 3D LiDAR multi-slice circle fit w/ chord guardrail;
         secondary: chord-compensated LiDAR; fallback: Vision normal-ray 3D `d_vis_mm`)
      3. Spatial position `p0` on the true fitted trunk centerline at DBH = z_gnd + 1.3 m

    Also records exact per-stage execution time in milliseconds.
    """
    if cfg is None:
        cfg = TrunkGeomConfig()

    pts = np.asarray(pts_lidar, dtype=np.float64)
    n_pts = len(pts)
    result = {
        "valid": False,
        "geom_pass": False,
        "n_lidar": n_pts,
        "v": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        "inclination_deg": 0.0,
        "linearity": 0.0,
        "diam_mm": 0.0,
        "diam_lidar_mm": 0.0,
        "diam_chord_mm": 0.0,
        "diam_vis_mm": float(d_vis_mm),
        "diam_source": "none",
        "fit_rmse_mm": 0.0,
        "n_slices_circle": 0,
        "n_slices_total": 0,
        "p0_dbh": np.zeros(3, dtype=np.float64),
        "z_gnd": 0.0,
        "dist_origin": 0.0,
        "t_min": -0.5,
        "t_max": 0.5,
        "t_pca_ms": 0.0,
        "t_circle_ms": 0.0,
        "t_dbh_ms": 0.0,
        "t_total_3d_ms": 0.0,
    }
    if n_pts < 15:
        return result

    t_all0 = time.perf_counter()

    # --- Step B1: Robust 2-pass 3D PCA ---
    t0 = time.perf_counter()
    z_lo, z_hi = np.percentile(pts[:, 2], [100.0 * cfg.trim_z_frac, 100.0 * (1.0 - cfg.trim_z_frac)])
    mid_mask = (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
    pts_pca = pts[mid_mask] if mid_mask.sum() >= 15 else pts

    c0 = pts_pca.mean(axis=0)
    cov0 = np.cov((pts_pca - c0).T)
    eigvals0, eigvecs0 = np.linalg.eigh(cov0)
    v0 = eigvecs0[:, 2]
    if v0[2] < 0:
        v0 = -v0

    # Reject radial outliers from initial axis and recompute PCA
    diff0 = pts_pca - c0
    proj0 = (diff0 @ v0)[:, None] * v0[None, :]
    rad0 = np.linalg.norm(diff0 - proj0, axis=1)
    rad_thresh = max(0.45, float(np.percentile(rad0, 90)) * 1.35)
    inl_pca = pts_pca[rad0 <= rad_thresh]
    if len(inl_pca) < 15:
        inl_pca = pts_pca

    c = inl_pca.mean(axis=0)
    cov = np.cov((inl_pca - c).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    l3, l2, l1 = float(max(eigvals[0], 0.0)), float(max(eigvals[1], 0.0)), float(max(eigvals[2], 1e-12))
    v = eigvecs[:, 2]
    if v[2] < 0:
        v = -v
    v /= np.linalg.norm(v) + 1e-12

    linearity = (l1 - l2) / l1
    inclination_deg = float(np.degrees(np.arccos(np.clip(abs(v[2]), 0.0, 1.0))))
    t_pca_ms = (time.perf_counter() - t0) * 1000.0

    # --- Step B2: Multi-Layer Vertical-Slice 2D Circle Fitting ---
    t1 = time.perf_counter()
    ray = c - np.asarray(cam_origin, dtype=np.float64)
    ray_norm = float(np.linalg.norm(ray))
    r_hat = ray / max(ray_norm, 1e-6)

    # Orthonormal cross-section basis (u1: transverse horizontal, u2: away from camera along viewing ray)
    u1 = np.cross(v, r_hat)
    if np.linalg.norm(u1) < 1e-5:
        u1 = np.cross(v, np.array([1.0, 0.0, 0.0]))
    u1 /= np.linalg.norm(u1) + 1e-12
    u2 = np.cross(u1, v)
    u2 /= np.linalg.norm(u2) + 1e-12
    if np.dot(u2, r_hat) < 0:
        u2 = -u2

    rel = pts - c
    s_all = rel @ v
    a_all = rel @ u1
    b_all = rel @ u2

    s_lo, s_hi = np.percentile(s_all, [15, 85])
    slice_centers = (
        np.array([0.5 * (s_lo + s_hi)])
        if (s_hi - s_lo) < cfg.slice_thickness_m
        else np.linspace(s_lo, s_hi, cfg.num_slices)
    )
    half_th = 0.5 * cfg.slice_thickness_m

    circle_diams_m = []
    circle_centers = []
    circle_rmses = []
    chord_diams_m = []
    chord_centers = []
    rng = np.random.default_rng(42)

    for sc in slice_centers:
        sm = np.abs(s_all - sc) <= half_th
        if sm.sum() < cfg.min_slice_pts:
            continue
        xy = np.column_stack([a_all[sm], b_all[sm]])
        # Transverse chord width P95 - P5
        p05, p95 = np.percentile(xy[:, 0], [5, 95])
        w_chord = float(p95 - p05)
        if w_chord < 0.03:
            continue
        d_chord_est = w_chord * cfg.chord_fallback_scale
        if cfg.diam_min_mm * 1e-3 <= d_chord_est <= cfg.diam_max_mm * 1e-3:
            chord_diams_m.append(d_chord_est)
            # Push chord center behind observed front arc along +u2 to compensate unilateral scan offset
            chord_centers.append((float(np.median(xy[:, 0])), float(np.median(xy[:, 1])) + 0.45 * d_chord_est))

        ok, fcx, fcy, d_fit, rmse = fit_circle_2d_ransac(xy, w_chord, cfg, rng=rng)
        if ok:
            circle_diams_m.append(d_fit)
            circle_centers.append((fcx, fcy))
            circle_rmses.append(rmse)

    n_circle = len(circle_diams_m)
    n_chord = len(chord_diams_m)
    diam_chord_mm = float(np.median(chord_diams_m) * 1000.0) if n_chord > 0 else 0.0
    diam_lidar_mm = 0.0
    fit_rmse_mm = float(np.median(circle_rmses) * 1000.0) if n_circle > 0 else 0.0

    # Cross-modal diameter selection & true axis center (require >=2 valid circle slices for robustness)
    if n_pts >= cfg.min_lidar_pts and n_circle >= 2:
        diam_lidar_mm = float(np.median(circle_diams_m) * 1000.0)
        diam_mm = diam_lidar_mm
        diam_source = "lidar_circle"
        ac_med = float(np.median([cc[0] for cc in circle_centers]))
        bc_med = float(np.median([cc[1] for cc in circle_centers]))
    elif n_pts >= cfg.min_lidar_pts and n_chord >= 2:
        diam_lidar_mm = diam_chord_mm
        diam_mm = diam_chord_mm
        diam_source = "lidar_chord"
        ac_med = float(np.median([cc[0] for cc in chord_centers]))
        bc_med = float(np.median([cc[1] for cc in chord_centers]))
    elif d_vis_mm > 0.0:
        diam_mm = float(d_vis_mm)
        diam_source = "vis_fallback"
        ac_med = float(np.median(a_all))
        bc_med = float(np.median(b_all)) + 0.45 * (diam_mm * 1e-3)
    else:
        diam_mm = diam_chord_mm
        diam_source = "lidar_chord_weak" if diam_chord_mm > 0 else "none"
        ac_med = float(np.median(a_all))
        bc_med = float(np.median(b_all))

    t_circle_ms = (time.perf_counter() - t1) * 1000.0

    # --- Step B3: DBH Spatial Anchor p0 at z_gnd + 1.3 m ---
    t2 = time.perf_counter()
    p_axis = c + ac_med * u1 + bc_med * u2
    z_gnd = estimate_local_ground_z(
        p_axis[:2], p_axis[2], local_lidar, float(np.min(pts[:, 2])), float(cam_origin[2]), cfg
    )
    z_dbh = z_gnd + cfg.dbh_height_m
    vz_safe = v[2] if abs(v[2]) > 0.2 else 1.0
    t_dbh = (z_dbh - p_axis[2]) / vz_safe
    p0_dbh = p_axis + t_dbh * v

    s_from_p0 = (pts - p0_dbh) @ v
    t_min = float(np.percentile(s_from_p0, 2))
    t_max = float(np.percentile(s_from_p0, 98))
    t_dbh_ms = (time.perf_counter() - t2) * 1000.0
    t_total_3d_ms = (time.perf_counter() - t_all0) * 1000.0

    geom_pass = (
        linearity >= cfg.min_linearity
        and inclination_deg <= cfg.max_inclination_deg
        and diam_mm >= cfg.diam_min_mm
        and diam_mm <= cfg.diam_max_mm
    )

    result.update(
        {
            "valid": diam_mm > 0.0,
            "geom_pass": geom_pass,
            "v": v,
            "inclination_deg": inclination_deg,
            "linearity": linearity,
            "diam_mm": diam_mm,
            "diam_lidar_mm": diam_lidar_mm,
            "diam_chord_mm": diam_chord_mm,
            "diam_vis_mm": float(d_vis_mm),
            "diam_source": diam_source,
            "fit_rmse_mm": fit_rmse_mm,
            "n_slices_circle": n_circle,
            "n_slices_total": n_chord,
            "p0_dbh": p0_dbh,
            "z_gnd": z_gnd,
            "dist_origin": float(np.linalg.norm(p0_dbh)),
            "t_min": t_min,
            "t_max": t_max,
            "t_pca_ms": t_pca_ms,
            "t_circle_ms": t_circle_ms,
            "t_dbh_ms": t_dbh_ms,
            "t_total_3d_ms": t_total_3d_ms,
        }
    )
    return result


# ==========================================
# 4. Cross-Frame 3D Trunk Tracker & Adaptive Kalman Filter
# ==========================================
def point_to_line_dist_3d(pt, line_p0, line_v):
    w = pt - line_p0
    return float(np.linalg.norm(w - np.dot(w, line_v) * line_v))


class Trunk3DTrack:
    _id_counter = 1

    def __init__(self, obs, cfg: TrunkGeomConfig, stamp=None, kf_id=None, travel_m=None):
        self.cfg = cfg
        self.track_id = Trunk3DTrack._id_counter
        Trunk3DTrack._id_counter += 1

        self.p0 = obs["p0_dbh"].copy()
        self.v = obs["v"].copy()
        self.diam_mm = float(obs["diam_mm"])
        self.P_diam = float(cfg.kf_init_p)
        self.z_gnd = float(obs["z_gnd"])
        self.t_min = float(obs["t_min"])
        self.t_max = float(obs["t_max"])
        self.linearity = float(obs["linearity"])
        self.diam_source = obs["diam_source"]

        self.hits = 1
        self.time_since_update = 0
        self.confirmed = False
        self.last_conf = float(obs.get("conf", 0.5))
        self.last_raw_diam = self.diam_mm

        # M3.1 / M3.2 temporal, trajectory, and observation-uncertainty tracking
        self.first_seen_time = float(stamp) if stamp is not None else None
        self.last_seen_time = float(stamp) if stamp is not None else None
        self.first_kf_id = int(kf_id) if kf_id is not None else None
        self.last_kf_id = int(kf_id) if kf_id is not None else None
        self.first_travel_m = float(travel_m) if travel_m is not None else None
        self.last_travel_m = float(travel_m) if travel_m is not None else None
        self.kf_ids = [int(kf_id)] if kf_id is not None else []
        self.merged_from_ids = []

        self.diam_source_counts = {"lidar_circle": 0, "lidar_chord": 0, "vis_fallback": 0, "other": 0}
        self._inc_source_count(self.diam_source)
        self._diam_hist = [self.diam_mm]
        self._inc_hist = [self.inclination_deg]
        self._p0_hist = [self.p0.copy()]

    def _inc_source_count(self, src):
        if src.startswith("lidar_circle"):
            self.diam_source_counts["lidar_circle"] += 1
        elif src.startswith("lidar_chord"):
            self.diam_source_counts["lidar_chord"] += 1
        elif src.startswith("vis"):
            self.diam_source_counts["vis_fallback"] += 1
        else:
            self.diam_source_counts["other"] += 1

    @property
    def inclination_deg(self):
        return float(np.degrees(np.arccos(np.clip(abs(self.v[2]), 0.0, 1.0))))

    @property
    def dist_origin(self):
        return float(np.linalg.norm(self.p0))

    @property
    def diam_std_mm(self):
        return float(np.std(self._diam_hist)) if len(self._diam_hist) >= 2 else 0.0

    @property
    def inc_std_deg(self):
        return float(np.std(self._inc_hist)) if len(self._inc_hist) >= 2 else 0.0

    @property
    def p0_std_m(self):
        if len(self._p0_hist) < 2:
            return np.zeros(3, dtype=np.float64)
        return np.std(np.asarray(self._p0_hist, dtype=np.float64), axis=0)

    def predict(self):
        self.P_diam += self.cfg.kf_process_q
        self.time_since_update += 1

    def update(self, obs, stamp=None, kf_id=None, travel_m=None):
        # Quality score favors LiDAR circle fits, high point count, and closer observations
        src_w = 1.0 if obs["diam_source"].startswith("lidar_circle") else (0.55 if obs["diam_source"].startswith("lidar_chord") else 0.30)
        pts_w = min(1.0, obs["n_lidar"] / 300.0)
        conf_w = max(0.25, float(obs.get("conf", 0.5)))
        quality = max(0.08, src_w * (0.5 + 0.5 * pts_w) * conf_w)

        # 1. Quality-adaptive 1D Kalman Filter for diameter
        R_diam = self.cfg.kf_obs_base_r / quality
        K = self.P_diam / (self.P_diam + R_diam)
        self.diam_mm = self.diam_mm + K * (obs["diam_mm"] - self.diam_mm)
        self.P_diam = (1.0 - K) * self.P_diam

        # 2. Weighted PCA principal axis fusion (Z-up)
        v_obs = obs["v"]
        if np.dot(self.v, v_obs) < 0:
            v_obs = -v_obs
        w_dir = min(0.35, 0.18 * quality + 0.05)
        self.v = (1.0 - w_dir) * self.v + w_dir * v_obs
        if self.v[2] < 0:
            self.v = -self.v
        self.v /= np.linalg.norm(self.v) + 1e-12

        # 3. Perpendicular-plane p0 update + smooth DBH ground elevation anchor
        p_obs = obs["p0_dbh"]
        t_proj = float(np.dot(p_obs - self.p0, self.v))
        self.p0 = self.p0 + 0.25 * ((p_obs - self.p0) - t_proj * self.v)
        self.z_gnd = 0.8 * self.z_gnd + 0.2 * float(obs["z_gnd"])
        z_dbh = self.z_gnd + self.cfg.dbh_height_m
        if abs(self.v[2]) > 0.2:
            self.p0 = self.p0 + ((z_dbh - self.p0[2]) / self.v[2]) * self.v

        self.t_min = min(self.t_min, float(obs["t_min"]))
        self.t_max = max(self.t_max, float(obs["t_max"]))
        self.linearity = 0.7 * self.linearity + 0.3 * float(obs["linearity"])
        self.diam_source = obs["diam_source"]
        self.last_conf = float(obs.get("conf", 0.5))
        self.last_raw_diam = float(obs["diam_mm"])

        # Update temporal / uncertainty statistics
        self._inc_source_count(self.diam_source)
        self._diam_hist.append(float(obs["diam_mm"]))
        obs_inc = float(np.degrees(np.arccos(np.clip(abs(obs["v"][2]), 0.0, 1.0))))
        self._inc_hist.append(obs_inc)
        self._p0_hist.append(p_obs.copy())

        if stamp is not None:
            st = float(stamp)
            self.first_seen_time = st if self.first_seen_time is None else min(self.first_seen_time, st)
            self.last_seen_time = st if self.last_seen_time is None else max(self.last_seen_time, st)
        if kf_id is not None:
            kid = int(kf_id)
            self.first_kf_id = kid if self.first_kf_id is None else min(self.first_kf_id, kid)
            self.last_kf_id = kid if self.last_kf_id is None else max(self.last_kf_id, kid)
            if not self.kf_ids or self.kf_ids[-1] != kid:
                self.kf_ids.append(kid)
        if travel_m is not None:
            tr = float(travel_m)
            self.first_travel_m = tr if self.first_travel_m is None else min(self.first_travel_m, tr)
            self.last_travel_m = tr if self.last_travel_m is None else max(self.last_travel_m, tr)

        self.hits += 1
        self.time_since_update = 0
        if self.hits >= self.cfg.track_min_hits:
            self.confirmed = True

    def merge_from(self, other: "Trunk3DTrack"):
        """Precision/hit-weighted fusion of a duplicate same-pass track into this canonical landmark."""
        h1, h2 = float(max(1, self.hits)), float(max(1, other.hits))
        w1 = h1 / (h1 + h2)
        w2 = h2 / (h1 + h2)

        # Inverse-variance Kalman fusion for diameter
        inv_p1 = 1.0 / max(self.P_diam, 1.0)
        inv_p2 = 1.0 / max(other.P_diam, 1.0)
        self.diam_mm = (inv_p1 * self.diam_mm + inv_p2 * other.diam_mm) / (inv_p1 + inv_p2)
        self.P_diam = 1.0 / (inv_p1 + inv_p2)

        # Hit-weighted PCA axis fusion (Z-up)
        v2 = other.v if np.dot(self.v, other.v) >= 0 else -other.v
        self.v = w1 * self.v + w2 * v2
        if self.v[2] < 0:
            self.v = -self.v
        self.v /= np.linalg.norm(self.v) + 1e-12

        # Hit-weighted DBH spatial anchor & ground elevation
        self.z_gnd = w1 * self.z_gnd + w2 * other.z_gnd
        self.p0 = w1 * self.p0 + w2 * other.p0
        z_dbh = self.z_gnd + self.cfg.dbh_height_m
        if abs(self.v[2]) > 0.2:
            self.p0 = self.p0 + ((z_dbh - self.p0[2]) / self.v[2]) * self.v

        self.t_min = min(self.t_min, other.t_min)
        self.t_max = max(self.t_max, other.t_max)
        self.linearity = w1 * self.linearity + w2 * other.linearity
        if other.diam_source.startswith("lidar_circle"):
            self.diam_source = "lidar_circle"
        self.hits += other.hits
        self.confirmed = self.confirmed or other.confirmed or (self.hits >= self.cfg.track_min_hits)
        self.time_since_update = min(self.time_since_update, other.time_since_update)

        for k in self.diam_source_counts:
            self.diam_source_counts[k] += other.diam_source_counts.get(k, 0)
        self._diam_hist.extend(other._diam_hist)
        self._inc_hist.extend(other._inc_hist)
        self._p0_hist.extend(other._p0_hist)

        if other.first_seen_time is not None:
            self.first_seen_time = (
                other.first_seen_time
                if self.first_seen_time is None
                else min(self.first_seen_time, other.first_seen_time)
            )
        if other.last_seen_time is not None:
            self.last_seen_time = (
                other.last_seen_time
                if self.last_seen_time is None
                else max(self.last_seen_time, other.last_seen_time)
            )
        if other.first_kf_id is not None:
            self.first_kf_id = (
                other.first_kf_id
                if self.first_kf_id is None
                else min(self.first_kf_id, other.first_kf_id)
            )
        if other.last_kf_id is not None:
            self.last_kf_id = (
                other.last_kf_id
                if self.last_kf_id is None
                else max(self.last_kf_id, other.last_kf_id)
            )
        if other.first_travel_m is not None:
            self.first_travel_m = (
                other.first_travel_m
                if self.first_travel_m is None
                else min(self.first_travel_m, other.first_travel_m)
            )
        if other.last_travel_m is not None:
            self.last_travel_m = (
                other.last_travel_m
                if self.last_travel_m is None
                else max(self.last_travel_m, other.last_travel_m)
            )

        self.kf_ids = sorted(set(self.kf_ids).union(other.kf_ids))
        self.merged_from_ids.append(int(other.track_id))
        self.merged_from_ids.extend(other.merged_from_ids)

    def to_dict(self):
        p0_std = self.p0_std_m
        return {
            "id": int(self.track_id),
            "hits": int(self.hits),
            "confirmed": bool(self.confirmed),
            "p0_dbh": [round(float(x), 4) for x in self.p0],
            "p0_std_m": [round(float(x), 4) for x in p0_std],
            "z_gnd": round(float(self.z_gnd), 4),
            "dist_origin_m": round(self.dist_origin, 4),
            "pca_axis": [round(float(x), 5) for x in self.v],
            "inclination_deg": round(self.inclination_deg, 2),
            "inc_std_deg": round(self.inc_std_deg, 2),
            "linearity": round(float(self.linearity), 3),
            "diameter_mm": round(float(self.diam_mm), 1),
            "diameter_m": round(float(self.diam_mm) * 1e-3, 4),
            "diam_std_mm": round(self.diam_std_mm, 1),
            "diam_kf_std_mm": round(float(np.sqrt(max(self.P_diam, 0.0))), 1),
            "diam_source": self.diam_source,
            "diam_source_counts": dict(self.diam_source_counts),
            "t_min_m": round(float(self.t_min), 3),
            "t_max_m": round(float(self.t_max), 3),
            "first_seen_time": round(self.first_seen_time, 4) if self.first_seen_time is not None else None,
            "last_seen_time": round(self.last_seen_time, 4) if self.last_seen_time is not None else None,
            "first_kf_id": self.first_kf_id,
            "last_kf_id": self.last_kf_id,
            "first_travel_m": round(self.first_travel_m, 3) if self.first_travel_m is not None else None,
            "last_travel_m": round(self.last_travel_m, 3) if self.last_travel_m is not None else None,
            "kf_ids": list(self.kf_ids),
            "merged_from_ids": list(self.merged_from_ids),
        }


def _interval_gap(lo1, hi1, lo2, hi2):
    """Non-negative gap between two closed intervals [lo1, hi1] and [lo2, hi2]."""
    if lo1 is None or hi1 is None or lo2 is None or hi2 is None:
        return None
    if hi1 < lo2:
        return float(lo2 - hi1)
    if hi2 < lo1:
        return float(lo1 - hi2)
    return 0.0


class Trunk3DTracker:
    """Two-stage high/low confidence 3D cylindrical trunk tracker with:
      - Online archive revival for brief re-appearances (prevents same-pass ID splits)
      - Global short-range deduplication & precision-weighted landmark fusion (M3.2)
      - Loop-revisit guard (never collapses long-range drifted revisits via Euclidean merge)
    """

    def __init__(self, cfg: TrunkGeomConfig = None):
        self.cfg = cfg if cfg is not None else TrunkGeomConfig()
        self.tracks = []
        self.archived_landmarks = []
        self.id_remap = {}
        self.merge_events = []
        self.pruned_count = 0

    def resolve_id(self, tid):
        cur = int(tid)
        visited = set()
        while cur in self.id_remap and cur not in visited:
            visited.add(cur)
            cur = self.id_remap[cur]
        return cur

    def _record_remap(self, child_id, parent_id):
        child_id = int(child_id)
        parent_id = self.resolve_id(parent_id)
        self.id_remap[child_id] = parent_id
        for k, v in list(self.id_remap.items()):
            if v == child_id:
                self.id_remap[k] = parent_id

    def _compute_cost(self, tracks, dets, travel_m=None):
        cost = np.full((len(tracks), len(dets)), 1e5, dtype=np.float32)
        max_d = self.cfg.track_max_line_dist_m
        max_a = self.cfg.track_max_angle_deg
        for i, trk in enumerate(tracks):
            if (
                travel_m is not None
                and trk.last_travel_m is not None
                and abs(float(travel_m) - trk.last_travel_m) > self.cfg.dedup_max_travel_gap_m
            ):
                continue
            for j, det in enumerate(dets):
                if abs(float(det["p0_dbh"][2]) - float(trk.p0[2])) > 0.75:
                    continue
                d_line = point_to_line_dist_3d(det["p0_dbh"], trk.p0, trk.v)
                ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(trk.v, det["v"])), 0.0, 1.0))))
                if d_line > max_d or ang > max_a:
                    continue
                d_diam = abs(trk.diam_mm - det["diam_mm"]) / max(trk.diam_mm, 50.0)
                cost[i, j] = 0.55 * (d_line / max_d) + 0.25 * (ang / max_a) + 0.20 * min(d_diam, 1.0)
        return cost

    def _associate(self, tracks, dets, thresh, travel_m=None):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        C = self._compute_cost(tracks, dets, travel_m=travel_m)
        rows, cols = linear_sum_assignment(C)
        matched, unm_r, unm_c = [], set(range(len(tracks))), set(range(len(dets)))
        for r, c in zip(rows, cols):
            if C[r, c] <= thresh:
                matched.append((r, c))
                unm_r.discard(r)
                unm_c.discard(c)
        return matched, list(unm_r), list(unm_c)

    def _is_same_pass(self, trk_a: Trunk3DTrack, trk_b: Trunk3DTrack):
        """Return True iff trk_a and trk_b belong to the same local pass (not a long-range loop revisit)."""
        tr_gap = _interval_gap(trk_a.first_travel_m, trk_a.last_travel_m, trk_b.first_travel_m, trk_b.last_travel_m)
        if tr_gap is not None and tr_gap > self.cfg.dedup_max_travel_gap_m:
            return False
        t_gap = _interval_gap(trk_a.first_seen_time, trk_a.last_seen_time, trk_b.first_seen_time, trk_b.last_seen_time)
        if t_gap is not None and t_gap > self.cfg.dedup_max_time_gap_s:
            return False
        return True

    def _is_short_range_duplicate(self, trk_a: Trunk3DTrack, trk_b: Trunk3DTrack):
        """Check whether two confirmed tracks represent the same physical tree in the same pass."""
        if not self._is_same_pass(trk_a, trk_b):
            return False, None
        d_xy = float(np.hypot(trk_a.p0[0] - trk_b.p0[0], trk_a.p0[1] - trk_b.p0[1]))
        d_z = float(abs(trk_a.p0[2] - trk_b.p0[2]))
        r_sum = 0.5e-3 * (trk_a.diam_mm + trk_b.diam_mm)
        xy_lim = max(self.cfg.dedup_max_xy_m, self.cfg.dedup_radius_scale * r_sum)
        if d_xy > xy_lim or d_z > self.cfg.dedup_max_dz_m:
            return False, None
        ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(trk_a.v, trk_b.v)), 0.0, 1.0))))
        if ang > self.cfg.dedup_max_angle_deg:
            return False, None
        diam_rel = abs(trk_a.diam_mm - trk_b.diam_mm) / max(trk_a.diam_mm, trk_b.diam_mm, 50.0)
        if diam_rel > self.cfg.dedup_max_diam_rel_diff:
            return False, None
        return True, {"d_xy": round(d_xy, 3), "d_z": round(d_z, 3), "ang_deg": round(ang, 2), "diam_rel": round(diam_rel, 3)}

    def _try_revive_archive(self, det, stamp, kf_id, travel_m):
        """If an unmatched detection matches a recently archived same-pass landmark, revive & update it."""
        best_idx = -1
        best_dxy = 1e9
        for i, trk in enumerate(self.archived_landmarks):
            if travel_m is not None and trk.last_travel_m is not None:
                if abs(float(travel_m) - trk.last_travel_m) > self.cfg.dedup_max_travel_gap_m:
                    continue
            if stamp is not None and trk.last_seen_time is not None:
                if abs(float(stamp) - trk.last_seen_time) > self.cfg.dedup_max_time_gap_s:
                    continue
            d_xy = float(np.hypot(det["p0_dbh"][0] - trk.p0[0], det["p0_dbh"][1] - trk.p0[1]))
            d_z = float(abs(det["p0_dbh"][2] - trk.p0[2]))
            r_sum = 0.5e-3 * (det["diam_mm"] + trk.diam_mm)
            xy_lim = max(self.cfg.dedup_max_xy_m, self.cfg.dedup_radius_scale * r_sum)
            if d_xy > xy_lim or d_z > self.cfg.dedup_max_dz_m:
                continue
            ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(trk.v, det["v"])), 0.0, 1.0))))
            if ang > self.cfg.dedup_max_angle_deg:
                continue
            diam_rel = abs(trk.diam_mm - det["diam_mm"]) / max(trk.diam_mm, det["diam_mm"], 50.0)
            if diam_rel > self.cfg.dedup_max_diam_rel_diff:
                continue
            if d_xy < best_dxy:
                best_dxy = d_xy
                best_idx = i

        if best_idx >= 0:
            revived = self.archived_landmarks.pop(best_idx)
            revived.update(det, stamp=stamp, kf_id=kf_id, travel_m=travel_m)
            self.tracks.append(revived)
            return revived
        return None

    def consolidate_landmarks(self, prune_weak=False):
        """M3.2: Merge any remaining short-range same-pass duplicate landmarks and optionally prune noise."""
        merged_now = 0
        # 1. Consolidate archived_landmarks pairwise (plus against active confirmed tracks)
        changed = True
        while changed:
            changed = False
            pool = [(False, t) for t in self.archived_landmarks] + [(True, t) for t in self.tracks if t.confirmed]
            n = len(pool)
            for i in range(n):
                active_i, ti = pool[i]
                for j in range(i + 1, n):
                    active_j, tj = pool[j]
                    is_dup, meta = self._is_short_range_duplicate(ti, tj)
                    if not is_dup:
                        continue
                    # Canonical parent: larger hits (tie-break: smaller track_id)
                    if (ti.hits, -ti.track_id) >= (tj.hits, -tj.track_id):
                        parent, child = ti, tj
                        parent_active, child_active = active_i, active_j
                    else:
                        parent, child = tj, ti
                        parent_active, child_active = active_j, active_i

                    self.merge_events.append(
                        {
                            "parent_id": int(parent.track_id),
                            "child_id": int(child.track_id),
                            "parent_hits": int(parent.hits),
                            "child_hits": int(child.hits),
                            "parent_diam_mm": round(float(parent.diam_mm), 1),
                            "child_diam_mm": round(float(child.diam_mm), 1),
                            **meta,
                        }
                    )
                    parent.merge_from(child)
                    self._record_remap(child.track_id, parent.track_id)

                    if child_active:
                        self.tracks = [t for t in self.tracks if t is not child]
                    else:
                        self.archived_landmarks = [t for t in self.archived_landmarks if t is not child]
                    # If an active child merged into an archived parent, promote parent back to active
                    if child_active and not parent_active:
                        self.archived_landmarks = [t for t in self.archived_landmarks if t is not parent]
                        self.tracks.append(parent)

                    merged_now += 1
                    changed = True
                    break
                if changed:
                    break

        # 2. Optional weak-fragment pruning (applied at final export / cleanup)
        if prune_weak:
            kept_arch = []
            for t in self.archived_landmarks:
                if t.hits <= self.cfg.prune_low_hit_max and t.linearity < self.cfg.prune_min_linearity_low_hits:
                    self.pruned_count += 1
                else:
                    kept_arch.append(t)
            self.archived_landmarks = kept_arch

        return merged_now

    def update(self, obs_list, stamp=None, kf_id=None, travel_m=None):
        """Update tracks with current frame's valid trunk geometry observations.
        Returns dict mapping obs_index -> Trunk3DTrack for matched/updated detections.
        """
        for trk in self.tracks:
            trk.predict()

        high_idx = [i for i, o in enumerate(obs_list) if o.get("conf", 0.5) >= self.cfg.track_high_thresh]
        low_idx = [i for i, o in enumerate(obs_list) if o.get("conf", 0.5) < self.cfg.track_high_thresh]
        high_dets = [obs_list[i] for i in high_idx]
        low_dets = [obs_list[i] for i in low_idx]

        det_to_track = {}
        matched_tracks = []

        # Stage 1: high-confidence detections
        m1, unm_trk_idx, unm_high_local = self._associate(
            self.tracks, high_dets, self.cfg.track_cost_high, travel_m=travel_m
        )
        for r, c in m1:
            self.tracks[r].update(high_dets[c], stamp=stamp, kf_id=kf_id, travel_m=travel_m)
            matched_tracks.append(self.tracks[r])
            det_to_track[high_idx[c]] = self.tracks[r]

        # Stage 2: low-confidence rescue against remaining confirmed tracks
        rem_conf_idx = [i for i in unm_trk_idx if self.tracks[i].confirmed]
        rem_tracks = [self.tracks[i] for i in rem_conf_idx]
        m2, _, unm_low_local = self._associate(
            rem_tracks, low_dets, self.cfg.track_cost_low, travel_m=travel_m
        )
        for r, c in m2:
            trk = self.tracks[rem_conf_idx[r]]
            trk.update(low_dets[c], stamp=stamp, kf_id=kf_id, travel_m=travel_m)
            matched_tracks.append(trk)
            det_to_track[low_idx[c]] = trk

        # Stage 3: collinear merge, short-range archive revival, or spawn new track
        unmatched_candidates = [(high_idx[i], high_dets[i]) for i in unm_high_local] + [
            (low_idx[i], low_dets[i]) for i in unm_low_local if low_dets[i].get("geom_pass", False)
        ]
        for orig_idx, det in unmatched_candidates:
            merged = False
            for trk in matched_tracks + self.tracks:
                if (
                    travel_m is not None
                    and trk.last_travel_m is not None
                    and abs(float(travel_m) - trk.last_travel_m) > self.cfg.dedup_max_travel_gap_m
                ):
                    continue
                if abs(float(det["p0_dbh"][2]) - float(trk.p0[2])) > 0.75:
                    continue
                d_line = point_to_line_dist_3d(det["p0_dbh"], trk.p0, trk.v)
                ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(trk.v, det["v"])), 0.0, 1.0))))
                if d_line < self.cfg.merge_line_dist_m and ang < self.cfg.merge_angle_deg:
                    trk.update(det, stamp=stamp, kf_id=kf_id, travel_m=travel_m)
                    det_to_track[orig_idx] = trk
                    merged = True
                    break
            if not merged:
                revived = self._try_revive_archive(det, stamp=stamp, kf_id=kf_id, travel_m=travel_m)
                if revived is not None:
                    det_to_track[orig_idx] = revived
                    merged = True
            if not merged:
                new_trk = Trunk3DTrack(det, self.cfg, stamp=stamp, kf_id=kf_id, travel_m=travel_m)
                self.tracks.append(new_trk)
                det_to_track[orig_idx] = new_trk

        # Archive aged confirmed tracks into persistent global landmark list (never forget mapped trees!)
        archived_any = False
        active = []
        for trk in self.tracks:
            if trk.time_since_update <= self.cfg.track_max_age:
                active.append(trk)
            elif trk.confirmed:
                self.archived_landmarks.append(trk)
                archived_any = True
        self.tracks = active

        if archived_any:
            self.consolidate_landmarks(prune_weak=False)

        return det_to_track

    def all_confirmed_landmarks(self):
        return self.archived_landmarks + [t for t in self.tracks if t.confirmed]


def deduplicate_landmark_dicts(landmarks, cfg: TrunkGeomConfig = None, id_gap_fallback=25):
    """Offline/post-hoc M3.2 short-range deduplication on exported landmark dicts (works on both M2 and M3 JSON).

    Preserves long-range loop revisits (where travel gap > dedup_max_travel_gap_m, time gap > dedup_max_time_gap_s,
    or dz > dedup_max_dz_m).
    Returns (deduped_landmarks, merge_events, id_remap).
    """
    if cfg is None:
        cfg = TrunkGeomConfig()

    # Deep copy working entries
    items = []
    for lm in landmarks:
        c = dict(lm)
        c["p0_dbh"] = np.asarray(lm["p0_dbh"], dtype=np.float64)
        c["pca_axis"] = np.asarray(lm["pca_axis"], dtype=np.float64)
        c["merged_from_ids"] = list(lm.get("merged_from_ids", []))
        items.append(c)

    id_remap = {}
    merge_events = []

    def _same_pass(a, b):
        if a.get("first_travel_m") is not None and b.get("first_travel_m") is not None:
            gap = _interval_gap(a["first_travel_m"], a["last_travel_m"], b["first_travel_m"], b["last_travel_m"])
            if gap is not None and gap > cfg.dedup_max_travel_gap_m:
                return False
        if a.get("first_seen_time") is not None and b.get("first_seen_time") is not None:
            tgap = _interval_gap(a["first_seen_time"], a["last_seen_time"], b["first_seen_time"], b["last_seen_time"])
            if tgap is not None and tgap > cfg.dedup_max_time_gap_s:
                return False
        if (
            a.get("first_travel_m") is None
            and a.get("first_seen_time") is None
            and abs(int(a["id"]) - int(b["id"])) > id_gap_fallback
        ):
            return False
        return True

    changed = True
    while changed:
        changed = False
        n = len(items)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = items[i], items[j]
                if not _same_pass(a, b):
                    continue
                d_xy = float(np.hypot(a["p0_dbh"][0] - b["p0_dbh"][0], a["p0_dbh"][1] - b["p0_dbh"][1]))
                d_z = float(abs(a["p0_dbh"][2] - b["p0_dbh"][2]))
                r_sum = 0.5e-3 * (float(a["diameter_mm"]) + float(b["diameter_mm"]))
                xy_lim = max(cfg.dedup_max_xy_m, cfg.dedup_radius_scale * r_sum)
                if d_xy > xy_lim or d_z > cfg.dedup_max_dz_m:
                    continue
                ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(a["pca_axis"], b["pca_axis"])), 0.0, 1.0))))
                if ang > cfg.dedup_max_angle_deg:
                    continue
                diam_rel = abs(float(a["diameter_mm"]) - float(b["diameter_mm"])) / max(
                    float(a["diameter_mm"]), float(b["diameter_mm"]), 50.0
                )
                if diam_rel > cfg.dedup_max_diam_rel_diff:
                    continue

                if (int(a["hits"]), -int(a["id"])) >= (int(b["hits"]), -int(b["id"])):
                    p, ch, drop_idx = a, b, j
                else:
                    p, ch, drop_idx = b, a, i

                h1, h2 = float(max(1, p["hits"])), float(max(1, ch["hits"]))
                w1, w2 = h1 / (h1 + h2), h2 / (h1 + h2)

                merge_events.append(
                    {
                        "parent_id": int(p["id"]),
                        "child_id": int(ch["id"]),
                        "parent_hits": int(p["hits"]),
                        "child_hits": int(ch["hits"]),
                        "parent_diam_mm": round(float(p["diameter_mm"]), 1),
                        "child_diam_mm": round(float(ch["diameter_mm"]), 1),
                        "d_xy": round(d_xy, 3),
                        "d_z": round(d_z, 3),
                        "ang_deg": round(ang, 2),
                        "diam_rel": round(diam_rel, 3),
                    }
                )

                v2 = ch["pca_axis"] if np.dot(p["pca_axis"], ch["pca_axis"]) >= 0 else -ch["pca_axis"]
                v_new = w1 * p["pca_axis"] + w2 * v2
                if v_new[2] < 0:
                    v_new = -v_new
                v_new /= np.linalg.norm(v_new) + 1e-12

                z_gnd_new = w1 * float(p["z_gnd"]) + w2 * float(ch["z_gnd"])
                p0_new = w1 * p["p0_dbh"] + w2 * ch["p0_dbh"]
                z_dbh = z_gnd_new + cfg.dbh_height_m
                if abs(v_new[2]) > 0.2:
                    p0_new = p0_new + ((z_dbh - p0_new[2]) / v_new[2]) * v_new

                diam_new = w1 * float(p["diameter_mm"]) + w2 * float(ch["diameter_mm"])
                p["p0_dbh"] = p0_new
                p["pca_axis"] = v_new
                p["z_gnd"] = round(z_gnd_new, 4)
                p["dist_origin_m"] = round(float(np.linalg.norm(p0_new)), 4)
                p["inclination_deg"] = round(float(np.degrees(np.arccos(np.clip(abs(v_new[2]), 0.0, 1.0)))), 2)
                p["diameter_mm"] = round(diam_new, 1)
                p["diameter_m"] = round(diam_new * 1e-3, 4)
                p["linearity"] = round(w1 * float(p["linearity"]) + w2 * float(ch["linearity"]), 3)
                p["hits"] = int(p["hits"]) + int(ch["hits"])
                p["t_min_m"] = round(min(float(p["t_min_m"]), float(ch["t_min_m"])), 3)
                p["t_max_m"] = round(max(float(p["t_max_m"]), float(ch["t_max_m"])), 3)
                p["merged_from_ids"].append(int(ch["id"]))
                p["merged_from_ids"].extend(ch["merged_from_ids"])

                cid, pid = int(ch["id"]), int(p["id"])
                id_remap[cid] = pid
                for k, v in list(id_remap.items()):
                    if v == cid:
                        id_remap[k] = pid

                items.pop(drop_idx)
                changed = True
                break
            if changed:
                break

    out = []
    for c in items:
        c["p0_dbh"] = [round(float(x), 4) for x in c["p0_dbh"]]
        c["pca_axis"] = [round(float(x), 5) for x in c["pca_axis"]]
        out.append(c)
    return out, merge_events, id_remap
