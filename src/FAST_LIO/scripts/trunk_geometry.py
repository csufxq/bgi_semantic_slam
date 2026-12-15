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

    def __init__(self, obs, cfg: TrunkGeomConfig):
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

    @property
    def inclination_deg(self):
        return float(np.degrees(np.arccos(np.clip(abs(self.v[2]), 0.0, 1.0))))

    @property
    def dist_origin(self):
        return float(np.linalg.norm(self.p0))

    def predict(self):
        self.P_diam += self.cfg.kf_process_q
        self.time_since_update += 1

    def update(self, obs):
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

        self.hits += 1
        self.time_since_update = 0
        if self.hits >= self.cfg.track_min_hits:
            self.confirmed = True

    def to_dict(self):
        return {
            "id": int(self.track_id),
            "hits": int(self.hits),
            "confirmed": bool(self.confirmed),
            "p0_dbh": [round(float(x), 4) for x in self.p0],
            "z_gnd": round(float(self.z_gnd), 4),
            "dist_origin_m": round(self.dist_origin, 4),
            "pca_axis": [round(float(x), 5) for x in self.v],
            "inclination_deg": round(self.inclination_deg, 2),
            "linearity": round(float(self.linearity), 3),
            "diameter_mm": round(float(self.diam_mm), 1),
            "diameter_m": round(float(self.diam_mm) * 1e-3, 4),
            "diam_source": self.diam_source,
            "t_min_m": round(float(self.t_min), 3),
            "t_max_m": round(float(self.t_max), 3),
        }


class Trunk3DTracker:
    """Two-stage high/low confidence 3D cylindrical trunk tracker with collinear merging."""

    def __init__(self, cfg: TrunkGeomConfig = None):
        self.cfg = cfg if cfg is not None else TrunkGeomConfig()
        self.tracks = []
        self.archived_landmarks = []

    def _compute_cost(self, tracks, dets):
        cost = np.full((len(tracks), len(dets)), 1e5, dtype=np.float32)
        max_d = self.cfg.track_max_line_dist_m
        max_a = self.cfg.track_max_angle_deg
        for i, trk in enumerate(tracks):
            for j, det in enumerate(dets):
                d_line = point_to_line_dist_3d(det["p0_dbh"], trk.p0, trk.v)
                ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(trk.v, det["v"])), 0.0, 1.0))))
                if d_line > max_d or ang > max_a:
                    continue
                d_diam = abs(trk.diam_mm - det["diam_mm"]) / max(trk.diam_mm, 50.0)
                cost[i, j] = 0.55 * (d_line / max_d) + 0.25 * (ang / max_a) + 0.20 * min(d_diam, 1.0)
        return cost

    def _associate(self, tracks, dets, thresh):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        C = self._compute_cost(tracks, dets)
        rows, cols = linear_sum_assignment(C)
        matched, unm_r, unm_c = [], set(range(len(tracks))), set(range(len(dets)))
        for r, c in zip(rows, cols):
            if C[r, c] <= thresh:
                matched.append((r, c))
                unm_r.discard(r)
                unm_c.discard(c)
        return matched, list(unm_r), list(unm_c)

    def update(self, obs_list):
        """Update tracks with current frame's valid trunk geometry observations.
        Returns list of (obs_index, Trunk3DTrack) pairs for matched/updated detections.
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
        m1, unm_trk_idx, unm_high_local = self._associate(self.tracks, high_dets, self.cfg.track_cost_high)
        for r, c in m1:
            self.tracks[r].update(high_dets[c])
            matched_tracks.append(self.tracks[r])
            det_to_track[high_idx[c]] = self.tracks[r]

        # Stage 2: low-confidence rescue against remaining confirmed tracks
        rem_conf_idx = [i for i in unm_trk_idx if self.tracks[i].confirmed]
        rem_tracks = [self.tracks[i] for i in rem_conf_idx]
        m2, _, unm_low_local = self._associate(rem_tracks, low_dets, self.cfg.track_cost_low)
        for r, c in m2:
            trk = self.tracks[rem_conf_idx[r]]
            trk.update(low_dets[c])
            matched_tracks.append(trk)
            det_to_track[low_idx[c]] = trk

        # Stage 3: collinear merge or spawn new track for unmatched detections
        for local_i, det in [(i, high_dets[i]) for i in unm_high_local] + [
            (i, low_dets[i]) for i in unm_low_local if low_dets[i].get("geom_pass", False)
        ]:
            orig_idx = high_idx[local_i] if det in high_dets else low_idx[local_i]
            merged = False
            for trk in matched_tracks + self.tracks:
                d_line = point_to_line_dist_3d(det["p0_dbh"], trk.p0, trk.v)
                ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(trk.v, det["v"])), 0.0, 1.0))))
                if d_line < self.cfg.merge_line_dist_m and ang < self.cfg.merge_angle_deg:
                    trk.update(det)
                    det_to_track[orig_idx] = trk
                    merged = True
                    break
            if not merged:
                new_trk = Trunk3DTrack(det, self.cfg)
                self.tracks.append(new_trk)
                det_to_track[orig_idx] = new_trk

        # Archive aged confirmed tracks into persistent global landmark list (never forget mapped trees!)
        active = []
        for trk in self.tracks:
            if trk.time_since_update <= self.cfg.track_max_age:
                active.append(trk)
            elif trk.confirmed:
                self.archived_landmarks.append(trk)
        self.tracks = active
        return det_to_track

    def all_confirmed_landmarks(self):
        return self.archived_landmarks + [t for t in self.tracks if t.confirmed]
