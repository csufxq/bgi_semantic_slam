#!/usr/bin/env python3
"""Open-Loop Sliding-Window Semantic-Geometric Smoother (SW-SBA) on SE(3) x (R^3 x S^2).

Strictly open-loop & causal (ZERO loop closure!):
  Couples M2 tree-trunk cylinder axes (DBH anchor p0 + 3D PCA principal axis d_m)
  and optional local LiDAR ground-plane normals directly with sequential LIO odometry
  in a sliding-window Levenberg-Marquardt factor graph.

Factors:
  1. Sequential SE(3) LIO odometry factors with angular-rate-aware anisotropic covariance
     (larger rotational uncertainty during sharp turns where 70-deg narrow-FoV LiDAR degrades).
  2. Window-entry SE(3) prior factor (fixed-lag anchoring for causal sliding-window updates).
  3. Pose-Landmark Tree-Trunk Cylinder factors:
       - Anisotropic 3D position residual (tight perpendicular to trunk axis, soft axial DBH)
       - 2-DoF S^2 tangent-plane axis-orientation alignment residual
  4. Robust Forest Geotropism (Verticality) Prior on trunk landmark axes d_m in S^2:
       - Uses Cauchy/Huber M-estimator so individually leaning trees (10-35 deg) retain their
         true lean while the ensemble of independent trunks locks world roll/pitch horizon
         and eliminates Z-axis pitch-induced dive.
  5. Optional Local Ground-Plane Normal Factor (from live forward LiDAR RANSAC plane fit):
       - Huber-robust prior allowing gentle terrain slopes while guarding treeless open segments.
"""

from dataclasses import dataclass
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from pose_graph_opt import (
    se3_adjoint,
    se3_exp,
    se3_inv,
    se3_log,
    se3_right_jac_inv,
    skew,
    so3_log,
)


# ==========================================
# 1. S^2 Sphere Manifold Utilities
# ==========================================
def s2_tangent_basis(d):
    """Return 3x2 orthonormal tangent basis B = [u, w] such that [u, w, d] in SO(3)."""
    d = np.asarray(d, dtype=np.float64)
    d = d / (np.linalg.norm(d) + 1e-12)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(d[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(ref, d)
    u /= np.linalg.norm(u) + 1e-12
    w = np.cross(d, u)
    w /= np.linalg.norm(w) + 1e-12
    return np.column_stack([u, w])


def s2_boxplus(d, B, delta_alpha):
    """Retract tangent perturbation B @ delta_alpha onto unit sphere S^2."""
    step = B @ np.asarray(delta_alpha, dtype=np.float64)
    theta = float(np.linalg.norm(step))
    if theta < 1e-9:
        d_new = d + step
        return d_new / (np.linalg.norm(d_new) + 1e-12)
    d_new = np.cos(theta) * d + (np.sin(theta) / theta) * step
    return d_new / (np.linalg.norm(d_new) + 1e-12)


def robust_weight_and_cost(sq_mahal, loss="huber", delta=2.0):
    """Compute (cost, irls_weight) from squared Mahalanobis residual r^2."""
    sq = max(float(sq_mahal), 0.0)
    if loss == "l2" or delta <= 0.0:
        return 0.5 * sq, 1.0
    if loss == "cauchy":
        d2 = delta * delta
        cost = 0.5 * d2 * np.log1p(sq / d2)
        w = 1.0 / (1.0 + sq / d2)
        return float(cost), float(w)
    # Default: Huber
    r = float(np.sqrt(sq))
    if r <= delta:
        return 0.5 * sq, 1.0
    return float(delta * (r - 0.5 * delta)), float(delta / r)


# ==========================================
# 2. Local Ground-Plane Extraction Helper (for Online LiDAR Scans)
# ==========================================
def extract_local_ground_normal_body(pts_w, T_w_imu, x_range=(1.2, 7.5), y_abs_max=2.8, z_range=(-1.8, -0.35)):
    """Extract body-frame ground plane normal n_b (+Z up) via fast RANSAC on forward LiDAR points.

    Returns:
        dict with keys `n_body` (3,), `d_body` (float, plane offset n_b^T p + d_body = 0),
        `n_inliers` (int), `rmse_m` (float); or None if ground is not reliably visible.
    """
    if pts_w is None or len(pts_w) < 80:
        return None
    T_w_imu = np.asarray(T_w_imu, dtype=np.float64)
    R = T_w_imu[:3, :3]
    t = T_w_imu[:3, 3]
    p_b = (R.T @ (np.asarray(pts_w, dtype=np.float64) - t).T).T

    mask = (
        (p_b[:, 0] >= x_range[0])
        & (p_b[:, 0] <= x_range[1])
        & (np.abs(p_b[:, 1]) <= y_abs_max)
        & (p_b[:, 2] >= z_range[0])
        & (p_b[:, 2] <= z_range[1])
    )
    pg = p_b[mask]
    if len(pg) < 60:
        return None

    z15 = float(np.percentile(pg[:, 2], 15))
    pg = pg[(pg[:, 2] >= z15 - 0.14) & (pg[:, 2] <= z15 + 0.22)]
    if len(pg) < 45:
        return None

    # Subsample for deterministic ~0.5 ms RANSAC
    if len(pg) > 400:
        idx_sub = np.linspace(0, len(pg) - 1, 400, dtype=int)
        pg_sub = pg[idx_sub]
    else:
        pg_sub = pg

    rng = np.random.default_rng(len(pg_sub) * 13 + 7)
    n_sub = len(pg_sub)
    best_cnt = 0
    best_inl = None
    for _ in range(30):
        s = pg_sub[rng.choice(n_sub, 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = float(np.linalg.norm(n))
        if nn < 1e-6:
            continue
        n /= nn
        if n[2] < 0.0:
            n = -n
        if n[2] < 0.85:
            continue
        dist = np.abs((pg_sub - s[0]) @ n)
        inl = dist < 0.055
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl

    if best_inl is None or best_cnt < max(35, int(0.45 * n_sub)):
        return None

    pin = pg_sub[best_inl]
    c = pin.mean(axis=0)
    _, _, vt = np.linalg.svd(pin - c, full_matrices=False)
    n_b = vt[-1]
    if n_b[2] < 0.0:
        n_b = -n_b
    if n_b[2] < 0.85:
        return None

    res = (pin - c) @ n_b
    rmse = float(np.sqrt(np.mean(res * res)))
    if rmse > 0.055:
        return None

    d_b = -float(np.dot(n_b, c))
    return {
        "n_body": n_b.astype(np.float64),
        "d_body": d_b,
        "n_inliers": int(best_cnt),
        "rmse_m": rmse,
    }


# Precomputed constant index offset grids for fast sparse block assembly
_G66_R, _G66_C = np.meshgrid(np.arange(6, dtype=np.int32), np.arange(6, dtype=np.int32), indexing="ij")
_G66_R, _G66_C = _G66_R.ravel(), _G66_C.ravel()
_G33_R, _G33_C = np.meshgrid(np.arange(3, dtype=np.int32), np.arange(3, dtype=np.int32), indexing="ij")
_G33_R, _G33_C = _G33_R.ravel(), _G33_C.ravel()
_G63_R, _G63_C = np.meshgrid(np.arange(6, dtype=np.int32), np.arange(3, dtype=np.int32), indexing="ij")
_G63_R, _G63_C = _G63_R.ravel(), _G63_C.ravel()
_G36_R, _G36_C = np.meshgrid(np.arange(3, dtype=np.int32), np.arange(6, dtype=np.int32), indexing="ij")
_G36_R, _G36_C = _G36_R.ravel(), _G36_C.ravel()
_G22_R, _G22_C = np.meshgrid(np.arange(2, dtype=np.int32), np.arange(2, dtype=np.int32), indexing="ij")
_G22_R, _G22_C = _G22_R.ravel(), _G22_C.ravel()
_G32_R, _G32_C = np.meshgrid(np.arange(3, dtype=np.int32), np.arange(2, dtype=np.int32), indexing="ij")
_G32_R, _G32_C = _G32_R.ravel(), _G32_C.ravel()
_G23_R, _G23_C = np.meshgrid(np.arange(2, dtype=np.int32), np.arange(3, dtype=np.int32), indexing="ij")
_G23_R, _G23_C = _G23_R.ravel(), _G23_C.ravel()
_GRID_CACHE = {
    (6, 6): (_G66_R, _G66_C),
    (3, 3): (_G33_R, _G33_C),
    (6, 3): (_G63_R, _G63_C),
    (3, 6): (_G36_R, _G36_C),
    (2, 2): (_G22_R, _G22_C),
    (3, 2): (_G32_R, _G32_C),
    (2, 3): (_G23_R, _G23_C),
}


# ==========================================
# 3. Configuration
# ==========================================
@dataclass
class OpenLoopSemanticConfig:
    # --- Sliding-window schedule (strictly causal) ---
    window_travel_m: float = 35.0       # Local sliding window length (meters)
    min_window_kfs: int = 25            # Minimum keyframes before starting optimization
    optimize_stride_m: float = 3.0      # Run sliding-window solve every ~3.0 m of travel
    max_window_kfs: int = 260           # Cap window size for real-time speed (~300 ms/win)

    # --- Sequential LIO Odometry noise model ---
    odom_sigma_xy_m: float = 0.015      # Per sqrt(m) local XY odometry noise
    odom_sigma_z_m: float = 0.025       # Per sqrt(m) local Z odometry noise
    odom_sigma_rp_deg: float = 0.17     # Base roll/pitch noise on straight segments
    odom_sigma_yaw_deg: float = 0.25    # Base yaw noise per sqrt(m)
    turn_rot_beta: float = 1.0          # Linear angular-rate inflation (rad)
    turn_rot_gamma: float = 380.0       # Quadratic sharp-turn inflation (rad^2 -> concentrates pitch/roll correction at sharp turns)

    # --- Tree-Trunk Cylinder Landmark observation factors ---
    enable_trunk_ba: bool = True        # Multi-frame pose-landmark cylinder BA
    trunk_sigma_perp_m: float = 0.055   # Perpendicular-to-axis position noise (m)
    trunk_sigma_axial_m: float = 0.16   # Along-axis DBH height noise (m)
    trunk_sigma_dir_deg: float = 3.0    # Single-frame PCA axis noise (deg)
    trunk_min_obs_in_win: int = 3       # Only include landmarks observed >= 3 times in window
    trunk_min_linearity: float = 0.65   # Reject bushy/low-linearity detections
    trunk_min_lidar_pts: int = 80       # Reject sparse detections
    trunk_obs_loss: str = "cauchy"      # Redescending M-estimator prevents mis-associated stems from pulling yaw
    trunk_obs_huber_delta: float = 2.5  # Robust scale threshold on trunk observation factors
    trunk_max_obs_dev_m: float = 0.25   # Per-observation local XY deviation gate from track median (m)
    trunk_max_track_std_m: float = 0.16 # Reject bimodal / twin-stem merged tracks inside local window (m)

    # --- Forest Geotropism (Verticality) ensemble prior on landmark axis d_m ---
    enable_verticality_prior: bool = True
    vert_prior_sigma_deg: float = 4.5   # Natural forest trunk verticality std (~4.5 deg)
    vert_prior_loss: str = "cauchy"     # "cauchy" strongly downweights leaning trees (>10 deg)
    vert_prior_delta: float = 1.8       # Robust scale in sigma units (~8 deg inflection)
    vert_min_hits_in_win: int = 5       # Require stable multi-frame trunk before verticality prior

    # --- Optional Local Ground-Plane Normal Factor ---
    enable_ground_normal: bool = True
    ground_sigma_deg: float = 4.0       # Terrain slope tolerance (~4 deg)
    ground_loss: str = "huber"
    ground_delta: float = 1.8

    # --- Solver settings ---
    max_iters: int = 12
    incremental_max_iters: int = 6      # Fast warm-started sliding-window solves (< 120 ms/win)
    init_lambda: float = 1e-2
    tol_step: float = 5e-4
    tol_rel_cost: float = 5e-5
    prior_anchor_pos_m: float = 1e-3    # Tight fixed-lag anchor on window entry pose
    prior_anchor_rot_deg: float = 0.02


# ==========================================
# 4. Core Joint SE(3) + Cylinder-Landmark LM Solver
# ==========================================
def solve_semantic_window(
    init_poses,
    odom_rel,
    obs_list,
    lm_init=None,
    ground_obs=None,
    anchor_pose=None,
    cfg: OpenLoopSemanticConfig = None,
):
    """Jointly optimize keyframe poses T_k in SE(3) and trunk landmarks (p_m, d_m) in R^3 x S^2.

    Args:
        init_poses: list of N 4x4 SE(3) initial poses for the window (local idx 0..N-1).
        odom_rel: list of N-1 tuples (Z_ij, ds, dth) where Z_ij = T_raw[i]^{-1} @ T_raw[i+1].
        obs_list: list of dicts with keys:
            `kf_idx` (0..N-1), `lm_idx` (0..M-1), `p_imu` (3,), `v_imu` (3,),
            optional `weight` (float, quality scale around 1.0).
        lm_init: optional dict/list of initial (p_m, d_m) per landmark 0..M-1.
                 If None, initialized by averaging transformed observations.
        ground_obs: optional list of dicts with `kf_idx` (0..N-1), `n_body` (3,), optional `weight`.
        anchor_pose: 4x4 SE(3) prior pose for local kf_idx 0 (defaults to init_poses[0]).
        cfg: OpenLoopSemanticConfig.

    Returns:
        opt_poses: list of N 4x4 SE(3) optimized poses.
        opt_lms: list of M dicts {'p0': (3,), 'd': (3,)}.
        stats: dict of solver diagnostics.
    """
    if cfg is None:
        cfg = OpenLoopSemanticConfig()
    t0 = time.perf_counter()

    N = len(init_poses)
    poses = [np.asarray(T, dtype=np.float64).copy() for T in init_poses]
    if N <= 1:
        return poses, [], {"converged": True, "iters": 0, "solve_ms": 0.0}

    if anchor_pose is None:
        anchor_pose = poses[0].copy()
    anchor_pose_inv = se3_inv(anchor_pose)

    # Remap landmark indices densely 0..M-1 if trunk BA is active
    use_obs = obs_list if cfg.enable_trunk_ba else []
    M = 0
    lm_obs_counts = {}
    if use_obs:
        M = max(o["lm_idx"] for o in use_obs) + 1
        for o in use_obs:
            lm_obs_counts[o["lm_idx"]] = lm_obs_counts.get(o["lm_idx"], 0) + 1

    # Initialize landmark states (p_m, d_m)
    lms_p = []
    lms_d = []
    if M > 0:
        if lm_init is not None and len(lm_init) == M:
            for m_idx in range(M):
                p_m = np.asarray(lm_init[m_idx]["p0"], dtype=np.float64).copy()
                d_m = np.asarray(lm_init[m_idx]["d"], dtype=np.float64).copy()
                d_m /= np.linalg.norm(d_m) + 1e-12
                if d_m[2] < 0.0:
                    d_m = -d_m
                lms_p.append(p_m)
                lms_d.append(d_m)
        else:
            p_acc = [np.zeros(3, dtype=np.float64) for _ in range(M)]
            d_acc = [np.zeros(3, dtype=np.float64) for _ in range(M)]
            w_acc = [0.0 for _ in range(M)]
            for o in use_obs:
                k = o["kf_idx"]
                m_idx = o["lm_idx"]
                w = float(o.get("weight", 1.0))
                R_k, t_k = poses[k][:3, :3], poses[k][:3, 3]
                pw = R_k @ o["p_imu"] + t_k
                vw = R_k @ o["v_imu"]
                if vw[2] < 0.0:
                    vw = -vw
                p_acc[m_idx] += w * pw
                d_acc[m_idx] += w * vw
                w_acc[m_idx] += w
            for m_idx in range(M):
                if w_acc[m_idx] > 0:
                    p_m = p_acc[m_idx] / w_acc[m_idx]
                    d_m = d_acc[m_idx]
                    d_m /= np.linalg.norm(d_m) + 1e-12
                    if d_m[2] < 0.0:
                        d_m = -d_m
                else:
                    p_m = np.zeros(3, dtype=np.float64)
                    d_m = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                lms_p.append(p_m)
                lms_d.append(d_m)

    # Precompute sequential odometry factor info matrices
    odom_factors = []
    for i in range(N - 1):
        Z_ij, ds, dth = odom_rel[i]
        scale_t = np.sqrt(max(ds, 0.05) + 0.5 * dth)
        # Observability-aware rotation inflation:
        # Roll/Pitch are directly constrained by trunk geotropism + ground normal -> allow sharp-turn relaxation.
        # Yaw is unobservable from gravity/ground -> keep conservative LIO gyro prior to prevent sharp-turn yaw drift!
        scale_rp = np.sqrt(max(ds, 0.05) + cfg.turn_rot_beta * dth + cfg.turn_rot_gamma * dth * dth)
        scale_yaw = np.sqrt(max(ds, 0.05) + 0.5 * dth)
        s_xy = cfg.odom_sigma_xy_m * scale_t
        s_z = cfg.odom_sigma_z_m * scale_t
        s_rp = np.radians(cfg.odom_sigma_rp_deg) * scale_rp
        s_yaw = np.radians(cfg.odom_sigma_yaw_deg) * scale_yaw
        sigmas = np.array([s_xy, s_xy, s_z, s_rp, s_rp, s_yaw], dtype=np.float64)
        Omega = np.diag(1.0 / (sigmas * sigmas))
        odom_factors.append((i, i + 1, se3_inv(Z_ij), Omega))

    # Anchor prior info matrix for node 0
    p_sig = cfg.prior_anchor_pos_m
    r_sig = np.radians(cfg.prior_anchor_rot_deg)
    Omega_anchor = np.diag([1.0 / p_sig**2] * 3 + [1.0 / r_sig**2] * 3)

    # Trunk & prior scalar info weights
    inv_var_perp = 1.0 / (cfg.trunk_sigma_perp_m ** 2)
    inv_var_ax = 1.0 / (cfg.trunk_sigma_axial_m ** 2)
    inv_var_dir = 1.0 / (np.radians(cfg.trunk_sigma_dir_deg) ** 2)
    inv_var_vert = 1.0 / (np.radians(cfg.vert_prior_sigma_deg) ** 2)
    inv_var_gnd = 1.0 / (np.radians(cfg.ground_sigma_deg) ** 2)
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    use_ground = (ground_obs or []) if cfg.enable_ground_normal else []

    def evaluate_cost(cur_poses, cur_p, cur_d):
        total = 0.0
        # 1. Anchor prior
        e0 = se3_log(anchor_pose_inv @ cur_poses[0])
        total += 0.5 * float(e0 @ Omega_anchor @ e0)

        # 2. Sequential odometry
        for i, j, Z_inv, Omega in odom_factors:
            e = se3_log(Z_inv @ se3_inv(cur_poses[i]) @ cur_poses[j])
            total += 0.5 * float(e @ Omega @ e)

        # 3. Trunk observations
        if M > 0:
            B_list = [s2_tangent_basis(cur_d[m_idx]) for m_idx in range(M)]
            for o in use_obs:
                k = o["kf_idx"]
                m_idx = o["lm_idx"]
                w_obs = float(o.get("weight", 1.0))
                R_k, t_k = cur_poses[k][:3, :3], cur_poses[k][:3, 3]
                d_m = cur_d[m_idx]
                B_m = B_list[m_idx]

                # Position residual (anisotropic cylinder)
                dp = R_k @ o["p_imu"] + t_k - cur_p[m_idx]
                ax = float(np.dot(d_m, dp))
                dp_perp = dp - ax * d_m
                sq_pos = w_obs * (inv_var_perp * float(np.dot(dp_perp, dp_perp)) + inv_var_ax * ax * ax)
                c_pos, _ = robust_weight_and_cost(sq_pos, loss=cfg.trunk_obs_loss, delta=cfg.trunk_obs_huber_delta)
                total += c_pos

                # Direction residual on S^2 tangent plane
                v_w = R_k @ o["v_imu"]
                if float(np.dot(v_w, d_m)) < 0.0:
                    v_w = -v_w
                r_dir = B_m.T @ v_w
                sq_dir = w_obs * inv_var_dir * float(np.dot(r_dir, r_dir))
                c_dir, _ = robust_weight_and_cost(sq_dir, loss=cfg.trunk_obs_loss, delta=cfg.trunk_obs_huber_delta)
                total += c_dir

            # 4. Forest verticality prior on landmarks d_m
            if cfg.enable_verticality_prior:
                for m_idx in range(M):
                    if lm_obs_counts.get(m_idx, 0) < cfg.vert_min_hits_in_win:
                        continue
                    r_v = B_list[m_idx].T @ ez
                    sq_v = inv_var_vert * float(np.dot(r_v, r_v))
                    c_v, _ = robust_weight_and_cost(sq_v, loss=cfg.vert_prior_loss, delta=cfg.vert_prior_delta)
                    total += c_v

        # 5. Ground plane normal factors
        for g in use_ground:
            k = g["kf_idx"]
            w_g = float(g.get("weight", 1.0))
            n_w = cur_poses[k][:3, :3] @ g["n_body"]
            r_g = n_w[:2]
            sq_g = w_g * inv_var_gnd * float(np.dot(r_g, r_g))
            c_g, _ = robust_weight_and_cost(sq_g, loss=cfg.ground_loss, delta=cfg.ground_delta)
            total += c_g

        return total

    dim_poses = 6 * N
    dim_total = dim_poses + 5 * M
    init_cost = evaluate_cost(poses, lms_p, lms_d)
    cur_cost = init_cost
    lam = float(cfg.init_lambda)
    converged = False
    iters_done = 0

    def add_block(rows_l, cols_l, vals_l, r_off, c_off, mat):
        rr, cc = _GRID_CACHE[mat.shape]
        rows_l.append(rr + r_off)
        cols_l.append(cc + c_off)
        vals_l.append(mat.ravel())

    for it in range(cfg.max_iters):
        iters_done = it + 1
        rows, cols, vals = [], [], []
        b = np.zeros(dim_total, dtype=np.float64)

        # 1. Anchor prior on pose 0
        e0 = se3_log(anchor_pose_inv @ poses[0])
        J0 = se3_right_jac_inv(e0)
        add_block(rows, cols, vals, 0, 0, J0.T @ Omega_anchor @ J0)
        b[0:6] += J0.T @ Omega_anchor @ e0

        # 2. Sequential odometry factors
        for i, j, Z_inv, Omega in odom_factors:
            T_ij = se3_inv(poses[i]) @ poses[j]
            e = se3_log(Z_inv @ T_ij)
            Jr_inv = se3_right_jac_inv(e)
            Jj = Jr_inv
            Ji = -Jr_inv @ se3_adjoint(se3_inv(T_ij))

            bi_off, bj_off = 6 * i, 6 * j
            add_block(rows, cols, vals, bi_off, bi_off, Ji.T @ Omega @ Ji)
            add_block(rows, cols, vals, bj_off, bj_off, Jj.T @ Omega @ Jj)
            Hij = Ji.T @ Omega @ Jj
            add_block(rows, cols, vals, bi_off, bj_off, Hij)
            add_block(rows, cols, vals, bj_off, bi_off, Hij.T)
            b[bi_off : bi_off + 6] += Ji.T @ Omega @ e
            b[bj_off : bj_off + 6] += Jj.T @ Omega @ e

        # 3 & 4. Trunk landmark observation factors + Verticality prior
        if M > 0:
            B_list = [s2_tangent_basis(lms_d[m_idx]) for m_idx in range(M)]
            Omega_pos_list = [
                inv_var_perp * (np.eye(3) - np.outer(lms_d[m_idx], lms_d[m_idx]))
                + inv_var_ax * np.outer(lms_d[m_idx], lms_d[m_idx])
                for m_idx in range(M)
            ]

            for o in use_obs:
                k = o["kf_idx"]
                m_idx = o["lm_idx"]
                w_obs = float(o.get("weight", 1.0))
                R_k, t_k = poses[k][:3, :3], poses[k][:3, 3]
                d_m = lms_d[m_idx]
                B_m = B_list[m_idx]
                p_off = 6 * k
                lm_p_off = dim_poses + 5 * m_idx
                lm_a_off = lm_p_off + 3

                # 3a. Anisotropic cylinder position factor
                p_imu = o["p_imu"]
                dp = R_k @ p_imu + t_k - lms_p[m_idx]
                Om_p = w_obs * Omega_pos_list[m_idx]
                sq_pos = float(dp @ Om_p @ dp)
                _, w_rob = robust_weight_and_cost(sq_pos, loss=cfg.trunk_obs_loss, delta=cfg.trunk_obs_huber_delta)
                Wp = w_rob * Om_p

                Jk_p = np.zeros((3, 6), dtype=np.float64)
                Jk_p[:, :3] = R_k
                Jk_p[:, 3:] = -R_k @ skew(p_imu)
                # Jm_p = -I_3
                add_block(rows, cols, vals, p_off, p_off, Jk_p.T @ Wp @ Jk_p)
                add_block(rows, cols, vals, lm_p_off, lm_p_off, Wp)
                Hkm = -Jk_p.T @ Wp
                add_block(rows, cols, vals, p_off, lm_p_off, Hkm)
                add_block(rows, cols, vals, lm_p_off, p_off, Hkm.T)
                b[p_off : p_off + 6] += Jk_p.T @ Wp @ dp
                b[lm_p_off : lm_p_off + 3] += -Wp @ dp

                # 3b. Axis orientation factor on S^2 tangent plane
                v_imu = o["v_imu"]
                v_w = R_k @ v_imu
                sign_v = 1.0
                if float(np.dot(v_w, d_m)) < 0.0:
                    v_w = -v_w
                    sign_v = -1.0
                r_dir = B_m.T @ v_w
                w_d0 = w_obs * inv_var_dir
                sq_dir = w_d0 * float(np.dot(r_dir, r_dir))
                _, w_rob_d = robust_weight_and_cost(sq_dir, loss=cfg.trunk_obs_loss, delta=cfg.trunk_obs_huber_delta)
                wd = w_rob_d * w_d0

                # J_phi = -B_m^T R_k [sign_v * v_imu]_x (2x3)
                J_phi = -B_m.T @ (R_k @ skew(sign_v * v_imu))
                # J_alpha = -(d_m^T v_w) I_2 (2x2)
                c_dot = float(np.dot(d_m, v_w))
                J_alp = -c_dot * np.eye(2, dtype=np.float64)

                rot_off = p_off + 3
                add_block(rows, cols, vals, rot_off, rot_off, wd * (J_phi.T @ J_phi))
                add_block(rows, cols, vals, lm_a_off, lm_a_off, wd * (J_alp.T @ J_alp))
                Hra = wd * (J_phi.T @ J_alp)
                add_block(rows, cols, vals, rot_off, lm_a_off, Hra)
                add_block(rows, cols, vals, lm_a_off, rot_off, Hra.T)
                b[rot_off : rot_off + 3] += wd * (J_phi.T @ r_dir)
                b[lm_a_off : lm_a_off + 2] += wd * (J_alp.T @ r_dir)

            # 4. Forest verticality prior on landmark axes d_m
            if cfg.enable_verticality_prior:
                for m_idx in range(M):
                    if lm_obs_counts.get(m_idx, 0) < cfg.vert_min_hits_in_win:
                        continue
                    d_m = lms_d[m_idx]
                    B_m = B_list[m_idx]
                    r_v = B_m.T @ ez
                    sq_v = inv_var_vert * float(np.dot(r_v, r_v))
                    _, w_rob_v = robust_weight_and_cost(sq_v, loss=cfg.vert_prior_loss, delta=cfg.vert_prior_delta)
                    wv = w_rob_v * inv_var_vert
                    c_ez = float(np.dot(d_m, ez))
                    J_v = -c_ez * np.eye(2, dtype=np.float64)
                    lm_a_off = dim_poses + 5 * m_idx + 3
                    add_block(rows, cols, vals, lm_a_off, lm_a_off, wv * (J_v.T @ J_v))
                    b[lm_a_off : lm_a_off + 2] += wv * (J_v.T @ r_v)

        # 5. Ground plane normal factors
        for g in use_ground:
            k = g["kf_idx"]
            w_g0 = float(g.get("weight", 1.0)) * inv_var_gnd
            R_k = poses[k][:3, :3]
            n_b = g["n_body"]
            n_w = R_k @ n_b
            r_g = n_w[:2]
            sq_g = w_g0 * float(np.dot(r_g, r_g))
            _, w_rob_g = robust_weight_and_cost(sq_g, loss=cfg.ground_loss, delta=cfg.ground_delta)
            wg = w_rob_g * w_g0
            Jg = -(R_k @ skew(n_b))[:2, :]  # 2x3
            rot_off = 6 * k + 3
            add_block(rows, cols, vals, rot_off, rot_off, wg * (Jg.T @ Jg))
            b[rot_off : rot_off + 3] += wg * (Jg.T @ r_g)

        H = sparse.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(dim_total, dim_total),
        ).tocsc()
        diag_H = H.diagonal()
        damp = sparse.diags(lam * np.maximum(diag_H, 1e-3), format="csc")
        dx = spsolve(H + damp, -b)
        step_norm = float(np.linalg.norm(dx))

        cand_poses = [poses[k] @ se3_exp(dx[6 * k : 6 * k + 6]) for k in range(N)]
        cand_p = []
        cand_d = []
        if M > 0:
            B_list_now = [s2_tangent_basis(lms_d[m_idx]) for m_idx in range(M)]
            for m_idx in range(M):
                off = dim_poses + 5 * m_idx
                cand_p.append(lms_p[m_idx] + dx[off : off + 3])
                cand_d.append(s2_boxplus(lms_d[m_idx], B_list_now[m_idx], dx[off + 3 : off + 5]))

        cand_cost = evaluate_cost(cand_poses, cand_p, cand_d)
        if cand_cost < cur_cost:
            rel_imp = (cur_cost - cand_cost) / max(cur_cost, 1e-9)
            poses, lms_p, lms_d = cand_poses, cand_p, cand_d
            cur_cost = cand_cost
            lam = max(lam * 0.35, 1e-6)
            if step_norm < cfg.tol_step or rel_imp < cfg.tol_rel_cost:
                converged = True
                break
        else:
            lam = min(lam * 5.0, 1e6)
            if lam >= 1e6:
                break

    solve_ms = (time.perf_counter() - t0) * 1000.0
    opt_lms = [{"p0": lms_p[m_idx], "d": lms_d[m_idx]} for m_idx in range(M)]
    return poses, opt_lms, {
        "converged": bool(converged),
        "iters": int(iters_done),
        "n_kfs": N,
        "n_lms": M,
        "n_obs": len(use_obs),
        "n_gnd": len(use_ground),
        "init_cost": round(float(init_cost), 3),
        "final_cost": round(float(cur_cost), 3),
        "solve_ms": round(float(solve_ms), 2),
    }


# ==========================================
# 5. Strictly Causal Sliding-Window Open-Loop Runner
# ==========================================
def _extract_window_observations(keyframes, k_start, k_end, cfg: OpenLoopSemanticConfig):
    """Collect valid trunk observations inside [k_start, k_end] with dense local landmark IDs."""
    raw_by_lm = {}
    for local_k, kf_idx in enumerate(range(k_start, k_end + 1)):
        for o in keyframes[kf_idx].get("observations", []):
            n_lid = int(o.get("n_lidar", 0))
            lin = float(o.get("linearity_obs", 1.0))
            if n_lid < cfg.trunk_min_lidar_pts or lin < cfg.trunk_min_linearity:
                continue
            lid = int(o.get("landmark_id", o.get("raw_track_id", -1)))
            if lid < 0:
                continue
            p_imu = np.asarray(o["p0_dbh_imu"], dtype=np.float64)
            v_imu = np.asarray(o["v_imu"], dtype=np.float64)
            vn = float(np.linalg.norm(v_imu))
            if vn < 1e-6 or not (np.all(np.isfinite(p_imu)) and np.all(np.isfinite(v_imu))):
                continue
            v_imu = v_imu / vn
            # Quality weight: reward high linearity & dense LiDAR circle observations
            q_lin = float(np.clip((lin - 0.55) / 0.40, 0.25, 1.25))
            q_pts = float(np.clip(np.sqrt(n_lid / 600.0), 0.35, 1.40))
            q_src = 1.15 if o.get("diam_source") == "lidar_circle" else 0.75
            weight = float(np.clip(q_lin * q_pts * q_src, 0.25, 1.8))
            raw_by_lm.setdefault(lid, []).append(
                {
                    "kf_idx": local_k,
                    "orig_lid": lid,
                    "p_imu": p_imu,
                    "v_imu": v_imu,
                    "weight": weight,
                }
            )

    obs_list = []
    lm_id_map = {}
    for lid, items in sorted(raw_by_lm.items()):
        if len(items) < cfg.trunk_min_obs_in_win:
            continue
        # Local track-consistency gate (using raw local LIO poses inside this 35m window):
        # Within a single 10m pass, LIO drift is <5cm; any track jumping >25cm or bimodal (>16cm std)
        # is a twin-stem / mis-association and must NOT pull pose optimization!
        pts_w = []
        for it in items:
            kf_raw = keyframes[k_start + it["kf_idx"]]
            T_raw = np.asarray(kf_raw["T_w_imu"], dtype=np.float64)
            pts_w.append(T_raw[:3, :3] @ it["p_imu"] + T_raw[:3, 3])
        pts_w = np.asarray(pts_w, dtype=np.float64)
        med_xy = np.median(pts_w[:, :2], axis=0)
        devs = np.linalg.norm(pts_w[:, :2] - med_xy, axis=1)
        keep_mask = devs <= float(cfg.trunk_max_obs_dev_m)
        kept_items = [it for it, ok in zip(items, keep_mask) if ok]
        if len(kept_items) < cfg.trunk_min_obs_in_win:
            continue
        kept_xy = pts_w[keep_mask, :2]
        std_xy = float(np.linalg.norm(np.std(kept_xy, axis=0)))
        if std_xy > float(cfg.trunk_max_track_std_m):
            continue

        local_m = len(lm_id_map)
        lm_id_map[lid] = local_m
        for it in kept_items:
            obs_list.append(
                {
                    "kf_idx": it["kf_idx"],
                    "lm_idx": local_m,
                    "p_imu": it["p_imu"],
                    "v_imu": it["v_imu"],
                    "weight": it["weight"],
                }
            )
    return obs_list, lm_id_map


def run_causal_sliding_window_openloop(keyframes, ground_normals_by_kf=None, cfg: OpenLoopSemanticConfig = None):
    """Run strictly causal (streaming) sliding-window open-loop semantic optimization.

    At each step k (0 .. K-1):
      - Propagates pose k from pose k-1 via raw LIO odometry Z_{k-1,k}.
      - Every `cfg.optimize_stride_m` meters of travel, solves the local sliding window
        covering the last `cfg.window_travel_m` meters (strictly frames <= k, ZERO future
        information, ZERO loop closure!), anchoring the window's oldest frame to its
        previously smoothed estimate.
      - Records both:
          * `causal_realtime_poses[k]`: the exact pose output AT time k before seeing k+1
            (strict real-time odometry evaluation!)
          * `smoothed_poses[k]`: the final fixed-lag smoothed pose after the sliding window
            passes frame k (for map building!)

    Returns:
        dict with `causal_realtime_poses`, `smoothed_poses`, `stats`.
    """
    if cfg is None:
        cfg = OpenLoopSemanticConfig()

    K = len(keyframes)
    raw_poses = [np.asarray(kf["T_w_imu"], dtype=np.float64) for kf in keyframes]
    travels = [float(kf["travel_m"]) for kf in keyframes]

    # Precompute raw LIO relative odometry Z_{k-1, k}
    odom_rel_all = []
    for k in range(K - 1):
        Z_ij = se3_inv(raw_poses[k]) @ raw_poses[k + 1]
        ds = float(np.linalg.norm(Z_ij[:3, 3]))
        dth = float(np.linalg.norm(so3_log(Z_ij[:3, :3])))
        odom_rel_all.append((Z_ij, ds, dth))

    smoothed = [raw_poses[0].copy()]
    realtime_poses = [raw_poses[0].copy()]
    last_opt_travel = travels[0]
    solve_times_ms = []
    n_solves = 0
    total_lms_seen = 0
    lm_cache = {}
    win_cfg = OpenLoopSemanticConfig(**{**cfg.__dict__, "max_iters": cfg.incremental_max_iters})

    for k in range(1, K):
        # 1. Propagate new keyframe k forward using raw LIO relative step from current smoothed[k-1]
        Z_prev = odom_rel_all[k - 1][0]
        smoothed.append(smoothed[k - 1] @ Z_prev)

        # 2. Trigger causal sliding-window solve every optimize_stride_m (and on final frame)
        should_opt = (
            k >= cfg.min_window_kfs
            and ((travels[k] - last_opt_travel) >= cfg.optimize_stride_m or k == K - 1)
        )
        if should_opt:
            # Find window start covering last window_travel_m meters (capped at max_window_kfs)
            k_start = k
            while k_start > 0 and (travels[k] - travels[k_start]) < cfg.window_travel_m:
                k_start -= 1
            k_start = max(k_start, k - cfg.max_window_kfs + 1)

            win_init = smoothed[k_start : k + 1]
            win_odom = odom_rel_all[k_start:k]
            win_obs, lm_map = _extract_window_observations(keyframes, k_start, k, cfg)

            win_gnd = []
            if ground_normals_by_kf is not None:
                for local_idx, gk in enumerate(range(k_start, k + 1)):
                    g = ground_normals_by_kf.get(gk)
                    if g is not None:
                        win_gnd.append({"kf_idx": local_idx, "n_body": g["n_body"], "weight": g.get("weight", 1.0)})

            if len(win_obs) > 0 or len(win_gnd) > 0:
                opt_win, opt_lms, st = solve_semantic_window(
                    init_poses=win_init,
                    odom_rel=win_odom,
                    obs_list=win_obs,
                    lm_init=None,
                    ground_obs=win_gnd,
                    anchor_pose=smoothed[k_start],
                    cfg=win_cfg,
                )
                smoothed[k_start : k + 1] = opt_win
                for orig_lid, local_m in lm_map.items():
                    if local_m < len(opt_lms):
                        lm_cache[orig_lid] = opt_lms[local_m]
                solve_times_ms.append(st["solve_ms"])
                n_solves += 1
                total_lms_seen += len(lm_map)
                last_opt_travel = travels[k]

        # Record the STRICT real-time causal pose at frame k (zero future frames seen!)
        realtime_poses.append(smoothed[k].copy())

    return {
        "causal_realtime_poses": realtime_poses,
        "smoothed_poses": smoothed,
        "stats": {
            "n_keyframes": K,
            "n_window_solves": n_solves,
            "mean_solve_ms": round(float(np.mean(solve_times_ms)), 2) if solve_times_ms else 0.0,
            "max_solve_ms": round(float(np.max(solve_times_ms)), 2) if solve_times_ms else 0.0,
            "total_solve_s": round(float(np.sum(solve_times_ms) / 1000.0), 3),
        },
    }


def run_batch_openloop_semantic_ba(keyframes, ground_normals_by_kf=None, cfg: OpenLoopSemanticConfig = None):
    """Run full-trajectory open-loop semantic BA (still ZERO loop closure — only sequential odom + local landmarks)."""
    if cfg is None:
        cfg = OpenLoopSemanticConfig()
    K = len(keyframes)
    raw_poses = [np.asarray(kf["T_w_imu"], dtype=np.float64) for kf in keyframes]
    odom_rel = []
    for k in range(K - 1):
        Z_ij = se3_inv(raw_poses[k]) @ raw_poses[k + 1]
        ds = float(np.linalg.norm(Z_ij[:3, 3]))
        dth = float(np.linalg.norm(so3_log(Z_ij[:3, :3])))
        odom_rel.append((Z_ij, ds, dth))

    obs_list, _ = _extract_window_observations(keyframes, 0, K - 1, cfg)
    gnd_list = []
    if ground_normals_by_kf is not None:
        for gk, g in ground_normals_by_kf.items():
            if 0 <= gk < K:
                gnd_list.append({"kf_idx": gk, "n_body": g["n_body"], "weight": g.get("weight", 1.0)})

    opt_poses, opt_lms, stats = solve_semantic_window(
        init_poses=raw_poses,
        odom_rel=odom_rel,
        obs_list=obs_list,
        lm_init=None,
        ground_obs=gnd_list,
        anchor_pose=raw_poses[0],
        cfg=cfg,
    )
    return {"poses": opt_poses, "landmarks": opt_lms, "stats": stats}
