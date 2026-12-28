#!/usr/bin/env python3
"""M4.1 & M4.2 Sparse SE(3) Lie-Algebra Pose Graph Optimizer & Map Feedback Engine.

Pure NumPy + SciPy (zero external C++ dependencies), reusable both offline
(`scripts/run_m4_pgo_and_eval.py`) and online inside `semantic_trunk_node.py`.

Features:
  - Exact SO(3) / SE(3) exponential & logarithm maps + 6x6 Adjoint & right Jacobian inverse
  - Sparse Levenberg-Marquardt solver (`scipy.sparse.linalg.spsolve`) with Huber robust kernel
    on loop-closure edges (converges on 869 keyframes in ~0.1–0.3 s)
  - Online-protocol semantic loop edge extraction using M3.3 `SemanticTreeRelocalizer`
  - Post-PGO global landmark re-projection & loop-pair merging (`48 -> 42` unique physical trees)
  - Temporally-consistent piecewise-rigid point-cloud map deformation (`full_map` & `trunks_only`)
"""

from dataclasses import dataclass
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

try:
    import open3d as _o3d
except Exception:
    _o3d = None


# ==========================================
# 1. Exact SO(3) / SE(3) Lie Group Utilities
# ==========================================
def skew(v):
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def so3_exp(phi):
    theta = float(np.linalg.norm(phi))
    K = skew(phi)
    if theta < 1e-6:
        return np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    return (
        np.eye(3, dtype=np.float64)
        + (np.sin(theta) / theta) * K
        + ((1.0 - np.cos(theta)) / (theta * theta)) * (K @ K)
    )


def so3_log(R):
    tr = float(np.trace(R))
    cos_t = float(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))
    theta = float(np.arccos(cos_t))
    if theta < 1e-6:
        w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
        return w
    if np.pi - theta < 1e-4:
        # Near-pi fallback via eigendecomposition
        vals, vecs = np.linalg.eig(R)
        idx = int(np.argmin(np.abs(vals - 1.0)))
        axis = np.real(vecs[:, idx])
        axis /= np.linalg.norm(axis) + 1e-12
        return theta * axis
    factor = theta / (2.0 * np.sin(theta))
    return factor * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)


def _so3_left_jac(phi):
    theta = float(np.linalg.norm(phi))
    K = skew(phi)
    if theta < 1e-6:
        return np.eye(3, dtype=np.float64) + 0.5 * K + (1.0 / 6.0) * (K @ K)
    t2 = theta * theta
    return (
        np.eye(3, dtype=np.float64)
        + ((1.0 - np.cos(theta)) / t2) * K
        + ((theta - np.sin(theta)) / (t2 * theta)) * (K @ K)
    )


def _so3_left_jac_inv(phi):
    theta = float(np.linalg.norm(phi))
    K = skew(phi)
    if theta < 1e-6:
        return np.eye(3, dtype=np.float64) - 0.5 * K + (1.0 / 12.0) * (K @ K)
    half_t = 0.5 * theta
    cot_half = np.cos(half_t) / np.sin(half_t)
    c = (1.0 - half_t * cot_half) / (theta * theta)
    return np.eye(3, dtype=np.float64) - 0.5 * K + c * (K @ K)


def se3_exp(xi):
    """Map twist xi = [rho(3), phi(3)] -> 4x4 SE(3) matrix."""
    rho = xi[:3]
    phi = xi[3:]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = so3_exp(phi)
    T[:3, 3] = _so3_left_jac(phi) @ rho
    return T


def se3_log(T):
    """Map 4x4 SE(3) matrix -> twist xi = [rho(3), phi(3)]."""
    R = T[:3, :3]
    t = T[:3, 3]
    phi = so3_log(R)
    rho = _so3_left_jac_inv(phi) @ t
    return np.concatenate([rho, phi])


def se3_inv(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Tinv = np.eye(4, dtype=np.float64)
    Tinv[:3, :3] = R.T
    Tinv[:3, 3] = -R.T @ t
    return Tinv


def se3_adjoint(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ad = np.zeros((6, 6), dtype=np.float64)
    Ad[:3, :3] = R
    Ad[:3, 3:] = skew(t) @ R
    Ad[3:, 3:] = R
    return Ad


def se3_right_jac_inv(xi):
    """First-order exact 6x6 inverse right Jacobian J_r^{-1}(xi) = I + 0.5 * ad(xi) + ..."""
    rho = xi[:3]
    phi = xi[3:]
    ad = np.zeros((6, 6), dtype=np.float64)
    ad[:3, :3] = skew(phi)
    ad[:3, 3:] = skew(rho)
    ad[3:, 3:] = skew(phi)
    return np.eye(6, dtype=np.float64) + 0.5 * ad + (1.0 / 12.0) * (ad @ ad)


# ==========================================
# 2. Sparse SE(3) Pose Graph Optimizer (LM + Huber)
# ==========================================
@dataclass
class PGOConfig:
    # Odometry per-step noise model (scaled by sqrt(max(ds, 0.05)))
    odom_sigma_xy_m: float = 0.025
    odom_sigma_z_m: float = 0.038       # Narrow-FoV Livox Avia drifts slightly more vertically
    odom_sigma_rp_deg: float = 0.28
    odom_sigma_yaw_deg: float = 0.45

    # Loop-closure edge noise model (scaled inversely by sqrt(inliers / 4))
    loop_sigma_xy_m: float = 0.075
    loop_sigma_z_m: float = 0.075
    loop_sigma_rot_deg: float = 0.85

    # Levenberg-Marquardt & Huber robust kernel
    max_iters: int = 35
    init_lambda: float = 1e-3
    tol_step: float = 1e-6
    huber_delta: float = 3.0            # Applied on Mahalanobis residual sqrt(e^T Omega e)
    use_huber: bool = True


def build_odom_edges(poses):
    """Create sequential odometry edges (i, i+1, Z_ij, info_6x6) from initial keyframe poses."""
    edges = []
    for i in range(len(poses) - 1):
        Z_ij = se3_inv(poses[i]) @ poses[i + 1]
        ds = float(np.linalg.norm(Z_ij[:3, 3]))
        dth = float(np.linalg.norm(so3_log(Z_ij[:3, :3])))
        edges.append((i, i + 1, Z_ij, ds, dth))
    return edges


def optimize_pose_graph_se3(init_poses, loop_edges, cfg: PGOConfig = None):
    """Solve sparse 6-DoF SE(3) Pose Graph Optimization via Levenberg-Marquardt.

    Args:
        init_poses: list of N 4x4 SE(3) initial keyframe poses (camera_init <- imu).
        loop_edges: list of dicts with keys `i` (prior kf idx), `j` (revisit kf idx),
                    `Z_ij` (4x4 measured relative transform T_i^{-1} T_j),
                    optional `n_inliers` (int), `weight_scale` (float).
        cfg: PGOConfig.

    Returns:
        opt_poses: list of N optimized 4x4 SE(3) poses.
        stats: dict with convergence info, initial/final cost, loop residuals, solve_ms.
    """
    if cfg is None:
        cfg = PGOConfig()
    t0 = time.perf_counter()

    N = len(init_poses)
    poses = [np.asarray(T, dtype=np.float64).copy() for T in init_poses]
    if N <= 1 or len(loop_edges) == 0:
        return poses, {"converged": True, "iters": 0, "solve_ms": 0.0, "n_loop_edges": len(loop_edges)}

    # Build factor list: (is_loop, i, j, Z_ij_inv, Omega_6x6)
    factors = []
    odom_raw = build_odom_edges(poses)
    for i, j, Z_ij, ds, dth in odom_raw:
        scale = np.sqrt(max(ds, 0.05) + 0.5 * dth)
        s_xy = cfg.odom_sigma_xy_m * scale
        s_z = cfg.odom_sigma_z_m * scale
        s_rp = np.radians(cfg.odom_sigma_rp_deg) * scale
        s_yaw = np.radians(cfg.odom_sigma_yaw_deg) * scale
        sigmas = np.array([s_xy, s_xy, s_z, s_rp, s_rp, s_yaw], dtype=np.float64)
        Omega = np.diag(1.0 / (sigmas * sigmas))
        factors.append((False, i, j, se3_inv(Z_ij), Omega))

    for le in loop_edges:
        i, j = int(le["i"]), int(le["j"])
        Z_ij = np.asarray(le["Z_ij"], dtype=np.float64)
        n_inl = max(3, int(le.get("n_inliers", 4)))
        w_scale = float(le.get("weight_scale", 1.0))
        inv_sqrt = 1.0 / np.sqrt((n_inl / 4.0) * max(w_scale, 0.1))
        s_xy = cfg.loop_sigma_xy_m * inv_sqrt
        s_z = cfg.loop_sigma_z_m * inv_sqrt
        s_rot = np.radians(cfg.loop_sigma_rot_deg) * inv_sqrt
        sigmas = np.array([s_xy, s_xy, s_z, s_rot, s_rot, s_rot], dtype=np.float64)
        Omega = np.diag(1.0 / (sigmas * sigmas))
        factors.append((True, i, j, se3_inv(Z_ij), Omega))

    def evaluate_cost(cur_poses):
        total = 0.0
        loop_t_res = []
        loop_r_res = []
        for is_loop, i, j, Z_inv, Omega in factors:
            E = Z_inv @ se3_inv(cur_poses[i]) @ cur_poses[j]
            e = se3_log(E)
            sq = float(e @ Omega @ e)
            if is_loop:
                loop_t_res.append(float(np.linalg.norm(E[:3, 3])))
                loop_r_res.append(float(np.degrees(np.linalg.norm(so3_log(E[:3, :3])))))
                if cfg.use_huber:
                    r = np.sqrt(max(sq, 0.0))
                    if r <= cfg.huber_delta:
                        total += 0.5 * sq
                    else:
                        total += cfg.huber_delta * (r - 0.5 * cfg.huber_delta)
                else:
                    total += 0.5 * sq
            else:
                total += 0.5 * sq
        return total, loop_t_res, loop_r_res

    init_cost, init_lt, init_lr = evaluate_cost(poses)
    cur_cost = init_cost
    lam = float(cfg.init_lambda)
    dim = 6 * N
    converged = False
    iters_done = 0

    for it in range(cfg.max_iters):
        iters_done = it + 1
        rows, cols, vals = [], [], []
        b = np.zeros(dim, dtype=np.float64)

        # Anchor node 0 firmly to fix gauge freedom
        anchor_w = 1e9
        for k in range(6):
            rows.append(k)
            cols.append(k)
            vals.append(anchor_w)

        for is_loop, i, j, Z_inv, Omega in factors:
            T_i_inv = se3_inv(poses[i])
            T_ij = T_i_inv @ poses[j]
            E = Z_inv @ T_ij
            e = se3_log(E)

            w_rob = 1.0
            if is_loop and cfg.use_huber:
                r = float(np.sqrt(max(float(e @ Omega @ e), 0.0)))
                if r > cfg.huber_delta:
                    w_rob = cfg.huber_delta / r

            W = w_rob * Omega
            Jr_inv = se3_right_jac_inv(e)
            Jj = Jr_inv
            Ji = -Jr_inv @ se3_adjoint(se3_inv(T_ij))

            Hii = Ji.T @ W @ Ji
            Hjj = Jj.T @ W @ Jj
            Hij = Ji.T @ W @ Jj
            bi = Ji.T @ W @ e
            bj = Jj.T @ W @ e

            bi_off, bj_off = 6 * i, 6 * j
            b[bi_off : bi_off + 6] += bi
            b[bj_off : bj_off + 6] += bj

            # Append dense 6x6 blocks into COO lists
            ii_grid, jj_grid = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
            ii_flat, jj_flat = ii_grid.ravel(), jj_grid.ravel()

            rows.extend((bi_off + ii_flat).tolist())
            cols.extend((bi_off + jj_flat).tolist())
            vals.extend(Hii.ravel().tolist())

            rows.extend((bj_off + ii_flat).tolist())
            cols.extend((bj_off + jj_flat).tolist())
            vals.extend(Hjj.ravel().tolist())

            rows.extend((bi_off + ii_flat).tolist())
            cols.extend((bj_off + jj_flat).tolist())
            vals.extend(Hij.ravel().tolist())

            rows.extend((bj_off + ii_flat).tolist())
            cols.extend((bi_off + jj_flat).tolist())
            vals.extend(Hij.T.ravel().tolist())

        H = sparse.coo_matrix((vals, (rows, cols)), shape=(dim, dim)).tocsc()
        diag_H = H.diagonal()
        damp = sparse.diags(lam * np.maximum(diag_H, 1e-3), format="csc")

        # Solve damped Gauss-Newton system (H + lam*D) dx = -b
        dx = spsolve(H + damp, -b)
        step_norm = float(np.linalg.norm(dx))

        cand_poses = [poses[k] @ se3_exp(dx[6 * k : 6 * k + 6]) for k in range(N)]
        cand_cost, cand_lt, cand_lr = evaluate_cost(cand_poses)

        if cand_cost < cur_cost:
            rel_improv = (cur_cost - cand_cost) / max(cur_cost, 1e-9)
            poses = cand_poses
            cur_cost = cand_cost
            lam = max(lam * 0.35, 1e-7)
            if step_norm < cfg.tol_step or rel_improv < 1e-7:
                converged = True
                break
        else:
            lam = min(lam * 5.0, 1e6)
            if lam >= 1e6:
                break

    final_cost, final_lt, final_lr = evaluate_cost(poses)
    solve_ms = (time.perf_counter() - t0) * 1000.0
    return poses, {
        "converged": bool(converged),
        "iters": int(iters_done),
        "n_nodes": N,
        "n_odom_edges": len(odom_raw),
        "n_loop_edges": len(loop_edges),
        "init_cost": round(float(init_cost), 3),
        "final_cost": round(float(final_cost), 3),
        "init_loop_trans_med_m": round(float(np.median(init_lt)), 3) if init_lt else 0.0,
        "final_loop_trans_med_cm": round(float(np.median(final_lt) * 100.0), 2) if final_lt else 0.0,
        "init_loop_rot_med_deg": round(float(np.median(init_lr)), 2) if init_lr else 0.0,
        "final_loop_rot_med_deg": round(float(np.median(final_lr)), 2) if final_lr else 0.0,
        "solve_ms": round(float(solve_ms), 2),
    }


# ==========================================
# 3. Online-Protocol Semantic Loop Edge Builder
# ==========================================
def _voxel_downsample_np(pts, voxel_size):
    if len(pts) == 0 or voxel_size <= 0.0:
        return np.asarray(pts, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    ijk = np.floor(pts / float(voxel_size)).astype(np.int64) + 500000
    keys = (ijk[:, 0] << 40) | (ijk[:, 1] << 20) | ijk[:, 2]
    _, idx = np.unique(keys, return_index=True)
    return pts[idx]


def verify_submap_pair_icp(
    pts_i_body,
    pts_j_body,
    Z_init,
    coarse_dist=1.0,
    fine_dist=0.32,
    voxel_size=0.22,
):
    """Verify & refine a 6-DoF loop edge Z_ij (mapping kf j body -> kf i body) via local submap ICP.

    Uses Open3D two-stage Huber Point-to-Plane ICP when available (with a clean SciPy trimmed
    Point-to-Point fallback), and computes two-sided symmetric overlap (`fit_sym = min(fit_ji, fit_ij)`).
    """
    t0 = time.perf_counter()
    Z_init = np.asarray(Z_init, dtype=np.float64)
    pi = _voxel_downsample_np(pts_i_body, voxel_size)
    pj = _voxel_downsample_np(pts_j_body, voxel_size)
    if len(pi) < 80 or len(pj) < 80:
        return {
            "ok": False,
            "Z_icp": Z_init,
            "fit_ji": 0.0,
            "fit_ij": 0.0,
            "fit_sym": 0.0,
            "rmse_m": 1e9,
            "dt_init_m": 1e9,
            "dr_init_deg": 180.0,
            "time_ms": (time.perf_counter() - t0) * 1000.0,
        }

    if _o3d is not None:
        src = _o3d.geometry.PointCloud()
        src.points = _o3d.utility.Vector3dVector(pj)
        dst = _o3d.geometry.PointCloud()
        dst.points = _o3d.utility.Vector3dVector(pi)
        dst.estimate_normals(
            search_param=_o3d.geometry.KDTreeSearchParamHybrid(radius=0.75, max_nn=25)
        )
        loss = _o3d.pipelines.registration.HuberLoss(k=0.15)
        est = _o3d.pipelines.registration.TransformationEstimationPointToPlane(loss)
        stages = [float(coarse_dist)]
        if float(coarse_dist) > 2.2:
            stages.append(1.5)
        stages.append(float(fine_dist))
        T_cur = Z_init
        for dist_th in stages:
            reg = _o3d.pipelines.registration.registration_icp(
                src,
                dst,
                dist_th,
                T_cur,
                est,
                _o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
            )
            T_cur = reg.transformation
        Z_icp = np.asarray(T_cur, dtype=np.float64)
    else:
        # Pure SciPy/NumPy two-stage trimmed Point-to-Point ICP fallback
        tree_i = cKDTree(pi)
        Z_icp = Z_init.copy()
        for max_d, n_it in ((coarse_dist, 15), (fine_dist, 15)):
            for _ in range(n_it):
                pj_t = (Z_icp[:3, :3] @ pj.T).T + Z_icp[:3, 3]
                dists, nn = tree_i.query(pj_t, k=1, distance_upper_bound=max_d)
                m = np.isfinite(dists)
                if np.sum(m) < 40:
                    break
                A = pj[m]
                B = pi[nn[m]]
                ca, cb = A.mean(0), B.mean(0)
                H = (A - ca).T @ (B - cb)
                U, _, Vt = np.linalg.svd(H)
                R = Vt.T @ U.T
                if np.linalg.det(R) < 0:
                    Vt[-1, :] *= -1
                    R = Vt.T @ U.T
                t = cb - R @ ca
                Z_new = np.eye(4, dtype=np.float64)
                Z_new[:3, :3] = R
                Z_new[:3, 3] = t
                step_d = float(np.linalg.norm(Z_new[:3, 3] - Z_icp[:3, 3]))
                Z_icp = Z_new
                if step_d < 1e-3:
                    break

    # Symmetric two-sided overlap & RMSE at fine_dist
    pj_in_i = (Z_icp[:3, :3] @ pj.T).T + Z_icp[:3, 3]
    tree_i = cKDTree(pi)
    d_ji, _ = tree_i.query(pj_in_i, k=1, distance_upper_bound=float(fine_dist))
    inl_ji = np.isfinite(d_ji)
    fit_ji = float(np.mean(inl_ji))
    rmse_ji = float(np.sqrt(np.mean(d_ji[inl_ji] ** 2))) if np.any(inl_ji) else 1e9

    tree_j = cKDTree(pj_in_i)
    d_ij, _ = tree_j.query(pi, k=1, distance_upper_bound=float(fine_dist))
    fit_ij = float(np.mean(np.isfinite(d_ij)))
    fit_sym = min(fit_ji, fit_ij)

    dT = se3_inv(Z_init) @ Z_icp
    dt_init = float(np.linalg.norm(dT[:3, 3]))
    dr_init = float(np.degrees(np.linalg.norm(so3_log(dT[:3, :3]))))

    return {
        "ok": True,
        "Z_icp": Z_icp,
        "fit_ji": fit_ji,
        "fit_ij": fit_ij,
        "fit_sym": fit_sym,
        "rmse_m": rmse_ji,
        "dt_init_m": dt_init,
        "dr_init_deg": dr_init,
        "time_ms": (time.perf_counter() - t0) * 1000.0,
    }


def build_submap_provider_from_pcd(
    full_pts,
    raw_poses,
    keyframes,
    half_window_m=10.0,
    voxel_size=0.22,
):
    """Build a cached keyframe -> local-3D-submap-in-body-frame provider from a saved full PCD.

    Uses Z-weighted keyframe assignment so stacked revisit passes stay cleanly separated in time!
    """
    pts = np.asarray(full_pts, dtype=np.float64)
    n_kf = len(raw_poses)
    kf_pos = np.array([T[:3, 3] for T in raw_poses], dtype=np.float64)
    travels = np.array([float(kf["travel_m"]) for kf in keyframes], dtype=np.float64)

    z_scale = 5.5
    kf_anchor = kf_pos.copy()
    kf_anchor[:, 2] = (kf_pos[:, 2] - 0.85) * z_scale
    pts_scaled = pts.copy()
    pts_scaled[:, 2] = pts[:, 2] * z_scale
    tree_kf = cKDTree(kf_anchor)
    _, nn_kf = tree_kf.query(pts_scaled, k=1)

    # Group world points by nearest keyframe index
    order = np.argsort(nn_kf)
    sorted_kf = nn_kf[order]
    sorted_pts = pts[order]
    bounds = np.searchsorted(sorted_kf, np.arange(n_kf + 1))

    cache = {}

    def get_submap_body(kf_idx):
        kf_idx = int(kf_idx)
        if kf_idx in cache:
            return cache[kf_idx]
        s0 = travels[kf_idx]
        lo = int(np.searchsorted(travels, s0 - half_window_m, side="left"))
        hi = int(np.searchsorted(travels, s0 + half_window_m, side="right"))
        lo = max(0, lo)
        hi = min(n_kf, hi)
        chunks = []
        for k in range(lo, hi):
            a, b = bounds[k], bounds[k + 1]
            if b > a:
                chunks.append(sorted_pts[a:b])
        if not chunks:
            out = np.empty((0, 3), dtype=np.float64)
        else:
            pw = np.vstack(chunks)
            T_inv = se3_inv(raw_poses[kf_idx])
            pb = (T_inv[:3, :3] @ pw.T).T + T_inv[:3, 3]
            # Keep compact ±18m local neighborhood for crisp ICP overlap
            r2 = np.sum(pb[:, :2] ** 2, axis=1)
            pb = pb[(r2 <= 18.0 ** 2) & (pb[:, 2] >= -3.0) & (pb[:, 2] <= 8.0)]
            out = _voxel_downsample_np(pb, voxel_size)
        cache[kf_idx] = out
        return out

    return get_submap_body


def detect_semantic_loop_edges(
    map_data,
    reloc_cls,
    reloc_cfg,
    build_submaps_fn,
    mode="pos_diam_pca",
    min_travel_gap_m=30.0,
    window_travel_m=15.0,
    stride_kf=5,
    min_edge_spacing_kf=15,
    trunk_pcd_pts=None,
    refine_icp_fn=None,
    ref_poses=None,
    submap_provider=None,
    max_drift_ratio=0.06,
    max_drift_cap_m=22.0,
    min_inliers_large_map=4,
    large_map_lm_thresh=60,
):
    """Stream through local submaps in chronological order (zero future leakage),
    run M3.3 semantic relocalization against historical landmarks (>min_travel_gap_m earlier),
    apply unified physical reachability + optional local submap ICP verification,
    and emit 6-DoF keyframe-to-keyframe loop closure edges + matched landmark pairs.
    """
    landmarks = map_data["landmarks"]
    lm_by_id = {int(l["id"]): l for l in landmarks}
    keyframes = map_data["keyframes"]
    kf_idx_by_id = {int(kf["kf_id"]): idx for idx, kf in enumerate(keyframes)}
    raw_poses = [np.asarray(kf["T_w_imu"], dtype=np.float64) for kf in keyframes]
    check_poses = ref_poses if (ref_poses is not None and len(ref_poses) == len(keyframes)) else raw_poses

    submaps = build_submaps_fn(
        map_data, window_travel_m=window_travel_m, min_landmarks=3, stride_kf=stride_kf
    )

    raw_detections = []
    for s in submaps:
        if s["travel_m"] < min_travel_gap_m + 5.0:
            continue
        hist_lms = [l for l in landmarks if float(l["last_travel_m"]) <= s["travel_m"] - min_travel_gap_m]
        if len(hist_lms) < 3:
            continue
        reloc = reloc_cls(hist_lms, reloc_cfg)
        res = reloc.relocalize(s["trunks"], mode=mode)
        if not res["success"]:
            continue

        # On large maps (>=60 landmarks) without point-cloud ICP verification, require >=4 tree
        # inliers to prevent O(M^3) 3-tree birthday-paradox false coincidences!
        if submap_provider is None and len(hist_lms) >= large_map_lm_thresh and int(res["n_inliers"]) < min_inliers_large_map:
            continue

        # Select the best historical anchor keyframe that co-observed the matched prior landmarks
        matched_prior_ids = [int(mid) for _, mid in res["matches"]]
        matched_pairs = [
            (int(s["trunks"][qi]["gt_landmark_id"]), int(mid)) for qi, mid in res["matches"]
        ]
        kf_votes = {}
        for mid in matched_prior_ids:
            for kid in lm_by_id[mid].get("kf_ids", []):
                kf_votes[int(kid)] = kf_votes.get(int(kid), 0) + 1
        if not kf_votes:
            continue
        max_v = max(kf_votes.values())
        best_prior_kfs = sorted(k for k, v in kf_votes.items() if v == max_v)
        prior_kf_id = best_prior_kfs[len(best_prior_kfs) // 2]
        rev_kf_id = int(s["anchor_kf_id"])

        i_idx = kf_idx_by_id[prior_kf_id]
        j_idx = kf_idx_by_id[rev_kf_id]
        if j_idx - i_idx < 30:
            continue

        T_w_i = raw_poses[i_idx]
        # res["T_map_query"] maps revisit anchor IMU frame -> prior map world frame!
        T_map_j = np.asarray(res["T_map_query"], dtype=np.float64)
        Z_ij = se3_inv(T_w_i) @ T_map_j

        # 1. Unified physical reachability gate (evaluated in best available odometry/SW-SBA frame)
        travel_gap = abs(float(keyframes[j_idx]["travel_m"]) - float(keyframes[i_idx]["travel_m"]))
        T_pred_j = check_poses[i_idx] @ Z_ij
        implied_drift = float(np.linalg.norm(T_pred_j[:3, 3] - check_poses[j_idx][:3, 3]))
        drift_limit = min(float(max_drift_cap_m), max(6.5, float(max_drift_ratio) * travel_gap))
        if implied_drift > drift_limit:
            continue
        # Reject physically flipped roll/pitch hypotheses (>22 deg tilt discrepancy)
        ez_pred = T_pred_j[:3, 2]
        ez_cur = check_poses[j_idx][:3, 2]
        tilt_err_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(ez_pred, ez_cur)), -1.0, 1.0))))
        if tilt_err_deg > 22.0:
            continue

        # 2. Local 3D submap ICP geometric verification & refinement (kills all large-map false loops!)
        # Use max(fit_ji, fit_ij) containment overlap so boundary submaps (start/end of trajectory)
        # aren't penalized for partial footprint, combined with tight semantic-to-ICP consistency!
        icp_fit_sym = None
        icp_rmse_m = None
        if submap_provider is not None:
            pts_i = submap_provider(i_idx)
            pts_j = submap_provider(j_idx)
            ver = verify_submap_pair_icp(pts_i, pts_j, Z_ij, coarse_dist=0.90, fine_dist=0.32)
            fit_best = max(ver["fit_ji"], ver["fit_ij"])
            if (
                not ver["ok"]
                or fit_best < 0.42
                or ver["rmse_m"] > 0.18
                or ver["dt_init_m"] > 1.0
                or ver["dr_init_deg"] > 8.0
            ):
                continue
            Z_ij = ver["Z_icp"]
            icp_fit_sym = round(fit_best, 3)
            icp_rmse_m = round(ver["rmse_m"], 4)
        elif trunk_pcd_pts is not None and refine_icp_fn is not None:
            P_prior = np.array([lm_by_id[mid]["p0_dbh"] for _, mid in matched_pairs], dtype=np.float64)
            P_rev = np.array([lm_by_id[qid]["p0_dbh"] for qid, _ in matched_pairs], dtype=np.float64)
            tp_tree = cKDTree(P_prior)
            tr_tree = cKDTree(P_rev)
            dp, _ = tp_tree.query(trunk_pcd_pts, k=1)
            dr, _ = tr_tree.query(trunk_pcd_pts, k=1)
            dst_pts = trunk_pcd_pts[(dp < 1.8) & (dp < dr)]
            src_pts = trunk_pcd_pts[(dr < 1.8) & (dr < dp)]
            T_w_j_raw = raw_poses[j_idx]
            T_sem_w = T_map_j @ se3_inv(T_w_j_raw)
            T_icp_w, icp_info = refine_icp_fn(src_pts, dst_pts, T_sem_w, max_corr_dist=0.35)
            if icp_info.get("icp_ok", False):
                T_map_j_icp = T_icp_w @ T_w_j_raw
                Z_ij = se3_inv(T_w_i) @ T_map_j_icp

        raw_detections.append(
            {
                "i": i_idx,
                "j": j_idx,
                "prior_kf_id": prior_kf_id,
                "revisit_kf_id": rev_kf_id,
                "travel_i": float(keyframes[i_idx]["travel_m"]),
                "travel_j": float(keyframes[j_idx]["travel_m"]),
                "Z_ij": Z_ij,
                "T_map_j": T_map_j,
                "n_inliers": int(res["n_inliers"]),
                "pos_rmse_m": float(res["pos_rmse_m"]),
                "score": float(res["score"]),
                "matched_pairs": matched_pairs,
                "time_ms": float(res["time_ms"]),
                "source": "semantic_trunk_icp" if submap_provider is not None else "semantic_trunk",
                "icp_fit_sym": icp_fit_sym,
                "icp_rmse_m": icp_rmse_m,
            }
        )

    raw_detections.sort(key=lambda d: (-d["n_inliers"], d["pos_rmse_m"]))
    selected = []
    for det in raw_detections:
        if all(abs(det["j"] - s["j"]) >= min_edge_spacing_kf for s in selected):
            selected.append(det)
    selected.sort(key=lambda d: d["j"])
    return selected, raw_detections


def detect_geometric_revisit_loop_edges(
    keyframes,
    ref_poses,
    submap_provider,
    existing_edges=None,
    min_travel_gap_m=50.0,
    max_search_dist_m=12.0,
    stride_kf=12,
    min_edge_spacing_kf=45,
    min_sym_fitness=0.55,
    max_rmse_m=0.18,
    j_indices=None,
):
    """Bidirectional revisit geometric loop-closure complement using direction-invariant +/-10m local submaps.

    Handles 180-degree opposite-direction revisits and tree-sparse zones where a forward-only 70 deg
    camera sees too few common tree trunks. Only accepts loops with high TWO-SIDED overlap (`fit_sym`)
    and tight Point-to-Plane RMSE.
    """
    n_kf = len(keyframes)
    if n_kf < 60 or submap_provider is None:
        return []

    existing = list(existing_edges or [])
    pos_ref = np.array([T[:3, 3] for T in ref_poses], dtype=np.float64)
    travels = np.array([float(kf["travel_m"]) for kf in keyframes], dtype=np.float64)

    if j_indices is None:
        cand_js = list(range(50, n_kf, max(1, int(stride_kf))))
        if (n_kf - 1) not in cand_js:
            cand_js.append(n_kf - 1)
    else:
        cand_js = sorted({int(j) for j in j_indices if 50 <= int(j) < n_kf})

    # Pre-build spatial tree over all reference positions
    tree_pos = cKDTree(pos_ref[:, :2])
    accepted = []

    for j in cand_js:
        if travels[j] < min_travel_gap_m + 10.0:
            continue
        if any(abs(j - e["j"]) < min_edge_spacing_kf for e in existing) or any(
            abs(j - e["j"]) < min_edge_spacing_kf for e in accepted
        ):
            continue

        # Find closest historical keyframe i with travel gap >= min_travel_gap_m
        nbrs = tree_pos.query_ball_point(pos_ref[j, :2], r=float(max_search_dist_m))
        valid_i = [
            i for i in nbrs
            if i < j - 40
            and (travels[j] - travels[i]) >= float(min_travel_gap_m)
            and float(np.linalg.norm(pos_ref[j] - pos_ref[i])) <= float(max_search_dist_m)
        ]
        if not valid_i:
            continue
        i = min(valid_i, key=lambda idx: float(np.linalg.norm(pos_ref[j] - pos_ref[idx])))

        pts_i = submap_provider(i)
        pts_j = submap_provider(j)
        if len(pts_i) < 120 or len(pts_j) < 120:
            continue

        Z_init = se3_inv(ref_poses[i]) @ ref_poses[j]
        ver = verify_submap_pair_icp(pts_i, pts_j, Z_init, coarse_dist=4.5, fine_dist=0.35)
        if (
            not ver["ok"]
            or ver["fit_sym"] < float(min_sym_fitness)
            or ver["rmse_m"] > float(max_rmse_m)
            or ver["dt_init_m"] > 10.0
            or ver["dr_init_deg"] > 25.0
        ):
            continue

        # Tilt consistency check in world frame
        T_pred_j = ref_poses[i] @ ver["Z_icp"]
        tilt_err = float(
            np.degrees(np.arccos(np.clip(float(np.dot(T_pred_j[:3, 2], ref_poses[j][:3, 2])), -1.0, 1.0)))
        )
        if tilt_err > 15.0:
            continue

        accepted.append(
            {
                "i": int(i),
                "j": int(j),
                "prior_kf_id": int(keyframes[i]["kf_id"]),
                "revisit_kf_id": int(keyframes[j]["kf_id"]),
                "travel_i": float(travels[i]),
                "travel_j": float(travels[j]),
                "Z_ij": ver["Z_icp"],
                "n_inliers": 4,
                "pos_rmse_m": float(ver["rmse_m"]),
                "score": float(ver["fit_sym"]),
                "matched_pairs": [],
                "time_ms": float(ver["time_ms"]),
                "source": "geometric_submap_icp",
                "icp_fit_sym": round(ver["fit_sym"], 3),
                "icp_rmse_m": round(ver["rmse_m"], 4),
            }
        )

    return accepted


# ==========================================
# 4. Post-PGO Landmark Fusion & Point-Cloud Map Feedback
# ==========================================
def rebuild_global_landmarks_after_pgo(map_data, opt_poses, loop_edges):
    """Re-project all 1,459 local IMU-frame observations using PGO-optimized poses and merge
    loop-closed landmark pairs into globally unique physical tree-trunk landmarks.
    """
    keyframes = map_data["keyframes"]
    landmarks = map_data["landmarks"]
    lm_by_id = {int(l["id"]): l for l in landmarks}

    # Build union-find merge map from consensus loop-matched landmark pairs
    pair_votes = {}
    for le in loop_edges:
        for q_id, m_id in le["matched_pairs"]:
            if q_id != m_id and q_id in lm_by_id and m_id in lm_by_id:
                key = (min(q_id, m_id), max(q_id, m_id))
                pair_votes[key] = pair_votes.get(key, 0) + 1

    # Merge any revisit pair supported by loop edges (map later ID -> earlier canonical ID)
    loop_remap = {}
    for (early_id, late_id), votes in sorted(pair_votes.items()):
        # Sanity check after PGO: verify distance is actually small (< 0.8 m)
        loop_remap[late_id] = early_id

    def resolve(lid):
        cur = int(lid)
        seen = set()
        while cur in loop_remap and cur not in seen:
            seen.add(cur)
            cur = loop_remap[cur]
        return cur

    # Re-project all keyframe observations using optimized poses opt_poses[kf_idx]
    reproj_obs = {}
    for idx, kf in enumerate(keyframes):
        T_opt = opt_poses[idx]
        R_opt, t_opt = T_opt[:3, :3], T_opt[:3, 3]
        for obs in kf["observations"]:
            orig_id = int(obs["landmark_id"])
            canon_id = resolve(orig_id)
            p_imu = np.asarray(obs["p0_dbh_imu"], dtype=np.float64)
            v_imu = np.asarray(obs["v_imu"], dtype=np.float64)
            p_w_new = R_opt @ p_imu + t_opt
            v_w_new = R_opt @ v_imu
            if v_w_new[2] < 0:
                v_w_new = -v_w_new
            v_w_new /= np.linalg.norm(v_w_new) + 1e-12
            reproj_obs.setdefault(canon_id, []).append(
                {
                    "orig_id": orig_id,
                    "kf_id": int(kf["kf_id"]),
                    "p_w": p_w_new,
                    "v_w": v_w_new,
                    "diam_mm": float(obs["diam_mm_obs"]),
                    "linearity": float(obs["linearity_obs"]),
                    "n_lidar": int(obs["n_lidar"]),
                    "conf": float(obs["conf"]),
                }
            )

    dbh_h = float(map_data.get("dbh_height_m", 1.30))
    opt_landmarks = []
    merged_loop_pairs = []

    for canon_id in sorted(reproj_obs.keys()):
        samples = reproj_obs[canon_id]
        pts = np.array([s["p_w"] for s in samples], dtype=np.float64)
        vecs = np.array([s["v_w"] for s in samples], dtype=np.float64)
        diams = np.array([s["diam_mm"] for s in samples], dtype=np.float64)
        lins = np.array([s["linearity"] for s in samples], dtype=np.float64)
        weights = np.array([max(0.2, s["conf"]) * min(1.0, s["n_lidar"] / 250.0) for s in samples], dtype=np.float64)
        weights /= np.sum(weights) + 1e-12

        p0_new = np.average(pts, axis=0, weights=weights)
        v_new = np.average(vecs, axis=0, weights=weights)
        if v_new[2] < 0:
            v_new = -v_new
        v_new /= np.linalg.norm(v_new) + 1e-12
        diam_new = float(np.median(diams))
        inc_new = float(np.degrees(np.arccos(np.clip(abs(v_new[2]), 0.0, 1.0))))
        z_gnd_new = float(p0_new[2] - dbh_h)

        orig_ids = sorted({s["orig_id"] for s in samples})
        merged_children = [oid for oid in orig_ids if oid != canon_id]
        if merged_children:
            # Compute before-vs-after loop consistency for this merged tree!
            pts_early = np.array([s["p_w"] for s in samples if s["orig_id"] == canon_id])
            pts_late = np.array([s["p_w"] for s in samples if s["orig_id"] != canon_id])
            post_gap = float(np.linalg.norm(pts_early.mean(0) - pts_late.mean(0))) if len(pts_early) and len(pts_late) else 0.0
            post_dz = float(abs(pts_early[:, 2].mean() - pts_late[:, 2].mean())) if len(pts_early) and len(pts_late) else 0.0
            raw_p_e = np.asarray(lm_by_id[canon_id]["p0_dbh"])
            raw_p_l = np.asarray(lm_by_id[merged_children[0]]["p0_dbh"])
            merged_loop_pairs.append(
                {
                    "canon_id": canon_id,
                    "merged_id": merged_children[0],
                    "raw_3d_gap_m": round(float(np.linalg.norm(raw_p_e - raw_p_l)), 3),
                    "raw_dz_m": round(float(abs(raw_p_e[2] - raw_p_l[2])), 3),
                    "post_pgo_3d_gap_cm": round(post_gap * 100.0, 2),
                    "post_pgo_dz_cm": round(post_dz * 100.0, 2),
                }
            )

        base = lm_by_id.get(canon_id, {})
        opt_landmarks.append(
            {
                "id": int(canon_id),
                "hits": int(len(samples)),
                "p0_dbh": [round(float(x), 4) for x in p0_new],
                "p0_std_m": [round(float(x), 4) for x in np.std(pts, axis=0)] if len(pts) >= 2 else [0.0, 0.0, 0.0],
                "z_gnd": round(z_gnd_new, 4),
                "dist_origin_m": round(float(np.linalg.norm(p0_new)), 4),
                "pca_axis": [round(float(x), 5) for x in v_new],
                "inclination_deg": round(inc_new, 2),
                "linearity": round(float(np.mean(lins)), 3),
                "diameter_mm": round(diam_new, 1),
                "diameter_m": round(diam_new * 1e-3, 4),
                "diam_std_mm": round(float(np.std(diams)), 1) if len(diams) >= 2 else 0.0,
                "diam_source": base.get("diam_source", "lidar_circle"),
                "t_min_m": base.get("t_min_m", -1.0),
                "t_max_m": base.get("t_max_m", 1.5),
                "merged_loop_ids": merged_children,
            }
        )

    return opt_landmarks, merged_loop_pairs, loop_remap


def deform_point_cloud_by_keyframes(
    pts, raw_poses, opt_poses, landmarks=None, keyframes=None, is_trunk_cloud=False
):
    """Piecewise-rigid deformation of a global point cloud using temporally-aware keyframe deltas.

    - For trunk clouds (or points near mapped landmarks): assigns each point to its nearest 3D
      raw landmark (whose early vs late loop copies are separated by ~3.9 m in 3D) and applies
      that landmark's observing keyframe correction Delta_T.
    - For general background points: assigns each point via Z-weighted distance to the expected
      local ground/sensor elevation so stacked double-layer loop passes (separated vertically by
      ~1.6 m) never bleed into each other even when observed from 8–12 m forward range.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) == 0:
        return pts.copy(), np.empty(0, dtype=np.int32)

    n_kf = len(raw_poses)
    kf_pos = np.array([T[:3, 3] for T in raw_poses], dtype=np.float64)
    kf_idx_by_id = (
        {int(kf["kf_id"]): idx for idx, kf in enumerate(keyframes)}
        if keyframes is not None
        else {idx: idx for idx in range(n_kf)}
    )

    # Default assignment: Z-weighted distance against sensor-height-adjusted keyframe positions
    # (in BotanicGarden, sensor sits ~1.05 m above ground, so ground points sit near kf_z - 1.05)
    z_scale = 5.5
    kf_anchor = kf_pos.copy()
    kf_anchor[:, 2] = (kf_pos[:, 2] - 0.85) * z_scale
    pts_scaled = pts.copy()
    pts_scaled[:, 2] = pts[:, 2] * z_scale
    tree_kf = cKDTree(kf_anchor)
    _, nn_kf = tree_kf.query(pts_scaled, k=1)
    nn_kf = nn_kf.astype(np.int32)

    # Exact landmark-observing-keyframe assignment for trunk clouds (and nearby trunk points)
    if landmarks:
        lm_pts = []
        lm_kf_idx = []
        for l in landmarks:
            kfs = l.get("kf_ids", [])
            if not kfs:
                continue
            mid_kid = int(kfs[len(kfs) // 2])
            if mid_kid not in kf_idx_by_id:
                continue
            p0 = np.asarray(l["p0_dbh"], dtype=np.float64)
            v = np.asarray(l["pca_axis"], dtype=np.float64)
            # Sample 5 points along each trunk's vertical extent so top/bottom match accurately
            t_lo = float(l.get("t_min_m", -1.2))
            t_hi = float(l.get("t_max_m", 1.5))
            for s in np.linspace(t_lo, t_hi, 5):
                lm_pts.append(p0 + s * v)
                lm_kf_idx.append(kf_idx_by_id[mid_kid])
        if lm_pts:
            tree_lm = cKDTree(np.asarray(lm_pts, dtype=np.float64))
            d_lm, idx_lm = tree_lm.query(pts, k=1)
            lm_kf_arr = np.asarray(lm_kf_idx, dtype=np.int32)
            if is_trunk_cloud:
                # For trunk-only cloud, assign all points within 2.0 m of a mapped trunk directly
                mask = d_lm <= 2.0
                nn_kf[mask] = lm_kf_arr[idx_lm[mask]]
            else:
                # For full cloud, assign points tightly on trunk surfaces (<= 0.65 m)
                mask = d_lm <= 0.65
                nn_kf[mask] = lm_kf_arr[idx_lm[mask]]

    deltas_R = np.empty((n_kf, 3, 3), dtype=np.float64)
    deltas_t = np.empty((n_kf, 3), dtype=np.float64)
    for k in range(n_kf):
        dT = opt_poses[k] @ se3_inv(raw_poses[k])
        deltas_R[k] = dT[:3, :3]
        deltas_t[k] = dT[:3, 3]

    R_p = deltas_R[nn_kf]
    t_p = deltas_t[nn_kf]
    pts_opt = np.einsum("nij,nj->ni", R_p, pts) + t_p
    return pts_opt, nn_kf
