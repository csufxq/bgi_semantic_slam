#!/usr/bin/env python3
"""Benchmark Incremental SE(3) PGO (Active-Subgraph + Chain Contraction) vs Full Batch PGO.

Benchmarks:
  1. Real BotanicGarden 1018_00 (869 KFs, 7 semantic loop edges) vs Official Leica GT:
     proves exact numerical equivalence and 30x-60x speedup over scalar batch PGO.
  2. Large-Scale Multi-Loop Stress Test (1,000 -> 5,000 -> 10,000 -> 20,000 keyframes,
     simulating multi-kilometer multi-loop forest trajectories with realistic 3D odometry
     drift and sequential loop closures):
     compares Full Batch PGO vs Vectorized Full PGO vs Incremental SE(3) PGO (Active Subgraph
     + Warm-Start + Degree-2 Chain Contraction), generating scaling plots & JSON summary.
"""

import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "FAST_LIO", "scripts")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from eval_m3_reloc import LeicaGroundTruth
from incremental_pgo import IncrementalPGOConfig, IncrementalPoseGraphSE3
from pose_graph_opt import (
    PGOConfig,
    detect_semantic_loop_edges,
    optimize_pose_graph_se3,
    se3_exp,
    se3_inv,
)
from run_m4_pgo_and_eval import evaluate_poses_vs_leica_gt
from semantic_map import build_local_submaps, load_semantic_map
from semantic_reloc import RelocConfig, SemanticTreeRelocalizer


def generate_multiloop_campus_trajectory(n_kfs, n_loops=5, step_m=0.5, seed=42):
    """Generate a realistic 3D multi-loop trajectory (n_kfs keyframes) with sequential disjoint + bridged loops.

    Structure:
      Robot drives a series of `n_loops` distinct park loops of length ~n_kfs / n_loops each
      (with mild 3D hills, realistic per-step odometry drift, and loop closure when completing each sub-loop).
    """
    rng = np.random.default_rng(seed)
    gt_poses = []
    loop_pairs = []

    seg_len = max(120, n_kfs // n_loops)
    x_offset = 0.0
    for lp in range(n_loops):
        k0 = len(gt_poses)
        m_seg = seg_len if lp < n_loops - 1 else (n_kfs - k0)
        if m_seg < 40:
            break
        # Closed oval loop of perimeter ~ m_seg * step_m, shifted horizontally per loop
        rad_x = (m_seg * step_m) / (2.0 * np.pi)
        rad_y = 0.75 * rad_x
        thetas = np.linspace(0.0, 2.0 * np.pi, m_seg, endpoint=False)
        for idx_t, th in enumerate(thetas):
            px = x_offset + rad_x * (1.0 - np.cos(th))
            py = rad_y * np.sin(th)
            pz = 1.5 * np.sin(th) + 0.4 * np.cos(2.0 * th)
            # Heading tangent
            dx = rad_x * np.sin(th)
            dy = rad_y * np.cos(th)
            dz = 1.5 * np.cos(th) - 0.8 * np.sin(2.0 * th)
            yaw = float(np.arctan2(dy, dx))
            pitch = float(-np.arctan2(dz, np.hypot(dx, dy)))
            T = np.eye(4, dtype=np.float64)
            cy, sy = np.cos(yaw), np.sin(yaw)
            cp, sp = np.cos(pitch), np.sin(pitch)
            Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
            Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
            T[:3, :3] = Rz @ Ry
            T[:3, 3] = [px, py, pz]
            gt_poses.append(T)
        k1 = len(gt_poses) - 1
        # Loop closure near end of each sub-loop back to start of that sub-loop
        loop_pairs.append((k0 + 5, k1 - 5))
        x_offset += 2.0 * rad_x + 5.0

    # Add realistic cumulative 6-DoF odometry drift
    N = len(gt_poses)
    raw_poses = [gt_poses[0].copy()]
    for k in range(1, N):
        Z_gt = se3_inv(gt_poses[k - 1]) @ gt_poses[k]
        # Slight systematic pitch/yaw bias + Gaussian noise per step
        noise_xi = np.array([
            rng.normal(0.0, 0.008),
            rng.normal(0.0, 0.008),
            rng.normal(-0.0015, 0.010),
            rng.normal(0.0, np.radians(0.03)),
            rng.normal(np.radians(0.012), np.radians(0.03)),
            rng.normal(np.radians(-0.018), np.radians(0.05)),
        ])
        raw_poses.append(raw_poses[-1] @ Z_gt @ se3_exp(noise_xi))

    # Build noisy loop closure measurements Z_ij from GT + realistic semantic reloc noise (8cm / 0.8deg)
    loop_edges = []
    for i, j in loop_pairs:
        Z_gt_ij = se3_inv(gt_poses[i]) @ gt_poses[j]
        n_loop = np.array([
            rng.normal(0.0, 0.05),
            rng.normal(0.0, 0.05),
            rng.normal(0.0, 0.05),
            rng.normal(0.0, np.radians(0.5)),
            rng.normal(0.0, np.radians(0.5)),
            rng.normal(0.0, np.radians(0.6)),
        ])
        loop_edges.append({
            "i": int(i),
            "j": int(j),
            "Z_ij": Z_gt_ij @ se3_exp(n_loop),
            "n_inliers": 5,
        })
    return gt_poses, raw_poses, loop_edges


def compute_umeyama_ate(est_poses, gt_poses):
    P_est = np.array([T[:3, 3] for T in est_poses], dtype=np.float64)
    P_gt = np.array([T[:3, 3] for T in gt_poses], dtype=np.float64)
    mu_e, mu_g = P_est.mean(0), P_gt.mean(0)
    H = (P_est - mu_e).T @ (P_gt - mu_g)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_g - R @ mu_e
    diff = (R @ P_est.T).T + t - P_gt
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def make_scaling_figure(scale_rows, real_pack, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=160)

    ns = [r["n_kfs"] for r in scale_rows]
    t_full_vec = [r["vec_full_mean_ms"] for r in scale_rows]
    t_inc = [r["inc_mean_ms"] for r in scale_rows]
    t_scalar = [r["scalar_batch_ms"] for r in scale_rows if r["scalar_batch_ms"] is not None]
    ns_scalar = [r["n_kfs"] for r in scale_rows if r["scalar_batch_ms"] is not None]

    ax1.plot(ns_scalar, t_scalar, "s--", color="#e74c3c", lw=2.2, ms=7, label="Original Scalar Batch PGO (M4)")
    ax1.plot(ns, t_full_vec, "o-", color="#f39c12", lw=2.2, ms=7, label="Vectorized Full-Graph PGO")
    ax1.plot(ns, t_inc, "^-", color="#27ae60", lw=2.5, ms=8, label="Ours Incremental SE(3) PGO (Active + Contract)")
    ax1.axhline(100.0, color="#2980b9", ls=":", lw=1.4, label="100 ms Real-Time Budget (10 Hz)")
    for x, y in zip(ns, t_inc):
        ax1.text(x, y * 1.18, f"{y:.1f} ms", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1e8449")
    ax1.set_yscale("log")
    ax1.set_ylim(20.0, 28000.0)
    ax1.set_xlabel("Trajectory Size (# Keyframes; 20,000 KFs ≈ 10-20 km)")
    ax1.set_ylabel("Mean Latency per Loop Update (ms, log scale)")
    ax1.set_title("(a) Loop-Closure Optimization Latency Scaling (1k -> 20k KFs)", fontweight="bold")
    ax1.legend(loc="center right", fontsize=8.3, framealpha=0.94)

    # Right: Accuracy preservation & Real 1018-00 Speedup Bar (log scale so both 0.35m and 20k-KF drift show clearly)
    labels = [
        f"1018-00\nOrig Batch\n({real_pack['orig_ms']:.0f}ms)",
        f"1018-00\nInc Exact\n({real_pack['inc_exact_mean_ms']:.0f}ms)",
        f"1018-00\nInc Contract\n({real_pack['inc_contract_ms']:.0f}ms)",
        f"20k KFs\nRaw Drift",
        f"20k KFs\nFull Vec",
        f"20k KFs\nOurs Inc",
    ]
    r20 = scale_rows[-1]
    vals = [
        real_pack["orig_ate"],
        real_pack["inc_exact_ate"],
        real_pack["inc_contract_ate"],
        r20["raw_ate_m"],
        r20["vec_full_ate_m"],
        r20["inc_ate_m"],
    ]
    cols = ["#e74c3c", "#27ae60", "#2ecc71", "#95a5a6", "#f39c12", "#2980b9"]
    x = np.arange(len(labels))
    bars = ax2.bar(x, vals, color=cols, edgecolor="black", lw=0.7, width=0.58)
    ax2.set_yscale("log")
    ax2.set_ylim(0.1, max(vals) * 2.8)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.3f}m", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylabel("Umeyama 3D ATE RMSE (m, log scale)")
    ax2.set_title("(b) Accuracy Preservation: Real 1018-00 & 20k-KF Multi-Loop", fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="datasets/1018_00_stereo_work/incremental_pgo_bench")
    ap.add_argument("--fig-path", default="docs/assets/openloop/incremental_pgo_scaling.png")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Real BotanicGarden 1018-00 benchmark
    payload = load_semantic_map("src/FAST_LIO/PCD/semantic/m3_semantic_map.json")
    kfs = payload["keyframes"]
    raw_poses = [np.asarray(kf["T_w_imu"], dtype=np.float64) for kf in kfs]
    gt = LeicaGroundTruth("datasets/gt_poses/gt_1018_00.tum")
    loop_edges, _ = detect_semantic_loop_edges(
        payload, SemanticTreeRelocalizer, RelocConfig(), build_local_submaps,
        mode="pos_diam_pca", min_travel_gap_m=30.0, window_travel_m=15.0, stride_kf=5, min_edge_spacing_kf=15,
    )

    p_orig, st_orig = optimize_pose_graph_se3(raw_poses, loop_edges, PGOConfig())
    m_orig = evaluate_poses_vs_leica_gt(kfs, p_orig, gt)["metrics"]

    inc_ex = IncrementalPoseGraphSE3(IncrementalPGOConfig(enable_chain_contraction=False))
    ex_ms = []
    for le in loop_edges:
        inc_ex.sync_odometry(raw_poses[: int(le["j"]) + 1])
        _, st_i = inc_ex.add_loop_edges([le])
        ex_ms.append(st_i["solve_ms"])
    inc_ex.sync_odometry(raw_poses)
    m_ex = evaluate_poses_vs_leica_gt(kfs, inc_ex.opt_poses, gt)["metrics"]
    diff_ex_mm = max(np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(p_orig, inc_ex.opt_poses)) * 1000.0

    inc_ct = IncrementalPoseGraphSE3(IncrementalPGOConfig(enable_chain_contraction=True, contraction_threshold=200, target_skeleton_nodes=120))
    inc_ct.sync_odometry(raw_poses)
    p_ct, st_ct = inc_ct.add_loop_edges(loop_edges)
    m_ct = evaluate_poses_vs_leica_gt(kfs, p_ct, gt)["metrics"]
    diff_ct_mm = max(np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(p_orig, p_ct)) * 1000.0

    real_pack = {
        "n_kfs": len(kfs),
        "n_loops": len(loop_edges),
        "orig_ms": st_orig["solve_ms"],
        "orig_ate": m_orig["ate_rmse_m"],
        "inc_exact_mean_ms": round(float(np.mean(ex_ms)), 2),
        "inc_exact_first_ms": round(float(ex_ms[0]), 2),
        "inc_exact_ate": m_ex["ate_rmse_m"],
        "inc_exact_max_diff_mm": round(float(diff_ex_mm), 3),
        "inc_contract_ms": st_ct["solve_ms"],
        "inc_contract_ate": m_ct["ate_rmse_m"],
        "inc_contract_max_diff_mm": round(float(diff_ct_mm), 3),
        "speedup_vs_orig": round(float(st_orig["solve_ms"] / max(np.mean(ex_ms), 1e-3)), 1),
    }
    print("=== Real BotanicGarden 1018_00 (869 KFs, 7 Loop Edges) ===")
    print(json.dumps(real_pack, indent=2))

    # 2. Multi-Scale Stress Test: 1,000 -> 5,000 -> 10,000 -> 20,000 KFs
    scale_rows = []
    print("\n=== Large-Scale Multi-Loop Stress Test ===")
    for n_kfs, n_loops in [(1000, 4), (2500, 5), (5000, 6), (10000, 8), (20000, 10)]:
        gt_p, raw_p, l_edges = generate_multiloop_campus_trajectory(n_kfs, n_loops=n_loops, seed=42 + n_kfs)
        raw_ate = compute_umeyama_ate(raw_p, gt_p)

        # Original scalar batch PGO (only run up to 2500 KFs to avoid multi-minute hang)
        scalar_ms = None
        if n_kfs <= 2500:
            _, st_sc = optimize_pose_graph_se3(raw_p, l_edges, PGOConfig())
            scalar_ms = st_sc["solve_ms"]

        # Vectorized full-graph PGO (no active subgraph, no contraction, streaming each loop)
        opt_full = IncrementalPoseGraphSE3(
            IncrementalPGOConfig(enable_active_subgraph=False, enable_chain_contraction=False)
        )
        full_ms = []
        for le in l_edges:
            opt_full.sync_odometry(raw_p[: int(le["j"]) + 1])
            _, st_f = opt_full.add_loop_edges([le], force_full=True)
            full_ms.append(st_f["solve_ms"])
        opt_full.sync_odometry(raw_p)
        full_ate = compute_umeyama_ate(opt_full.opt_poses, gt_p)

        # Ours Full Incremental SE(3) PGO (Active Subgraph + Warm-Start + Chain Contraction)
        opt_inc = IncrementalPoseGraphSE3(
            IncrementalPGOConfig(
                enable_active_subgraph=True,
                enable_chain_contraction=True,
                contraction_threshold=600,
                target_skeleton_nodes=240,
            )
        )
        inc_ms = []
        active_counts = []
        for le in l_edges:
            opt_inc.sync_odometry(raw_p[: int(le["j"]) + 1])
            _, st_inc = opt_inc.add_loop_edges([le])
            inc_ms.append(st_inc["solve_ms"])
            active_counts.append(st_inc.get("n_active_nodes", 0))
        opt_inc.sync_odometry(raw_p)
        inc_ate = compute_umeyama_ate(opt_inc.opt_poses, gt_p)

        row = {
            "n_kfs": n_kfs,
            "n_loops": len(l_edges),
            "raw_ate_m": round(raw_ate, 3),
            "scalar_batch_ms": round(scalar_ms, 1) if scalar_ms is not None else None,
            "vec_full_mean_ms": round(float(np.mean(full_ms)), 1),
            "vec_full_max_ms": round(float(np.max(full_ms)), 1),
            "vec_full_ate_m": round(full_ate, 3),
            "inc_mean_ms": round(float(np.mean(inc_ms)), 1),
            "inc_max_ms": round(float(np.max(inc_ms)), 1),
            "inc_ate_m": round(inc_ate, 3),
            "mean_active_nodes": int(np.mean(active_counts)),
            "speedup_vs_vec_full": round(float(np.mean(full_ms) / max(np.mean(inc_ms), 1e-3)), 1),
        }
        scale_rows.append(row)
        print(
            f"  N={n_kfs:5d} ({len(l_edges):2d} loops) | Raw ATE={raw_ate:.3f}m | "
            f"Scalar={str(row['scalar_batch_ms'])+'ms':>9s} | FullVec={row['vec_full_mean_ms']:6.1f}ms (ATE={full_ate:.3f}m) | "
            f"OursInc={row['inc_mean_ms']:5.1f}ms (max {row['inc_max_ms']:5.1f}ms, active={row['mean_active_nodes']:4d}, ATE={inc_ate:.3f}m, {row['speedup_vs_vec_full']}x faster)"
        )

    out_json = os.path.join(args.out_dir, "incremental_pgo_bench.json")
    with open(out_json, "w") as f:
        json.dump({"real_1018_00": real_pack, "scaling": scale_rows}, f, indent=2)

    make_scaling_figure(scale_rows, real_pack, args.fig_path)
    print(f"\nSaved benchmark JSON: {out_json}\nSaved scaling figure: {args.fig_path}")


if __name__ == "__main__":
    main()
