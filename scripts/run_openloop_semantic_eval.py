#!/usr/bin/env python3
"""Evaluate Open-Loop Sliding-Window Semantic-Geometric Smoother (SW-SBA) vs Official Leica GT.

Strictly ZERO loop closure in all open-loop rows!
Supports both:
  1. Single custom sequence evaluation (`--map-json <path> --gt-tum <path>`) for newly downloaded bags.
  2. Multi-run BotanicGarden `1018_00` benchmark (default: evaluates m3, m45_online, and semantic_map,
     runs full component ablations, checks complementarity with M4 closed-loop PGO, exports open-loop
     deformed `.pcd` maps for `pcl_viewer`, and generates publication-ready figures).
"""

import argparse
import csv
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "FAST_LIO", "scripts")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from eval_m3_reloc import LeicaGroundTruth
from pose_graph_opt import (
    PGOConfig,
    deform_point_cloud_by_keyframes,
    detect_semantic_loop_edges,
    optimize_pose_graph_se3,
)
from run_m4_pgo_and_eval import (
    evaluate_mapping_consistency,
    evaluate_poses_vs_leica_gt,
    read_pcd_xyzrgb,
    save_tum_poses,
    write_pcd_xyzrgb,
)
from semantic_map import build_local_submaps, load_semantic_map
from semantic_openloop_smoother import (
    OpenLoopSemanticConfig,
    run_batch_openloop_semantic_ba,
    run_causal_sliding_window_openloop,
)
from semantic_reloc import RelocConfig, SemanticTreeRelocalizer


def extract_saved_ground_normals(keyframes):
    """Read optional body-frame ground normals recorded in schema v2.0 keyframes."""
    gmap = {}
    for idx, kf in enumerate(keyframes):
        nb = kf.get("ground_normal_body")
        if nb is not None and len(nb) == 3:
            v = np.asarray(nb, dtype=np.float64)
            vn = float(np.linalg.norm(v))
            if vn > 1e-6:
                gmap[idx] = {"n_body": v / vn, "weight": 1.0}
    return gmap if gmap else None


def evaluate_pre_turn_segment(keyframes, poses, gt, max_travel_m=75.0):
    kfs_sub = [kf for kf in keyframes if float(kf["travel_m"]) <= max_travel_m]
    if len(kfs_sub) < 20:
        return None
    return evaluate_poses_vs_leica_gt(kfs_sub, poses[: len(kfs_sub)], gt)["metrics"]


def make_openloop_figures(primary_pack, multi_run_rows, map_vis_pack, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})
    os.makedirs(out_dir, exist_ok=True)

    base_ev = primary_pack["baseline"]
    sw_rt_ev = primary_pack["sw_rt"]
    sw_sm_ev = primary_pack["sw_sm"]
    m4_ev = primary_pack.get("m4_closed")

    P_gt = base_ev["curves"]["P_gt"]
    P_base_al = base_ev["curves"]["P_est_al"]
    P_sw_al = sw_sm_ev["curves"]["P_est_al"]
    P_base_s = base_ev["curves"]["P_est_start"]
    P_sw_rt_s = sw_rt_ev["curves"]["P_est_start"]
    P_sw_sm_s = sw_sm_ev["curves"]["P_est_start"]
    tr = base_ev["curves"]["travels"]

    # --- Figure 1: BEV Trajectory + Start-Aligned Z Elevation + Per-Frame Z Error ---
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=160)

    # (a) XY BEV
    ax = axes[0]
    ax.plot(P_gt[:, 0], P_gt[:, 1], "k-", lw=2.4, label="Official Leica GT (11 mm)", zorder=3)
    ax.plot(P_base_al[:, 0], P_base_al[:, 1], "--", color="#e74c3c", lw=1.9,
            label=f"Pure FAST-LIO2 (ATE={base_ev['metrics']['ate_rmse_m']:.3f} m)", zorder=4)
    ax.plot(P_sw_al[:, 0], P_sw_al[:, 1], "-", color="#e67e22", lw=2.2,
            label=f"Open-Loop SW-SBA (0 LC, ATE={sw_sm_ev['metrics']['ate_rmse_m']:.3f} m)", zorder=5)
    if m4_ev is not None:
        P_m4_al = m4_ev["curves"]["P_est_al"]
        ax.plot(P_m4_al[:, 0], P_m4_al[:, 1], "-.", color="#27ae60", lw=1.8,
                label=f"SW-SBA + M4 Loop PGO (ATE={m4_ev['metrics']['ate_rmse_m']:.3f} m)", zorder=6)
    ax.scatter(P_gt[0, 0], P_gt[0, 1], s=95, c="#2980b9", marker="o", edgecolors="black", zorder=7, label="Start")
    ax.set_title("(a) XY Trajectory vs Leica GT (1018-00)", fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.axis("equal")
    ax.legend(loc="best", fontsize=8.0, framealpha=0.92)

    # (b) Start-Aligned Z Elevation (THE hero open-loop win!)
    ax = axes[1]
    ax.plot(tr, P_gt[:, 2], "k-", lw=2.5, label="Official Leica GT Z", zorder=3)
    ax.plot(tr, P_base_s[:, 2], "--", color="#e74c3c", lw=2.0,
            label=f"Pure FAST-LIO2 (End dz={base_ev['metrics']['start_aligned_end_dz_m']:.2f} m)", zorder=4)
    ax.plot(tr, P_sw_rt_s[:, 2], ":", color="#3498db", lw=2.0,
            label=f"Causal SW-SBA RT (0 LC, dz={sw_rt_ev['metrics']['start_aligned_end_dz_m']:.2f} m)", zorder=5)
    ax.plot(tr, P_sw_sm_s[:, 2], "-", color="#e67e22", lw=2.3,
            label=f"Causal SW-SBA Map (0 LC, dz={sw_sm_ev['metrics']['start_aligned_end_dz_m']:.2f} m)", zorder=6)
    ax.axvline(75.0, color="#7f8c8d", ls="--", lw=1.2, alpha=0.8)
    ax.text(76.2, -1.35, "120° U-Turn\n(75-80m)", fontsize=8.2, color="#555555")
    ax.fill_between(tr, P_gt[:, 2], P_base_s[:, 2], color="#e74c3c", alpha=0.10)
    ax.fill_between(tr, P_gt[:, 2], P_sw_sm_s[:, 2], color="#e67e22", alpha=0.14)
    ax.set_title("(b) Z-Axis Drift Eliminated with ZERO Loop Closure", fontweight="bold")
    ax.set_xlabel("Travel Distance (m)"); ax.set_ylabel("Z Elevation (m)")
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    # (c) Per-Frame Z Error & 0-75m Zoom Metric
    ax = axes[2]
    z_err_base = np.abs(P_base_al[:, 2] - P_gt[:, 2])
    z_err_rt = np.abs(sw_rt_ev["curves"]["P_est_al"][:, 2] - P_gt[:, 2])
    z_err_sm = np.abs(P_sw_al[:, 2] - P_gt[:, 2])
    ax.plot(tr, z_err_base, "--", color="#e74c3c", lw=2.0,
            label=f"Pure FAST-LIO2 Z-ATE={base_ev['metrics']['ate_z_rmse_m']:.3f} m")
    ax.plot(tr, z_err_rt, ":", color="#3498db", lw=2.0,
            label=f"Causal SW-SBA RT Z-ATE={sw_rt_ev['metrics']['ate_z_rmse_m']:.3f} m")
    ax.plot(tr, z_err_sm, "-", color="#e67e22", lw=2.3,
            label=f"Causal SW-SBA Map Z-ATE={sw_sm_ev['metrics']['ate_z_rmse_m']:.3f} m")
    ax.fill_between(tr, 0, z_err_sm, color="#e67e22", alpha=0.14)
    ax.set_title("(c) Per-Frame Vertical Error |ΔZ| (Umeyama Aligned)", fontweight="bold")
    ax.set_xlabel("Travel Distance (m)"); ax.set_ylabel("|ΔZ| Error (m)")
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

    plt.tight_layout()
    fig1_path = os.path.join(out_dir, "openloop_traj_and_z_drift.png")
    plt.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: 3-Run Quantitative Summary + Pure Open-Loop Side-View Ground Flattening ---
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=160)

    # (a) 3-Run Comparison Bar Chart (3D ATE, Z ATE, Pre-Turn 0-75m ATE)
    ax = axes[0]
    run_labels = [r["run_short"] for r in multi_run_rows]
    x = np.arange(len(run_labels))
    w = 0.25
    b_ate = [r["base_ate"] for r in multi_run_rows]
    s_ate = [r["sw_ate"] for r in multi_run_rows]
    b_z = [r["base_z"] for r in multi_run_rows]
    s_z = [r["sw_z"] for r in multi_run_rows]
    rects1 = ax.bar(x - 1.5 * w, b_ate, w, color="#e74c3c", edgecolor="black", lw=0.6, label="FAST-LIO2 3D ATE")
    rects2 = ax.bar(x - 0.5 * w, s_ate, w, color="#e67e22", edgecolor="black", lw=0.6, label="SW-SBA 3D ATE (0 LC)")
    rects3 = ax.bar(x + 0.5 * w, b_z, w, color="#95a5a6", edgecolor="black", lw=0.6, label="FAST-LIO2 Z-ATE")
    rects4 = ax.bar(x + 1.5 * w, s_z, w, color="#2980b9", edgecolor="black", lw=0.6, label="SW-SBA Z-ATE (0 LC)")
    for rects in (rects1, rects2, rects3, rects4):
        for r in rects:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(run_labels)
    ax.set_ylim(0, max(b_ate) * 1.24)
    ax.set_ylabel("Umeyama ATE RMSE (m)")
    ax.set_title("(a) 3-Run Open-Loop Consistency (Zero Loops)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # (b) Pre-Turn 0-75m Forest Trail ATE + 20m RPE
    ax = axes[1]
    b_75 = [r["base_75"] for r in multi_run_rows]
    s_75 = [r["sw_75"] for r in multi_run_rows]
    r1 = ax.bar(x - 0.18, b_75, 0.34, color="#e74c3c", edgecolor="black", lw=0.6, label="FAST-LIO2 (0-75m ATE)")
    r2 = ax.bar(x + 0.18, s_75, 0.34, color="#27ae60", edgecolor="black", lw=0.6, label="Causal SW-SBA (0-75m ATE)")
    ax.axhline(0.10, color="#2c3e50", ls="--", lw=1.2, label="0.10 m reference")
    for rects in (r1, r2):
        for r in rects:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + 0.004, f"{h:.3f}m", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(run_labels)
    ax.set_ylim(0, max(b_75) * 1.32)
    ax.set_ylabel("ATE RMSE on 0-75 m Forest Trail (m)")
    ax.set_title("(b) Pre-Turn Open-Loop Trail Accuracy (0-75 m)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # (c) XZ Side View of Start-Revisit Ground BEFORE vs AFTER Pure Open-Loop SW-SBA (ZERO LOOP CLOSURE!)
    ax = axes[2]
    if map_vis_pack is not None:
        gnd_raw, gnd_opt, map_stats = map_vis_pack
        def _sub(pts, max_n=4500):
            if len(pts) <= max_n:
                return pts
            return pts[np.linspace(0, len(pts) - 1, max_n, dtype=int)]
        if gnd_raw is not None and gnd_opt is not None:
            pe_r, pl_r = _sub(gnd_raw["pe"]), _sub(gnd_raw["pl"])
            pe_o, pl_o = _sub(gnd_opt["pe"]), _sub(gnd_opt["pl"])
            ax.scatter(pe_r[:, 0], pe_r[:, 2], s=1.5, c="#27ae60", alpha=0.35, label="Start Ground (0-18m)")
            ax.scatter(pl_r[:, 0], pl_r[:, 2], s=1.5, c="#e74c3c", alpha=0.45,
                       label=f"Raw FAST-LIO2 End (gap={map_stats['ground_gap_before_m']:.2f}m)")
            ax.scatter(pl_o[:, 0], pl_o[:, 2], s=1.8, c="#2980b9", alpha=0.55,
                       label=f"Open-Loop SW-SBA End (0 LC, gap={map_stats['ground_gap_after_m']:.2f}m)")
            ax.set_ylim(-3.4, 2.2)
    ax.set_title("(c) Side View (XZ): Double Ground Flattened (0 Loops!)", fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Z Elevation (m)")
    ax.legend(loc="lower left", fontsize=7.8, markerscale=4, framealpha=0.92)

    plt.tight_layout()
    fig2_path = os.path.join(out_dir, "openloop_ablation_and_3runs.png")
    plt.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)
    return fig1_path, fig2_path


def main():
    ap = argparse.ArgumentParser(description="Open-Loop Sliding-Window Semantic-Geometric BA Evaluation")
    ap.add_argument("--map-json", default="src/FAST_LIO/PCD/semantic/m3_semantic_map.json")
    ap.add_argument("--full-pcd", default="src/FAST_LIO/PCD/semantic/m3_semantic_full_map.pcd")
    ap.add_argument("--trunk-pcd", default="src/FAST_LIO/PCD/semantic/m3_semantic_trunks_only.pcd")
    ap.add_argument("--gt-tum", default="datasets/gt_poses/gt_1018_00.tum")
    ap.add_argument("--save-pcd-dir", default="src/FAST_LIO/PCD/semantic")
    ap.add_argument("--out-dir", default="datasets/1018_00_stereo_work/openloop_semantic_eval")
    ap.add_argument("--assets-dir", default="docs/assets/openloop")
    ap.add_argument("--single-only", action="store_true", help="Only evaluate --map-json (for custom/new bags)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.save_pcd_dir, exist_ok=True)
    gt = LeicaGroundTruth(args.gt_tum)

    cfg_default = OpenLoopSemanticConfig()
    cfg_ba_only = OpenLoopSemanticConfig(enable_verticality_prior=False, enable_ground_normal=False)

    # 1. Primary run full ablation
    payload = load_semantic_map(args.map_json)
    kfs = payload["keyframes"]
    lms = payload["landmarks"]
    raw_poses = [np.asarray(kf["T_w_imu"], dtype=np.float64) for kf in kfs]
    gnd_normals = extract_saved_ground_normals(kfs)

    print(f"=== Primary Sequence: {args.map_json} ({len(kfs)} KFs, {len(lms)} landmarks) ===")
    ev_base = evaluate_poses_vs_leica_gt(kfs, raw_poses, gt)
    m75_base = evaluate_pre_turn_segment(kfs, raw_poses, gt)

    out_ba_only = run_causal_sliding_window_openloop(kfs, ground_normals_by_kf=None, cfg=cfg_ba_only)
    ev_ba_only = evaluate_poses_vs_leica_gt(kfs, out_ba_only["smoothed_poses"], gt)
    m75_ba_only = evaluate_pre_turn_segment(kfs, out_ba_only["smoothed_poses"], gt)

    out_sw = run_causal_sliding_window_openloop(kfs, ground_normals_by_kf=gnd_normals, cfg=cfg_default)
    ev_sw_rt = evaluate_poses_vs_leica_gt(kfs, out_sw["causal_realtime_poses"], gt)
    ev_sw_sm = evaluate_poses_vs_leica_gt(kfs, out_sw["smoothed_poses"], gt)
    m75_sw_rt = evaluate_pre_turn_segment(kfs, out_sw["causal_realtime_poses"], gt)
    m75_sw_sm = evaluate_pre_turn_segment(kfs, out_sw["smoothed_poses"], gt)

    out_batch = run_batch_openloop_semantic_ba(kfs, ground_normals_by_kf=gnd_normals, cfg=cfg_default)
    ev_batch = evaluate_poses_vs_leica_gt(kfs, out_batch["poses"], gt)
    m75_batch = evaluate_pre_turn_segment(kfs, out_batch["poses"], gt)

    # Also test unified Open-Loop SW-SBA + M4 Semantic Loop Closure PGO (complementarity check!)
    loop_edges, _ = detect_semantic_loop_edges(
        payload,
        SemanticTreeRelocalizer,
        RelocConfig(),
        build_local_submaps,
        mode="pos_diam_pca",
        min_travel_gap_m=30.0,
        window_travel_m=15.0,
        stride_kf=5,
        min_edge_spacing_kf=15,
    )
    ev_unified = None
    unified_pgo_stats = {}
    if loop_edges:
        # Warm-start M4 PGO from SW-SBA smoothed poses with same loop constraints
        pgo_poses, unified_pgo_stats = optimize_pose_graph_se3(out_sw["smoothed_poses"], loop_edges, PGOConfig())
        ev_unified = evaluate_poses_vs_leica_gt(kfs, pgo_poses, gt)

    ablation_table = [
        ("0. Baseline: Pure FAST-LIO2 (Open-Loop)", ev_base["metrics"], m75_base, {}),
        ("1. Causal SW Trunk BA Only (0 LC, no Vert)", ev_ba_only["metrics"], m75_ba_only, out_ba_only["stats"]),
        ("2. Causal SW-SBA Real-Time Pose (0 LC)", ev_sw_rt["metrics"], m75_sw_rt, out_sw["stats"]),
        ("3. Causal SW-SBA Fixed-Lag Map (0 LC)", ev_sw_sm["metrics"], m75_sw_sm, out_sw["stats"]),
        ("4. Batch Open-Loop Semantic BA (0 LC)", ev_batch["metrics"], m75_batch, out_batch["stats"]),
    ]
    if ev_unified is not None:
        ablation_table.append(("5. Unified: SW-SBA + M4 Loop PGO (Closed-Loop)", ev_unified["metrics"], None, unified_pgo_stats))

    print("\n--- Component Ablation on Primary Sequence (Official Leica GT) ---")
    for name, met, m75, st in ablation_table:
        s75 = f" | 0-75m={m75['ate_rmse_m']:.3f}m" if m75 else ""
        print(
            f"  {name:46s} | ATE={met['ate_rmse_m']:.3f}m (XY={met['ate_xy_rmse_m']:.3f}, Z={met['ate_z_rmse_m']:.3f})"
            f" | end={met['start_aligned_end_drift_m']:.3f}m (dz={met['start_aligned_end_dz_m']:.3f}m)"
            f" | RPE20={met['rpe_20m_rmse_pct']:.3f}%{s75}"
        )

    # 2. Export pure open-loop smoothed trajectory & deformed PCD maps for pcl_viewer
    save_tum_poses(os.path.join(args.save_pcd_dir, "openloop_sw_trajectory.tum"), kfs, out_sw["smoothed_poses"])
    map_vis_pack = None
    map_stats = {}
    if os.path.exists(args.full_pcd) and os.path.exists(args.trunk_pcd):
        full_pts_raw, full_rgb = read_pcd_xyzrgb(args.full_pcd)
        trunk_pts_raw, trunk_rgb = read_pcd_xyzrgb(args.trunk_pcd)
        full_pts_ol, full_nn_kf = deform_point_cloud_by_keyframes(
            full_pts_raw, raw_poses, out_sw["smoothed_poses"], landmarks=lms, keyframes=kfs, is_trunk_cloud=False
        )
        trunk_pts_ol, trunk_nn_kf = deform_point_cloud_by_keyframes(
            trunk_pts_raw, raw_poses, out_sw["smoothed_poses"], landmarks=lms, keyframes=kfs, is_trunk_cloud=True
        )
        write_pcd_xyzrgb(os.path.join(args.save_pcd_dir, "openloop_sw_full_map.pcd"), full_pts_ol, full_rgb)
        write_pcd_xyzrgb(os.path.join(args.save_pcd_dir, "openloop_sw_trunks_only.pcd"), trunk_pts_ol, trunk_rgb)
        map_stats, gnd_raw, gnd_opt, _, _ = evaluate_mapping_consistency(
            full_pts_raw, full_pts_ol, full_nn_kf, trunk_pts_raw, trunk_pts_ol, trunk_nn_kf, kfs, lms
        )
        map_vis_pack = (gnd_raw, gnd_opt, map_stats)
        print(
            f"\n[Open-Loop Map Feedback (0 Loops)] Revisit double-ground gap |dz_gnd|: "
            f"{map_stats['ground_gap_before_m']:.3f} m -> {map_stats['ground_gap_after_m']:.3f} m"
        )

    # 3. Multi-run 3-trial consistency check (unless --single-only)
    multi_run_rows = []
    run_specs = [
        ("Run 1 (m3)", args.map_json),
        ("Run 2 (m45)", "src/FAST_LIO/PCD/semantic/m45_online_map.json"),
        ("Run 3 (sem)", "src/FAST_LIO/PCD/semantic/semantic_map.json"),
    ]
    if args.single_only:
        run_specs = [run_specs[0]]

    print("\n--- Multi-Run Open-Loop Consistency (Zero Loop Closure) ---")
    for label, path in run_specs:
        if not os.path.exists(path):
            continue
        if os.path.abspath(path) == os.path.abspath(args.map_json):
            r_b, r_rt, r_sm = ev_base["metrics"], ev_sw_rt["metrics"], ev_sw_sm["metrics"]
            r_75_b, r_75_s = m75_base, m75_sw_sm
            st = out_sw["stats"]
        else:
            p_i = load_semantic_map(path)
            kfs_i = p_i["keyframes"]
            raw_i = [np.asarray(kf["T_w_imu"], dtype=np.float64) for kf in kfs_i]
            g_i = extract_saved_ground_normals(kfs_i)
            r_b = evaluate_poses_vs_leica_gt(kfs_i, raw_i, gt)["metrics"]
            r_75_b = evaluate_pre_turn_segment(kfs_i, raw_i, gt)
            out_i = run_causal_sliding_window_openloop(kfs_i, ground_normals_by_kf=g_i, cfg=cfg_default)
            r_rt = evaluate_poses_vs_leica_gt(kfs_i, out_i["causal_realtime_poses"], gt)["metrics"]
            r_sm = evaluate_poses_vs_leica_gt(kfs_i, out_i["smoothed_poses"], gt)["metrics"]
            r_75_s = evaluate_pre_turn_segment(kfs_i, out_i["smoothed_poses"], gt)
            st = out_i["stats"]

        row = {
            "run_short": label,
            "path": path,
            "base_ate": r_b["ate_rmse_m"],
            "base_xy": r_b["ate_xy_rmse_m"],
            "base_z": r_b["ate_z_rmse_m"],
            "base_end": r_b["start_aligned_end_drift_m"],
            "base_dz": r_b["start_aligned_end_dz_m"],
            "base_rpe": r_b["rpe_20m_rmse_pct"],
            "base_75": r_75_b["ate_rmse_m"] if r_75_b else 0.0,
            "sw_rt_ate": r_rt["ate_rmse_m"],
            "sw_rt_z": r_rt["ate_z_rmse_m"],
            "sw_rt_dz": r_rt["start_aligned_end_dz_m"],
            "sw_ate": r_sm["ate_rmse_m"],
            "sw_xy": r_sm["ate_xy_rmse_m"],
            "sw_z": r_sm["ate_z_rmse_m"],
            "sw_end": r_sm["start_aligned_end_drift_m"],
            "sw_dz": r_sm["start_aligned_end_dz_m"],
            "sw_rpe": r_sm["rpe_20m_rmse_pct"],
            "sw_75": r_75_s["ate_rmse_m"] if r_75_s else 0.0,
            "mean_win_ms": st["mean_solve_ms"],
        }
        multi_run_rows.append(row)
        print(
            f"  {label:12s} | Base ATE={row['base_ate']:.3f}m (Z={row['base_z']:.3f}m, dz={row['base_dz']:.2f}m, 0-75m={row['base_75']:.3f}m)"
            f" -> SW-SBA ATE={row['sw_ate']:.3f}m (Z={row['sw_z']:.3f}m, dz={row['sw_dz']:.2f}m, 0-75m={row['sw_75']:.3f}m, RPE={row['sw_rpe']:.3f}%, {row['mean_win_ms']:.0f}ms/win)"
        )

    # 4. Save JSON/CSV reports & figures
    report = {
        "config": cfg_default.__dict__,
        "ablation": [
            {"name": n, "metrics": m, "pre_turn_75m": m75, "stats": st}
            for n, m, m75, st in ablation_table
        ],
        "openloop_map_consistency": map_stats,
        "multi_run": multi_run_rows,
    }
    json_path = os.path.join(args.out_dir, "openloop_semantic_results.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    csv_path = os.path.join(args.out_dir, "openloop_multi_run.csv")
    if multi_run_rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(multi_run_rows[0].keys()))
            w.writeheader()
            w.writerows(multi_run_rows)

    primary_pack = {"baseline": ev_base, "sw_rt": ev_sw_rt, "sw_sm": ev_sw_sm, "m4_closed": ev_unified}
    f1, f2 = make_openloop_figures(primary_pack, multi_run_rows, map_vis_pack, args.out_dir)
    if args.assets_dir:
        os.makedirs(args.assets_dir, exist_ok=True)
        import shutil
        shutil.copy2(f1, os.path.join(args.assets_dir, os.path.basename(f1)))
        shutil.copy2(f2, os.path.join(args.assets_dir, os.path.basename(f2)))
    print(f"\nSaved JSON: {json_path}\nSaved figures: {f1}, {f2}")


if __name__ == "__main__":
    main()
