#!/usr/bin/env python3
"""M5 Multi-Start Kidnapped-Robot Prior-Map Localization Benchmark vs Official Leica GT.

Evaluates live cold-start localization runs (`m5_s{28,48,78,95}_loc_trajectory.tum`) produced by
`localization_botanic_semantic.launch` (ZERO initial pose prior) directly against the Official
Leica RTC360 GT (`gt_1018_00.tum`) using a SINGLE global prior-map-to-GT rigid transform `T_gt_map`
(strictly NO per-run trajectory re-alignment!).
"""

import argparse
import csv
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "FAST_LIO", "scripts")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from eval_m3_reloc import LeicaGroundTruth, T_BMI088_VLP16, _quat_to_rot
from semantic_reloc import _kabsch_se3, se3_error


def load_tum(path):
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr[None, :]
    ts = arr[:, 0]
    poses = []
    for r in arr:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _quat_to_rot(r[4:8])
        T[:3, 3] = r[1:4]
        poses.append(T)
    return ts, poses


def compute_fixed_map_to_gt(m4_opt_tum, leica_gt):
    """Compute the single global rigid transform T_gt_map aligning M4 prior map (`map`) -> Leica GT."""
    ts, poses_imu = load_tum(m4_opt_tum)
    P_map, P_gt = [], []
    for t, T in zip(ts, poses_imu):
        if leica_gt.ts[0] <= t <= leica_gt.ts[-1]:
            P_map.append((T @ T_BMI088_VLP16)[:3, 3])
            P_gt.append(leica_gt.pose_at(t)[:3, 3])
    R, t_vec = _kabsch_se3(np.asarray(P_map), np.asarray(P_gt))
    T_gt_map = np.eye(4, dtype=np.float64)
    T_gt_map[:3, :3] = R
    T_gt_map[:3, 3] = t_vec
    return T_gt_map


def main():
    parser = argparse.ArgumentParser(description="Evaluate M5 live multi-start localization runs vs Leica GT")
    parser.add_argument("--eval-dir", default="datasets/1018_00_stereo_work/m5_loc_eval")
    parser.add_argument("--m4-opt-tum", default="src/FAST_LIO/PCD/semantic/m4_optimized_trajectory.tum")
    parser.add_argument("--prior-landmarks", default="src/FAST_LIO/PCD/semantic/m4_optimized_landmarks.json")
    parser.add_argument("--gt-tum", default="datasets/gt_poses/gt_1018_00.tum")
    parser.add_argument("--cases", default="s28,s48,s66,s78,s95")
    args = parser.parse_args()

    leica_gt = LeicaGroundTruth(args.gt_tum)
    T_gt_map = compute_fixed_map_to_gt(args.m4_opt_tum, leica_gt)

    with open(args.prior_landmarks, "r") as f:
        prior_lms = json.load(f)["landmarks"]

    # Also evaluate against the M4 prior map's own trajectory (map-internal localization accuracy!)
    m4_ts, m4_poses = load_tum(args.m4_opt_tum)

    def interp_m4(tq):
        idx = int(np.searchsorted(m4_ts, tq))
        idx = max(1, min(idx, len(m4_ts) - 1))
        t0, t1 = m4_ts[idx - 1], m4_ts[idx]
        a = float(np.clip((tq - t0) / max(t1 - t0, 1e-9), 0.0, 1.0))
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = (1.0 - a) * m4_poses[idx - 1][:3, 3] + a * m4_poses[idx][:3, 3]
        T[:3, :3] = m4_poses[idx][:3, :3] if a >= 0.5 else m4_poses[idx - 1][:3, :3]
        return T

    case_names = [c.strip() for c in args.cases.split(",") if c.strip()]
    case_labels = {
        "s28": "Run 1 (-s 28s, East Straight, ~0°)",
        "s48": "Run 2 (-s 48s, SE Corner, ~+90°)",
        "s66": "Run 3 (-s 66s, North/NW Entry, ~+160°)",
        "s78": "Run 4 (-s 78s, NW Corner, ~+210°)",
        "s95": "Run 5 (-s 95s, West Return, ~+270°)",
    }

    report_rows = []
    plot_tracks = []

    print("=" * 116)
    print("[M5] Multi-Start Zero-Initial-Guess Prior-Map Localization Evaluation (Fixed Global Map -> Official Leica GT)")
    print("=" * 116)
    print(
        f"{'Case':<40} | {'Lock(s/m)':>10} | {'Sem(ms)':>7} | {'InitErr(GT)':>13} | "
        f"{'MapErr Med':>10} | {'GT ATE(m)':>9} | {'GT Rot(d)':>9} | {'ICP Fit':>7}"
    )
    print("-" * 116)

    for tag in case_names:
        sum_path = os.path.join(args.eval_dir, f"m5_{tag}_loc_summary.json")
        tum_path = os.path.join(args.eval_dir, f"m5_{tag}_loc_trajectory.tum")
        with open(sum_path, "r") as f:
            summary = json.load(f)
        ts, poses_map = load_tum(tum_path)

        gt_t_errs, gt_r_errs = [], []
        map_t_errs = []
        pts_gt_world = []
        pts_loc_in_gt = []

        for t, T_map_bmi in zip(ts, poses_map):
            T_map_vlp = T_map_bmi @ T_BMI088_VLP16
            T_loc_in_gt = T_gt_map @ T_map_vlp
            T_gt = leica_gt.pose_at(t)
            te, re = se3_error(T_loc_in_gt, T_gt)
            gt_t_errs.append(te)
            gt_r_errs.append(re)
            pts_gt_world.append(T_gt[:3, 3])
            pts_loc_in_gt.append(T_loc_in_gt[:3, 3])

            T_m4_ref = interp_m4(t)
            map_t_errs.append(float(np.linalg.norm(T_map_bmi[:3, 3] - T_m4_ref[:3, 3])))

        gt_t_errs = np.asarray(gt_t_errs)
        gt_r_errs = np.asarray(gt_r_errs)
        map_t_errs = np.asarray(map_t_errs)
        info = summary["init_info"]

        row = {
            "case": tag,
            "label": case_labels.get(tag, tag),
            "localized": bool(summary["localized"]),
            "elapsed_sec_to_lock": info.get("elapsed_sec_to_lock"),
            "travel_m_to_lock": info.get("travel_m_to_lock"),
            "matched_inliers": info.get("matched_inliers"),
            "matched_prior_ids": info.get("matched_prior_ids"),
            "semantic_time_ms": info.get("semantic_time_ms"),
            "init_icp_fitness": info.get("icp_fitness"),
            "init_gt_trans_cm": round(float(gt_t_errs[0] * 100.0), 1),
            "init_gt_rot_deg": round(float(gt_r_errs[0]), 2),
            "init_map_trans_cm": round(float(map_t_errs[0] * 100.0), 1),
            "map_internal_med_cm": round(float(np.median(map_t_errs) * 100.0), 1),
            "map_internal_rmse_cm": round(float(np.sqrt(np.mean(map_t_errs ** 2)) * 100.0), 1),
            "gt_global_ate_rmse_m": round(float(np.sqrt(np.mean(gt_t_errs ** 2))), 3),
            "gt_global_ate_med_m": round(float(np.median(gt_t_errs)), 3),
            "gt_global_rot_med_deg": round(float(np.median(gt_r_errs)), 2),
            "tracked_poses": int(summary["tracked_poses"]),
            "icp_mean_fitness": summary.get("icp_mean_fitness"),
            "icp_mean_rmse_cm": summary.get("icp_mean_rmse_cm"),
        }
        report_rows.append(row)
        plot_tracks.append(
            {
                "tag": tag,
                "label": row["label"],
                "t_rel": ts - ts[0],
                "pts_loc": np.asarray(pts_loc_in_gt),
                "gt_t_errs": gt_t_errs,
                "map_t_errs": map_t_errs,
                "row": row,
            }
        )

        lock_str = f"{row['elapsed_sec_to_lock']:.1f}s/{row['travel_m_to_lock']:.1f}m"
        init_str = f"{row['init_gt_trans_cm']:.1f}cm/{row['init_gt_rot_deg']:.1f}d"
        print(
            f"{row['label']:<40} | {lock_str:>10} | {row['semantic_time_ms']:6.2f} | {init_str:>13} | "
            f"{row['map_internal_med_cm']:8.1f}cm | {row['gt_global_ate_rmse_m']:8.3f}m | "
            f"{row['gt_global_rot_med_deg']:8.2f}d | {row['icp_mean_fitness']:7.3f}"
        )

    # Generate publication-ready M5 figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=160)

    # Left: Prior map landmarks + Leica GT full loop + all 4 kidnapped cold-start tracks
    ax1.plot(leica_gt.p[:, 0], leica_gt.p[:, 1], "k-", lw=2.2, alpha=0.75, label="Official Leica GT Loop (115.2 m)", zorder=2)
    lm_pts_map = np.array([l["p0_dbh"] for l in prior_lms], dtype=np.float64)
    lm_pts_gt = (T_gt_map[:3, :3] @ lm_pts_map.T).T + T_gt_map[:3, 3]
    ax1.scatter(lm_pts_gt[:, 0], lm_pts_gt[:, 1], s=42, c="#1abc9c", alpha=0.7, edgecolors="#0e6251", lw=0.6,
                label="42 Prior Tree Landmarks (M4 Map)", zorder=3)

    track_colors = ["#e74c3c", "#f39c12", "#16a085", "#8e44ad", "#2980b9"]
    for idx, trk in enumerate(plot_tracks):
        c = track_colors[idx % len(track_colors)]
        pts = trk["pts_loc"]
        r = trk["row"]
        ax1.plot(pts[:, 0], pts[:, 1], "-", color=c, lw=3.0, zorder=5,
                 label=f"{r['case'].upper()}: Lock {r['elapsed_sec_to_lock']:.1f}s | MapErr {r['map_internal_med_cm']:.1f}cm | GT {r['gt_global_ate_rmse_m']:.2f}m")
        ax1.scatter(pts[0, 0], pts[0, 1], s=140, c=c, marker="*", edgecolors="black", lw=0.9, zorder=6)

    ax1.set_title(f"(a) {len(plot_tracks)}-Start Zero-Prior Kidnapped-Robot Localization on Prior Map", fontweight="bold")
    ax1.set_xlabel("X (m) [Leica GT World]")
    ax1.set_ylabel("Y (m) [Leica GT World]")
    ax1.axis("equal")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=8.2, framealpha=0.92)

    # Right: Per-frame localization error (within M4 prior map & vs Leica GT) for the 3 long tracked runs
    for idx, trk in enumerate(plot_tracks):
        if len(trk["t_rel"]) < 10:
            continue
        c = track_colors[idx % len(track_colors)]
        r = trk["row"]
        ax2.plot(trk["t_rel"], trk["map_t_errs"] * 100.0, "-", color=c, lw=2.2,
                 label=f"{r['case'].upper()} vs Prior Map (Med {r['map_internal_med_cm']:.1f} cm, ICP Fit {r['icp_mean_fitness']:.2f})")
        ax2.plot(trk["t_rel"], trk["gt_t_errs"] * 100.0, "--", color=c, lw=1.4, alpha=0.65,
                 label=f"{r['case'].upper()} vs Official Leica GT (RMSE {r['gt_global_ate_rmse_m']*100:.1f} cm)")

    ax2.set_title("(b) Continuous Localization Accuracy After Zero-Prior Lock", fontweight="bold")
    ax2.set_xlabel("Time Since Zero-Prior Relocalization Lock (s)")
    ax2.set_ylabel("3D Global Position Error (cm)")
    ax2.set_ylim(0, 75)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    plt.tight_layout()
    fig_path = os.path.join(args.eval_dir, "m5_kidnapped_localization_eval.png")
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    json_path = os.path.join(args.eval_dir, "m5_localization_results.json")
    with open(json_path, "w") as f:
        json.dump({"runs": report_rows}, f, indent=2)

    csv_path = os.path.join(args.eval_dir, "m5_localization_table.csv")
    with open(csv_path, "w", newline="") as f:
        fields = [
            "case", "label", "elapsed_sec_to_lock", "travel_m_to_lock", "matched_inliers",
            "semantic_time_ms", "init_map_trans_cm", "init_gt_trans_cm", "init_gt_rot_deg",
            "map_internal_med_cm", "gt_global_ate_rmse_m", "gt_global_rot_med_deg",
            "tracked_poses", "icp_mean_fitness", "icp_mean_rmse_cm",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in report_rows:
            w.writerow({k: r[k] for k in fields})

    print(f"\nSaved M5 evaluation outputs:\n  - {json_path}\n  - {csv_path}\n  - {fig_path}")


if __name__ == "__main__":
    main()
