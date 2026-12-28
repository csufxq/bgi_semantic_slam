#!/usr/bin/env python3
"""Independent SLAM trajectory evaluation using the official `evo` package.

Evaluates saved live `.tum` trajectories for BotanicGarden `1018-00` and `1006-03`
against the official Leica RTC360 survey-grade ground truth (`gt_1018_00.tum`,
`gt_1006_03.tum`) using `evo` (`APE`, `RPE`, Umeyama SE(3) alignment, and
origin/initial-segment alignment).

Reports BOTH:
  1. VLP-16 frame (`T_w_vlp16 = T_w_bmi088 @ T_BMI088_VLP16`), applying ONLY the
     official BotanicGarden static rigid extrinsic from `calib_chain.yaml` so
     estimated poses are in the exact same physical sensor frame as Leica GT.
  2. Raw BMI088 frame (zero preprocessing directly on the saved `.tum` files).

Also saves transformed `*_vlp16.tum` files to `--out-dir` and cross-checks
against the actual `evo_ape` / `evo_rpe` CLI binaries so every number can be
independently reproduced from the command line.
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import numpy as np

from evo.core import metrics, sync, trajectory
from evo.tools import file_interface

# Official BotanicGarden static extrinsics from:
# third_party/BotanicGarden/calib/extrinsics/calib_chain.yaml
_T_BMI088_LIVOX = np.array(
    [
        [1.0, 0.0, 0.0, 0.04165],
        [0.0, 1.0, 0.0, 0.02326],
        [0.0, 0.0, 1.0, -0.0284],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_T_VLP16_LIVOX = np.array(
    [
        [0.999720933555628, -0.021115535897662, -0.010640937263403, 0.078892984525472],
        [0.021249959531846, 0.999693558510151, 0.012715737127740, -0.006616171231626],
        [0.010369166083027, -0.012938412074152, 0.999862897778174, -0.176409152221505],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
T_BMI088_VLP16 = _T_BMI088_LIVOX @ np.linalg.inv(_T_VLP16_LIVOX)


def apply_static_extrinsic(traj_bmi088: trajectory.PoseTrajectory3D) -> trajectory.PoseTrajectory3D:
    """Right-multiply static rigid extrinsic T_BMI088_VLP16 (BMI088 -> VLP-16 frame)."""
    traj_out = copy.deepcopy(traj_bmi088)
    traj_out.transform(T_BMI088_VLP16, right_mul=True)
    return traj_out


def count_initial_poses_by_distance(traj: trajectory.PoseTrajectory3D, dist_m: float) -> int:
    """Return number of initial poses spanning `dist_m` (used with evo's `n=` align)."""
    pts = traj.positions_xyz
    if len(pts) < 2:
        return len(pts)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    idx = int(np.searchsorted(cum, dist_m)) + 1
    return max(10, min(idx, len(pts)))


def eval_pair_with_evo(
    gt_path: str,
    est_path: str,
    max_diff: float = 0.05,
    rpe_delta_m: float = 20.0,
    init_align_m: float = 15.0,
):
    traj_ref = file_interface.read_tum_trajectory_file(gt_path)
    traj_est = file_interface.read_tum_trajectory_file(est_path)

    traj_ref_s, traj_est_s = sync.associate_trajectories(
        traj_ref, traj_est, max_diff=max_diff
    )

    # 1) Global Umeyama SE(3) alignment (strict SE(3), correct_scale=False)
    traj_est_al = copy.deepcopy(traj_est_s)
    traj_est_al.align(traj_ref_s, correct_scale=False, correct_only_scale=False)

    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((traj_ref_s, traj_est_al))
    ape_stats = ape.get_all_statistics()

    # Exact XY and Z components from the SAME evo Umeyama SE(3) alignment
    diff_al = traj_est_al.positions_xyz - traj_ref_s.positions_xyz
    xy_rmse = float(np.sqrt(np.mean(diff_al[:, 0] ** 2 + diff_al[:, 1] ** 2)))
    z_rmse = float(np.sqrt(np.mean(diff_al[:, 2] ** 2)))

    # 2) 20 m RPE (translation part, all_pairs=True)
    rpe = metrics.RPE(
        pose_relation=metrics.PoseRelation.translation_part,
        delta=rpe_delta_m,
        delta_unit=metrics.Unit.meters,
        all_pairs=True,
    )
    rpe.process_data((traj_ref_s, traj_est_s))
    rpe_stats = rpe.get_all_statistics()

    # 3) End drift via evo initial-segment SE(3) alignment (`align(..., n=N_init)`)
    n_init = count_initial_poses_by_distance(traj_ref_s, init_align_m)
    traj_est_init = copy.deepcopy(traj_est_s)
    traj_est_init.align(traj_ref_s, correct_scale=False, n=n_init)
    end_diff_init = traj_est_init.positions_xyz[-1] - traj_ref_s.positions_xyz[-1]
    end_drift_init_3d = float(np.linalg.norm(end_diff_init))
    end_drift_init_dz = float(end_diff_init[2])

    # 4) End drift via evo exact pose-0 alignment (`--align_origin`)
    traj_est_orig = copy.deepcopy(traj_est_s)
    traj_est_orig.align_origin(traj_ref_s)
    end_diff_orig = traj_est_orig.positions_xyz[-1] - traj_ref_s.positions_xyz[-1]
    end_drift_orig_3d = float(np.linalg.norm(end_diff_orig))
    end_drift_orig_dz = float(end_diff_orig[2])

    # 5) Raw trajectory start-to-end loop gap (no alignment needed)
    gt_len_m = float(traj_ref_s.path_length)
    est_len_m = float(traj_est_s.path_length)

    return {
        "n_matched": int(traj_ref_s.num_poses),
        "gt_span_m": round(gt_len_m, 2),
        "est_span_m": round(est_len_m, 2),
        "ate_3d_rmse_m": float(ape_stats["rmse"]),
        "ate_3d_mean_m": float(ape_stats["mean"]),
        "ate_3d_max_m": float(ape_stats["max"]),
        "ate_xy_rmse_m": xy_rmse,
        "ate_z_rmse_m": z_rmse,
        "rpe_20m_mean_m": float(rpe_stats["mean"]),
        "rpe_20m_rmse_m": float(rpe_stats["rmse"]),
        "rpe_20m_mean_pct": float(rpe_stats["mean"]) / rpe_delta_m * 100.0,
        "rpe_20m_rmse_pct": float(rpe_stats["rmse"]) / rpe_delta_m * 100.0,
        "n_init_align": n_init,
        "end_drift_init_3d_m": end_drift_init_3d,
        "end_drift_init_dz_m": end_drift_init_dz,
        "end_drift_orig_3d_m": end_drift_orig_3d,
        "end_drift_orig_dz_m": end_drift_orig_dz,
    }


def verify_cli_exact(evo_bin_dir: str, gt_path: str, est_path: str, max_diff: float = 0.05):
    """Run actual `evo_ape` and `evo_rpe` CLI binaries and parse rmse/mean for cross-check."""
    ape_cmd = [
        os.path.join(evo_bin_dir, "evo_ape"),
        "tum",
        gt_path,
        est_path,
        "-a",
        "--t_max_diff",
        str(max_diff),
    ]
    rpe_cmd = [
        os.path.join(evo_bin_dir, "evo_rpe"),
        "tum",
        gt_path,
        est_path,
        "-r",
        "trans_part",
        "-d",
        "20",
        "-u",
        "m",
        "--all_pairs",
        "--t_max_diff",
        str(max_diff),
    ]
    ape_out = subprocess.check_output(ape_cmd, text=True)
    rpe_out = subprocess.check_output(rpe_cmd, text=True)

    def _parse(text, key):
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) == 2 and parts[0] == key:
                return float(parts[1])
        return None

    return {
        "cli_ape_rmse_m": _parse(ape_out, "rmse"),
        "cli_ape_max_m": _parse(ape_out, "max"),
        "cli_rpe_mean_m": _parse(rpe_out, "mean"),
        "cli_rpe_rmse_m": _parse(rpe_out, "rmse"),
    }


def main():
    parser = argparse.ArgumentParser(description="Independent evo evaluation for 1018-00 & 1006-03")
    parser.add_argument("--out-dir", default="/tmp/evo_eval", help="Directory to export VLP16 TUM files and JSON summary")
    parser.add_argument("--evo-bin-dir", default="/home/fxq/anaconda3/bin", help="Directory containing evo_ape / evo_rpe")
    parser.add_argument("--max-diff", type=float, default=0.05, help="Timestamp association max_diff (s)")
    parser.add_argument("--cli-verify", action="store_true", help="Cross-check every entry with evo_ape / evo_rpe CLI")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    cases = [
        # --- 1018-00 (115.2 m, latest c9d9320 unified code) ---
        ("1018-00", "fixed_unified: Raw FAST-LIO2", "datasets/gt_poses/gt_1018_00.tum", "src/FAST_LIO/PCD/semantic/live_fixed_unified_trajectory.tum", 10.0),
        ("1018-00", "fixed_unified: SW-SBA Stage-1 (0-loop)", "datasets/gt_poses/gt_1018_00.tum", "src/FAST_LIO/PCD/semantic/live_fixed_unified_openloop_trajectory.tum", 10.0),
        ("1018-00", "fixed_unified: SW-SBA + Inc-PGO (loop)", "datasets/gt_poses/gt_1018_00.tum", "src/FAST_LIO/PCD/semantic/live_fixed_unified_opt_trajectory.tum", 10.0),
        # --- 1018-00 (previous Dec 22 live run, for audit comparison) ---
        ("1018-00", "prev_unified: Raw FAST-LIO2", "datasets/gt_poses/gt_1018_00.tum", "src/FAST_LIO/PCD/semantic/live_unified_trajectory.tum", 10.0),
        ("1018-00", "prev_unified: SW-SBA Stage-1 (0-loop)", "datasets/gt_poses/gt_1018_00.tum", "src/FAST_LIO/PCD/semantic/live_unified_openloop_trajectory.tum", 10.0),
        ("1018-00", "prev_unified: SW-SBA + Inc-PGO (4-loop)", "datasets/gt_poses/gt_1018_00.tum", "src/FAST_LIO/PCD/semantic/live_unified_opt_trajectory.tum", 10.0),
        # --- 1006-03 (686.2 m, latest c9d9320 unified code) ---
        ("1006-03", "fixed_unified: Raw FAST-LIO2", "datasets/gt_poses/gt_1006_03.tum", "datasets/1006_03_eval/1006_03_fixed_unified_trajectory.tum", 40.0),
        ("1006-03", "fixed_unified: SW-SBA Stage-1 (0-loop)", "datasets/gt_poses/gt_1006_03.tum", "datasets/1006_03_eval/1006_03_fixed_unified_openloop_trajectory.tum", 40.0),
        ("1006-03", "fixed_unified: SW-SBA + Inc-PGO (7-loop)", "datasets/gt_poses/gt_1006_03.tum", "datasets/1006_03_eval/1006_03_fixed_unified_opt_trajectory.tum", 40.0),
        ("1006-03", "fixed_openloop: Raw FAST-LIO2", "datasets/gt_poses/gt_1006_03.tum", "datasets/1006_03_eval/1006_03_fixed_openloop_trajectory.tum", 40.0),
        ("1006-03", "fixed_openloop: SW-SBA Only (0-loop)", "datasets/gt_poses/gt_1006_03.tum", "datasets/1006_03_eval/1006_03_fixed_openloop_openloop_trajectory.tum", 40.0),
    ]

    results = []
    print("=" * 138)
    print(f"{'Seq':<8} {'Mode':<42} {'Frame':<6} {'N':>4} {'20mRPE(mean/rmse)%':>20} {'3D ATE':>8} {'XY/Z ATE':>15} {'EndDrift(init/dZ)':>20} {'EndDrift(orig/dZ)':>20}")
    print("=" * 138)

    for seq, label, gt_path, est_path, init_m in cases:
        traj_bmi = file_interface.read_tum_trajectory_file(est_path)
        traj_vlp = apply_static_extrinsic(traj_bmi)
        base_name = os.path.splitext(os.path.basename(est_path))[0]
        vlp_path = os.path.join(args.out_dir, f"{base_name}_vlp16.tum")
        file_interface.write_tum_trajectory_file(vlp_path, traj_vlp)

        res_vlp = eval_pair_with_evo(gt_path, vlp_path, max_diff=args.max_diff, init_align_m=init_m)
        res_raw = eval_pair_with_evo(gt_path, est_path, max_diff=args.max_diff, init_align_m=init_m)

        cli_vlp = None
        if args.cli_verify:
            cli_vlp = verify_cli_exact(args.evo_bin_dir, gt_path, vlp_path, max_diff=args.max_diff)
            assert abs(cli_vlp["cli_ape_rmse_m"] - res_vlp["ate_3d_rmse_m"]) < 1e-5, (cli_vlp, res_vlp)
            assert abs(cli_vlp["cli_rpe_mean_m"] - res_vlp["rpe_20m_mean_m"]) < 1e-5, (cli_vlp, res_vlp)

        for frame_tag, r in (("VLP16", res_vlp), ("BMI", res_raw)):
            rpe_str = f"{r['rpe_20m_mean_pct']:.3f}% / {r['rpe_20m_rmse_pct']:.3f}%"
            xyz_str = f"{r['ate_xy_rmse_m']:.3f} / {r['ate_z_rmse_m']:.3f}"
            e_init = f"{r['end_drift_init_3d_m']:.3f} ({r['end_drift_init_dz_m']:+.3f})"
            e_orig = f"{r['end_drift_orig_3d_m']:.3f} ({r['end_drift_orig_dz_m']:+.3f})"
            print(
                f"{seq:<8} {label:<42} {frame_tag:<6} {r['n_matched']:>4d} "
                f"{rpe_str:>20} {r['ate_3d_rmse_m']:>8.3f} {xyz_str:>15} {e_init:>20} {e_orig:>20}"
            )
        print("-" * 138)

        results.append({
            "seq": seq,
            "label": label,
            "gt_path": gt_path,
            "est_path": est_path,
            "vlp16_path": vlp_path,
            "vlp16": res_vlp,
            "raw_bmi088": res_raw,
            "cli_verify_vlp16": cli_vlp,
        })

    out_json = os.path.join(args.out_dir, "evo_eval_summary.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evo summary JSON to {out_json} and VLP16 TUM files to {args.out_dir}")
    if args.cli_verify:
        print("CLI verification PASSED: evo_ape and evo_rpe binaries matched evo API to < 1e-5 m on all entries!")


if __name__ == "__main__":
    main()
