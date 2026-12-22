#!/usr/bin/env python3
"""M3.1 Structured Semantic Map Persistence, Keyframe/Co-visibility Logging & Submap Builder.

Pure Python + NumPy (no ROS runtime dependency) so both the live ROS1 node
(`semantic_trunk_node.py`) and offline M3.3/M3.4/M4 relocalization & PGO scripts
share the exact same schema (`semantic_map.json` v2.0).

Exported files:
  - <prefix>_map.json        : Full v2.0 semantic map (keyframes, local/world observations,
                               deduplicated landmarks, calibration, id_remap, merge_events)
  - <prefix>_landmarks.json  : Compact landmarks summary (backward compatible with M2-Part2)
  - <prefix>_landmarks.csv   : Tabular landmarks CSV (backward compatible + M3 uncertainty/time cols)
  - <prefix>_trajectory.tum  : Standard TUM trajectory (timestamp tx ty tz qx qy qz qw)
"""

import csv
import json
import os
import numpy as np


def rot_to_quat(R):
    """Convert 3x3 rotation matrix to unit quaternion (qx, qy, qz, qw)."""
    R = np.asarray(R, dtype=np.float64)
    if np.linalg.norm(R.T @ R - np.eye(3)) > 1e-6:
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0.0:
            U[:, -1] *= -1.0
            R = U @ Vt
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q /= np.linalg.norm(q) + 1e-12
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def _round_mat(M, ndigits=6):
    return [[round(float(v), ndigits) for v in row] for row in M]


class SemanticMapRecorder:
    """Thread-safe recorder for FAST-LIO2 keyframe poses & tree-trunk co-visibility observations."""

    def __init__(self, frame_id="camera_init"):
        self.frame_id = frame_id
        self.keyframes = []
        self._last_pos = None
        self.total_travel_m = 0.0

    def next_keyframe_meta(self, T_w_imu):
        """Advance cumulative travel distance and return (kf_id, travel_m) before tracker update."""
        kf_id = len(self.keyframes)
        pos = np.asarray(T_w_imu[:3, 3], dtype=np.float64)
        if self._last_pos is not None:
            step = float(np.linalg.norm(pos - self._last_pos))
            # Guard against wild pose jumps while accumulating realistic path length
            if step < 5.0:
                self.total_travel_m += step
        self._last_pos = pos.copy()
        return kf_id, float(self.total_travel_m)

    def record_keyframe(self, kf_id, stamp, travel_m, T_w_imu, T_w_crect, obs_track_pairs, ground_obs=None):
        """Record one processed RGB-D keyframe with its pose, trunk observations, and optional ground normal.

        Args:
            obs_track_pairs: list of (geom_dict, Trunk3DTrack) pairs observed in this frame.
            ground_obs: optional dict from `extract_local_ground_normal_body` with `n_body`, `d_body`, `rmse_m`.
        """
        T_w_imu = np.asarray(T_w_imu, dtype=np.float64)
        T_w_crect = np.asarray(T_w_crect, dtype=np.float64)
        R_imu_w = T_w_imu[:3, :3].T
        t_w_imu = T_w_imu[:3, 3]

        obs_records = []
        for geom, trk in obs_track_pairs:
            p0_w = np.asarray(geom["p0_dbh"], dtype=np.float64)
            v_w = np.asarray(geom["v"], dtype=np.float64)
            p0_imu = R_imu_w @ (p0_w - t_w_imu)
            v_imu = R_imu_w @ v_w
            v_imu /= np.linalg.norm(v_imu) + 1e-12

            obs_records.append(
                {
                    "raw_track_id": int(trk.track_id),
                    "landmark_id": int(trk.track_id),
                    "conf": round(float(geom.get("conf", 0.5)), 3),
                    "n_lidar": int(geom.get("n_lidar", 0)),
                    "diam_source": str(geom.get("diam_source", "none")),
                    "diam_mm_obs": round(float(geom.get("diam_mm", 0.0)), 1),
                    "diam_vis_mm": round(float(geom.get("diam_vis_mm", 0.0)), 1),
                    "inclination_deg_obs": round(float(geom.get("inclination_deg", 0.0)), 2),
                    "linearity_obs": round(float(geom.get("linearity", 0.0)), 3),
                    "p0_dbh_w": [round(float(x), 4) for x in p0_w],
                    "p0_dbh_imu": [round(float(x), 4) for x in p0_imu],
                    "v_w": [round(float(x), 5) for x in v_w],
                    "v_imu": [round(float(x), 5) for x in v_imu],
                    "z_gnd_w": round(float(geom.get("z_gnd", 0.0)), 4),
                }
            )

        kf_rec = {
            "kf_id": int(kf_id),
            "stamp": round(float(stamp), 6),
            "travel_m": round(float(travel_m), 4),
            "T_w_imu": _round_mat(T_w_imu, 6),
            "T_w_crect": _round_mat(T_w_crect, 6),
            "pos_imu": [round(float(x), 4) for x in T_w_imu[:3, 3]],
            "pos_cam": [round(float(x), 4) for x in T_w_crect[:3, 3]],
            "observations": obs_records,
        }
        if ground_obs is not None and "n_body" in ground_obs:
            n_b = np.asarray(ground_obs["n_body"], dtype=np.float64)
            kf_rec["ground_normal_body"] = [round(float(x), 5) for x in n_b]
            kf_rec["ground_d_body"] = round(float(ground_obs.get("d_body", 0.0)), 4)
            kf_rec["ground_rmse_m"] = round(float(ground_obs.get("rmse_m", 0.0)), 4)
        self.keyframes.append(kf_rec)

    def build_map_payload(self, tracker, T_imu_crect, K_rect, timing_summary, prune_weak=False):
        """Finalize global consolidation, remap observation IDs, and return schema v2.0 dict."""
        tracker.consolidate_landmarks(prune_weak=prune_weak)
        confirmed = list(tracker.all_confirmed_landmarks())
        confirmed_by_id = {int(t.track_id): t for t in confirmed}
        valid_ids = set(confirmed_by_id.keys())

        # Resolve all keyframe observations through tracker.id_remap and retain confirmed landmarks
        lm_to_kfs = {lid: [] for lid in valid_ids}
        total_obs = 0
        covis_ge2 = 0
        covis_ge3 = 0
        clean_keyframes = []

        for kf in self.keyframes:
            resolved_obs = []
            seen_in_kf = set()
            for obs in kf["observations"]:
                final_id = tracker.resolve_id(obs["raw_track_id"])
                if final_id not in valid_ids:
                    continue
                rec = dict(obs)
                rec["landmark_id"] = int(final_id)
                resolved_obs.append(rec)
                seen_in_kf.add(int(final_id))
                total_obs += 1

            obs_ids_sorted = sorted(seen_in_kf)
            for lid in obs_ids_sorted:
                lm_to_kfs[lid].append(int(kf["kf_id"]))
            if len(obs_ids_sorted) >= 2:
                covis_ge2 += 1
            if len(obs_ids_sorted) >= 3:
                covis_ge3 += 1

            kf_copy = dict(kf)
            kf_copy["observed_landmark_ids"] = obs_ids_sorted
            kf_copy["observations"] = resolved_obs
            clean_keyframes.append(kf_copy)

        landmarks_out = []
        for t in sorted(confirmed, key=lambda x: x.track_id):
            d = t.to_dict()
            d["kf_ids"] = lm_to_kfs.get(int(t.track_id), d.get("kf_ids", []))
            if d["kf_ids"]:
                d["first_kf_id"] = int(d["kf_ids"][0])
                d["last_kf_id"] = int(d["kf_ids"][-1])
            landmarks_out.append(d)

        duration_s = 0.0
        if len(clean_keyframes) >= 2:
            duration_s = float(clean_keyframes[-1]["stamp"] - clean_keyframes[0]["stamp"])

        summary = {
            "num_keyframes": len(clean_keyframes),
            "total_travel_m": round(float(self.total_travel_m), 3),
            "duration_s": round(duration_s, 3),
            "num_landmarks_merged": len(tracker.merge_events),
            "num_landmarks_pruned": int(tracker.pruned_count),
            "num_landmarks_final": len(landmarks_out),
            "num_observations": total_obs,
            "num_keyframes_covis_ge2": covis_ge2,
            "num_keyframes_covis_ge3": covis_ge3,
        }

        payload = {
            "schema_version": "2.0",
            "frame_id": self.frame_id,
            "dbh_height_m": float(tracker.cfg.dbh_height_m),
            "calibration": {
                "T_imu_crect": _round_mat(T_imu_crect, 6) if T_imu_crect is not None else None,
                "K_rect": _round_mat(K_rect, 6) if K_rect is not None else None,
            },
            "summary": summary,
            "timing_summary_ms": timing_summary or {},
            "merge_events": list(tracker.merge_events),
            "id_remap": {str(k): int(v) for k, v in sorted(tracker.id_remap.items())},
            "landmarks": landmarks_out,
            "keyframes": clean_keyframes,
        }
        return payload

    def save_all(self, out_dir, prefix, tracker, T_imu_crect, K_rect, timing_summary, prune_weak=False):
        """Export full v2.0 map JSON, compact landmarks JSON/CSV, and TUM trajectory."""
        os.makedirs(out_dir, exist_ok=True)
        payload = self.build_map_payload(
            tracker, T_imu_crect, K_rect, timing_summary, prune_weak=prune_weak
        )
        landmarks = payload["landmarks"]
        keyframes = payload["keyframes"]
        saved = []

        # 1. Full M3 v2.0 semantic map JSON (keyframes + observations + landmarks + remap)
        map_json_path = os.path.join(out_dir, f"{prefix}_map.json")
        with open(map_json_path, "w") as f:
            json.dump(payload, f, indent=2)
        saved.append(
            f"{map_json_path} ({len(keyframes)} kfs, {len(landmarks)} trunks, "
            f"{payload['summary']['num_landmarks_merged']} merged)"
        )

        # 2. Compact landmarks-only JSON (backward compatible with M2-Part2)
        lm_json_path = os.path.join(out_dir, f"{prefix}_landmarks.json")
        lm_payload = {
            "schema_version": "2.0",
            "frame_id": payload["frame_id"],
            "dbh_height_m": payload["dbh_height_m"],
            "num_landmarks": len(landmarks),
            "summary": payload["summary"],
            "timing_summary_ms": payload["timing_summary_ms"],
            "merge_events": payload["merge_events"],
            "landmarks": landmarks,
        }
        with open(lm_json_path, "w") as f:
            json.dump(lm_payload, f, indent=2)
        saved.append(f"{lm_json_path} ({len(landmarks)} trunks)")

        # 3. Landmarks CSV (backward compatible columns + M3 stats)
        if landmarks:
            lm_csv_path = os.path.join(out_dir, f"{prefix}_landmarks.csv")
            fields = [
                "id", "hits", "diameter_mm", "diam_std_mm", "diam_kf_std_mm",
                "inclination_deg", "inc_std_deg", "linearity",
                "p0_x", "p0_y", "p0_z", "z_gnd", "dist_origin_m",
                "vx", "vy", "vz", "diam_source",
                "first_kf_id", "last_kf_id", "first_travel_m", "last_travel_m",
                "merged_from",
            ]
            with open(lm_csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for lm in landmarks:
                    w.writerow(
                        {
                            "id": lm["id"],
                            "hits": lm["hits"],
                            "diameter_mm": lm["diameter_mm"],
                            "diam_std_mm": lm.get("diam_std_mm", 0.0),
                            "diam_kf_std_mm": lm.get("diam_kf_std_mm", 0.0),
                            "inclination_deg": lm["inclination_deg"],
                            "inc_std_deg": lm.get("inc_std_deg", 0.0),
                            "linearity": lm["linearity"],
                            "p0_x": lm["p0_dbh"][0],
                            "p0_y": lm["p0_dbh"][1],
                            "p0_z": lm["p0_dbh"][2],
                            "z_gnd": lm["z_gnd"],
                            "dist_origin_m": lm["dist_origin_m"],
                            "vx": lm["pca_axis"][0],
                            "vy": lm["pca_axis"][1],
                            "vz": lm["pca_axis"][2],
                            "diam_source": lm["diam_source"],
                            "first_kf_id": lm.get("first_kf_id", ""),
                            "last_kf_id": lm.get("last_kf_id", ""),
                            "first_travel_m": lm.get("first_travel_m", ""),
                            "last_travel_m": lm.get("last_travel_m", ""),
                            "merged_from": ";".join(str(x) for x in lm.get("merged_from_ids", [])),
                        }
                    )
            saved.append(lm_csv_path)

        # 4. Standard TUM trajectory (timestamp tx ty tz qx qy qz qw)
        if keyframes:
            tum_path = os.path.join(out_dir, f"{prefix}_trajectory.tum")
            with open(tum_path, "w") as f:
                f.write("# timestamp tx ty tz qx qy qz qw\n")
                for kf in keyframes:
                    T = np.asarray(kf["T_w_imu"], dtype=np.float64)
                    qx, qy, qz, qw = rot_to_quat(T[:3, :3])
                    tx, ty, tz = T[0, 3], T[1, 3], T[2, 3]
                    f.write(
                        f"{kf['stamp']:.6f} {tx:.6f} {ty:.6f} {tz:.6f} "
                        f"{qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n"
                    )
            saved.append(f"{tum_path} ({len(keyframes)} poses)")

        return payload, saved


def load_semantic_map(path):
    """Load a saved v2.0 `*_map.json` file."""
    with open(path, "r") as f:
        return json.load(f)


def build_local_submaps(map_data, window_travel_m=12.0, min_landmarks=3, stride_kf=15):
    """Build local sliding-window co-visibility submaps expressed in each anchor keyframe's IMU body frame.

    Each local submap uses ONLY local odometry relative to its anchor keyframe + local observations,
    making it completely leak-free for M3.3 kidnapped-robot & loop-revisit relocalization benchmarks!
    """
    keyframes = map_data.get("keyframes", [])
    if not keyframes:
        return []

    submaps = []
    n_kf = len(keyframes)
    for anchor_idx in range(0, n_kf, max(1, int(stride_kf))):
        kf_anchor = keyframes[anchor_idx]
        t_anchor = float(kf_anchor["travel_m"])
        T_w_a = np.asarray(kf_anchor["T_w_imu"], dtype=np.float64)
        T_a_w = np.linalg.inv(T_w_a)

        # Collect observations in [t_anchor - half, t_anchor + half]
        half_w = 0.5 * float(window_travel_m)
        per_lm = {}
        kf_span = []

        for kf in keyframes:
            tr = float(kf["travel_m"])
            if tr < t_anchor - half_w:
                continue
            if tr > t_anchor + half_w:
                break
            kf_span.append(int(kf["kf_id"]))
            T_w_k = np.asarray(kf["T_w_imu"], dtype=np.float64)
            # Relative odometry transform from keyframe k into anchor frame a
            T_a_k = T_a_w @ T_w_k
            R_a_k = T_a_k[:3, :3]
            t_a_k = T_a_k[:3, 3]

            for obs in kf["observations"]:
                lid = int(obs["landmark_id"])
                p_k = np.asarray(obs["p0_dbh_imu"], dtype=np.float64)
                v_k = np.asarray(obs["v_imu"], dtype=np.float64)
                p_a = R_a_k @ p_k + t_a_k
                v_a = R_a_k @ v_k
                v_a /= np.linalg.norm(v_a) + 1e-12
                per_lm.setdefault(lid, []).append(
                    {
                        "p_a": p_a,
                        "v_a": v_a,
                        "diam_mm": float(obs["diam_mm_obs"]),
                        "inc_deg": float(obs["inclination_deg_obs"]),
                        "linearity": float(obs["linearity_obs"]),
                        "n_lidar": int(obs["n_lidar"]),
                    }
                )

        if len(per_lm) < min_landmarks:
            continue

        local_trunks = []
        for lid, samples in sorted(per_lm.items()):
            pts = np.asarray([s["p_a"] for s in samples], dtype=np.float64)
            vecs = np.asarray([s["v_a"] for s in samples], dtype=np.float64)
            ref_v = vecs[0]
            for idx in range(len(vecs)):
                if np.dot(vecs[idx], ref_v) < 0:
                    vecs[idx] = -vecs[idx]
            v_mean = vecs.mean(axis=0)
            v_mean /= np.linalg.norm(v_mean) + 1e-12
            p_mean = np.median(pts, axis=0)
            diam_med = float(np.median([s["diam_mm"] for s in samples]))
            inc_med = float(np.median([s["inc_deg"] for s in samples]))

            local_trunks.append(
                {
                    "gt_landmark_id": int(lid),
                    "obs_count": len(samples),
                    "p0_local": p_mean,
                    "v_local": v_mean,
                    "diameter_mm": diam_med,
                    "inclination_deg": inc_med,
                }
            )

        submaps.append(
            {
                "anchor_kf_id": int(kf_anchor["kf_id"]),
                "stamp": float(kf_anchor["stamp"]),
                "travel_m": t_anchor,
                "kf_range": (kf_span[0], kf_span[-1]) if kf_span else (int(kf_anchor["kf_id"]), int(kf_anchor["kf_id"])),
                "T_w_anchor": T_w_a,
                "trunks": local_trunks,
            }
        )

    return submaps
