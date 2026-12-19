#!/usr/bin/env python3
"""Rebuild a complete, uniformly dense M4 optimized prior map PCD from the raw bag + M4 optimized trajectory.

Fast binary unpacker for `livox_ros_driver/CustomMsg` (~5-10 seconds for the full 1124-scan bag!).
Verifies alignment against the dense East section of the existing M4 map before overwriting.
"""

import argparse
import os
import struct
import time
import numpy as np
from scipy.spatial import cKDTree
import yaml
import rosbag


CUSTOM_PT_DTYPE = np.dtype(
    [
        ("offset_time", "<u4"),
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("reflectivity", "u1"),
        ("tag", "u1"),
        ("line", "u1"),
    ]
)


def unpack_livox_custom_msg_raw(raw_bytes):
    """Fast zero-copy binary parser for livox_ros_driver/CustomMsg."""
    # Header: seq(4), secs(4), nsecs(4), frame_id_len(4)
    _, secs, nsecs, fid_len = struct.unpack_from("<IIII", raw_bytes, 0)
    off = 16 + fid_len
    # timebase(8), point_num(4), lidar_id(1), rsvd(3), vec_len(4)
    timebase, point_num, _, _, _, _, vec_len = struct.unpack_from("<QIBBBBI", raw_bytes, off)
    off += 20
    n = min(point_num, vec_len)
    pts = np.frombuffer(raw_bytes, dtype=CUSTOM_PT_DTYPE, count=n, offset=off)
    t_header = float(secs) + float(nsecs) * 1e-9
    t_base = float(timebase) * 1e-9
    return t_header, t_base, pts


def quat_to_rot(q):
    x, y, z, w = q
    n = np.linalg.norm([x, y, z, w])
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp(q0, q1, a):
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = (1.0 - a) * q0 + a * q1
        return q / (np.linalg.norm(q) + 1e-12)
    th0 = np.arccos(np.clip(dot, -1.0, 1.0))
    th = th0 * a
    s0 = np.cos(th) - dot * np.sin(th) / np.sin(th0)
    s1 = np.sin(th) / np.sin(th0)
    return s0 * q0 + s1 * q1


def load_tum_poses(path):
    ts, ps, qs = [], [], []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals = list(map(float, line.split()))
            ts.append(vals[0])
            ps.append(vals[1:4])
            qs.append(vals[4:8])
    return np.array(ts, dtype=np.float64), np.array(ps, dtype=np.float64), np.array(qs, dtype=np.float64)


def interp_pose(t_query, ts, ps, qs):
    if t_query < ts[0] - 0.15 or t_query > ts[-1] + 0.15:
        return None
    idx = int(np.searchsorted(ts, t_query))
    if idx <= 0:
        p, q = ps[0], qs[0]
    elif idx >= len(ts):
        p, q = ps[-1], qs[-1]
    else:
        t0, t1 = ts[idx - 1], ts[idx]
        dt = t1 - t0
        if dt > 0.8:
            return None
        a = (t_query - t0) / max(dt, 1e-9)
        p = (1.0 - a) * ps[idx - 1] + a * ps[idx]
        q = slerp(qs[idx - 1], qs[idx], a)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rot(q)
    T[:3, 3] = p
    return T


def load_pcd_xyzrgb(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            header.append(line)
            if line.startswith("DATA"):
                break
        data_type = line.split()[1]
        fields = [h for h in header if h.startswith("FIELDS")][0].split()[1:]
        sizes = list(map(int, [h for h in header if h.startswith("SIZE")][0].split()[1:]))
        types = [h for h in header if h.startswith("TYPE")][0].split()[1:]
        if data_type == "binary":
            dt = np.dtype([(fn, {"F": "f", "U": "u", "I": "i"}[t] + str(s)) for fn, s, t in zip(fields, sizes, types)])
            arr = np.frombuffer(f.read(), dtype=dt)
            xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
            rgb_u32 = arr["rgb"].view(np.uint32)
            rgb = np.column_stack([(rgb_u32 >> 16) & 255, (rgb_u32 >> 8) & 255, rgb_u32 & 255]).astype(np.uint8)
        else:
            arr = np.loadtxt(f)
            xyz = arr[:, :3].astype(np.float32)
            rgb = np.full((len(xyz), 3), [0, 255, 80], dtype=np.uint8)
    return xyz, rgb


def save_pcd_xyzrgb_binary(path, xyz, rgb):
    n = len(xyz)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z rgb\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")
    rgb_u32 = (
        (rgb[:, 0].astype(np.uint32) << 16)
        | (rgb[:, 1].astype(np.uint32) << 8)
        | rgb[:, 2].astype(np.uint32)
    )
    buf = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    buf["x"] = xyz[:, 0].astype(np.float32)
    buf["y"] = xyz[:, 1].astype(np.float32)
    buf["z"] = xyz[:, 2].astype(np.float32)
    buf["rgb"] = rgb_u32
    with open(path, "wb") as f:
        f.write(header)
        f.write(buf.tobytes())


def voxel_downsample_xyz(pts, voxel_size):
    if len(pts) == 0:
        return pts
    ijk = np.floor(pts / voxel_size).astype(np.int64) + 500000
    keys = (ijk[:, 0] << 40) | (ijk[:, 1] << 20) | ijk[:, 2]
    _, idx = np.unique(keys, return_index=True)
    return pts[idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", default="datasets/1018_00_VLIO_rgbd.bag")
    parser.add_argument("--traj", default="src/FAST_LIO/PCD/semantic/m4_optimized_trajectory.tum")
    parser.add_argument("--trunks", default="src/FAST_LIO/PCD/semantic/m4_optimized_trunks_only.pcd")
    parser.add_argument("--calib", default="config/botanic_calib.yaml")
    parser.add_argument("--out", default="src/FAST_LIO/PCD/semantic/m4_optimized_full_map.pcd")
    parser.add_argument("--voxel", type=float, default=0.15)
    parser.add_argument("--max_range", type=float, default=35.0)
    parser.add_argument("--min_range", type=float, default=0.6)
    parser.add_argument("--point_stride", type=int, default=2)
    args = parser.parse_args()

    t_start = time.time()
    ts, ps, qs = load_tum_poses(args.traj)
    with open(args.calib, "r") as f:
        calib = yaml.safe_load(f)
    T_imu_livox = np.array(calib["T_imu_livox"], dtype=np.float64)
    R_il = T_imu_livox[:3, :3]
    t_il = T_imu_livox[:3, 3]

    print(f"Loaded {len(ts)} M4 trajectory poses: [{ts[0]:.2f}, {ts[-1]:.2f}] ({ts[-1]-ts[0]:.1f}s)")

    chunks = []
    n_scans = 0
    with rosbag.Bag(args.bag, "r") as bag:
        for _, raw_msg, _ in bag.read_messages(topics=["/livox/lidar"], raw=True):
            t_header, t_base, pts = unpack_livox_custom_msg_raw(raw_msg[1])
            t0_scan = t_base if abs(t_base - t_header) < 1.0 else t_header
            if t0_scan < ts[0] - 0.15 or t0_scan > ts[-1] + 0.15:
                continue

            pts_s = pts[:: args.point_stride]
            if len(pts_s) == 0:
                continue
            # Match FAST-LIO2 Livox preprocess.cpp: valid tag has (tag & 0x30) in {0x00, 0x10}
            tags = pts_s["tag"]
            valid_tag = ((tags & 0x30) == 0x10) | ((tags & 0x30) == 0x00)
            xyz_l = np.column_stack([pts_s["x"], pts_s["y"], pts_s["z"]]).astype(np.float64)
            r2 = np.sum(xyz_l * xyz_l, axis=1)
            mask = (
                valid_tag
                & (r2 >= args.min_range ** 2)
                & (r2 <= args.max_range ** 2)
                & np.isfinite(xyz_l).all(axis=1)
            )
            xyz_l = xyz_l[mask]
            offs = pts_s["offset_time"][mask].astype(np.float64) * 1e-9
            if len(xyz_l) < 20:
                continue

            # Motion-compensated transform in 4 sub-slices (~25ms each)
            max_off = float(offs.max())
            n_slices = 4 if max_off > 0.03 else 1
            edges = np.linspace(0.0, max_off + 1e-6, n_slices + 1)
            scan_world = []
            for s in range(n_slices):
                sm = (offs >= edges[s]) & (offs < edges[s + 1])
                if not np.any(sm):
                    continue
                t_mid = t0_scan + 0.5 * (edges[s] + edges[s + 1])
                T_m_i = interp_pose(t_mid, ts, ps, qs)
                if T_m_i is None:
                    continue
                p_imu = (R_il @ xyz_l[sm].T).T + t_il
                p_map = (T_m_i[:3, :3] @ p_imu.T).T + T_m_i[:3, 3]
                scan_world.append(p_map.astype(np.float32))
            if scan_world:
                chunks.append(voxel_downsample_xyz(np.vstack(scan_world), args.voxel))
                n_scans += 1
                if n_scans % 150 == 0:
                    merged = voxel_downsample_xyz(np.vstack(chunks), args.voxel)
                    chunks = [merged]
                    print(f"  processed {n_scans} scans -> {len(merged)} bg voxels ({time.time()-t_start:.1f}s)")

    bg_xyz = voxel_downsample_xyz(np.vstack(chunks), args.voxel)
    bg_rgb = np.full((len(bg_xyz), 3), [180, 180, 188], dtype=np.uint8)
    print(f"Final dense background: {len(bg_xyz)} pts from {n_scans} scans (voxel={args.voxel}m) in {time.time()-t_start:.1f}s")

    # Sanity-check coordinate alignment against existing dense East section of old M4 map!
    if os.path.exists(args.out):
        old_xyz, old_rgb = load_pcd_xyzrgb(args.out)
        old_bg = old_xyz[old_rgb[:, 1] <= 200]
        east_mask = (old_bg[:, 0] > 8.0) & (old_bg[:, 0] < 22.0) & (old_bg[:, 1] > -6.0) & (old_bg[:, 1] < 6.0)
        old_east = old_bg[east_mask]
        if len(old_east) > 1000:
            tree = cKDTree(bg_xyz)
            dists, _ = tree.query(old_east[::5], k=1)
            print(
                f"Alignment check vs existing M4 East section ({len(old_east[::5])} pts): "
                f"median NN dist = {np.median(dists)*100:.2f} cm, p90 = {np.percentile(dists, 90)*100:.2f} cm"
            )

    trunk_xyz, trunk_rgb = load_pcd_xyzrgb(args.trunks)
    print(f"Loaded M4 optimized trunks: {len(trunk_xyz)} pts")

    full_xyz = np.vstack([bg_xyz, trunk_xyz]).astype(np.float32)
    full_rgb = np.vstack([bg_rgb, trunk_rgb]).astype(np.uint8)

    bak = args.out + ".truncated_bak"
    if os.path.exists(args.out) and not os.path.exists(bak):
        os.rename(args.out, bak)
        print(f"Backed up old truncated map to {bak}")

    save_pcd_xyzrgb_binary(args.out, full_xyz, full_rgb)
    print(f"Saved complete dense map: {args.out} ({len(full_xyz)} pts) in {time.time()-t_start:.1f}s")

    print("\n=== Full-Loop Density Verification (8m radius) ===")
    for name, pt in [
        ("Start(1,0)", (1, 0, 0)),
        ("East(14,0)", (14, 0, 0)),
        ("SE(27,2)", (27, 2, 0)),
        ("EastUp(26,12)", (26, 12, 0)),
        ("NE(22,25)", (22, 25, 0)),
        ("North(11,32)", (11, 32, 0)),
        ("NW(-1,31)", (-1, 31, 0)),
        ("West(-1,18)", (-1, 18, 0)),
        ("SW(-3,4)", (-3, 4, 0)),
    ]:
        p = np.array(pt, dtype=np.float32)
        nbg = int(np.sum(np.sum((bg_xyz - p) ** 2, axis=1) < 64.0))
        ntr = int(np.sum(np.sum((trunk_xyz - p) ** 2, axis=1) < 64.0))
        print(f"  {name:14s}: BG_within_8m={nbg:6d}, Trunk_within_8m={ntr:5d}")


if __name__ == "__main__":
    main()
