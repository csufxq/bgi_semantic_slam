#!/usr/bin/env python3
"""Zero-seek, order-agnostic sequential ROS1 bag v2.0 extractor for GVFS-SMB mounts.

Works regardless of whether topics are interleaved or concatenated sequentially in the bag
(as in BotanicGarden merged VLIO bags):
  - Streams the input bag strictly forward from byte 0 (ZERO random `seek()`!).
  - Writes SLAM sensor topics (`/livox/lidar`, `/livox/imu`, `/imu/data`, `/odom`) verbatim
    into `<work_dir>/slam_sensors.bag`.
  - Rectifies `/dalsa_color/left/image_raw` and `/dalsa_color/right/image_raw` on the fly
    into `<work_dir>/{left_tmp,right_tmp}/<stamp_ns>.png` (zero RAM buffering!).
  - After EOF, matches left/right timestamps within `max_dt`, atomically renames matched
    pairs to `left_rect/XXXXXX.png` & `right_rect/XXXXXX.png`, saves `rectify_check.png`,
    `K_rect.txt`, and `meta.json`, and deletes unmatched temp PNGs.
"""

import argparse
import json
import os
import shutil
import struct
import time
import cv2
import numpy as np
import rosbag
import rospy
import yaml


def parse_header_fields(buf):
    fields = {}
    pos = 0
    n = len(buf)
    while pos < n:
        flen = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        entry = buf[pos : pos + flen]
        pos += flen
        eq = entry.find(b"=")
        if eq >= 0:
            fields[entry[:eq].decode("ascii", errors="ignore")] = entry[eq + 1 :]
    return fields


def unpack_ros_image_bgr(raw_bytes):
    """Fast zero-copy binary parser for sensor_msgs/Image (bgr8 or rgb8)."""
    _, secs, nsecs, fid_len = struct.unpack_from("<IIII", raw_bytes, 0)
    off = 16 + fid_len
    height, width, enc_len = struct.unpack_from("<III", raw_bytes, off)
    off += 12
    enc = raw_bytes[off : off + enc_len].decode("ascii", errors="ignore")
    off += enc_len
    _, step, data_len = struct.unpack_from("<BII", raw_bytes, off)
    off += 9
    stamp_ns = int(secs) * 1000000000 + int(nsecs)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8, count=data_len, offset=off).reshape(height, width, -1)
    if enc == "bgr8":
        return stamp_ns, arr
    elif enc == "rgb8":
        return stamp_ns, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError(f"Unsupported encoding: {enc}")


def load_calib(calib_path):
    with open(calib_path, "r") as f:
        cfg = yaml.safe_load(f)
    W = int(cfg["image_width"])
    H = int(cfg["image_height"])

    def make_K(c):
        return np.array(
            [[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    K0, D0 = make_K(cfg["cam0"]), np.array(cfg["cam0"]["dist_coeffs"], dtype=np.float64)
    K1, D1 = make_K(cfg["cam1"]), np.array(cfg["cam1"]["dist_coeffs"], dtype=np.float64)
    T_rgb0_rgb1 = np.array(cfg["T_rgb0_rgb1"], dtype=np.float64)
    T_rgb0_livox = np.array(cfg["T_rgb0_livox"], dtype=np.float64)
    T_imu_livox = np.array(cfg["T_imu_livox"], dtype=np.float64)

    T_rgb1_rgb0 = np.linalg.inv(T_rgb0_rgb1)
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        K0, D0, K1, D1, (W, H), T_rgb1_rgb0[:3, :3], T_rgb1_rgb0[:3, 3],
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    K_rect = P1[:3, :3]
    baseline = float(-P2[0, 3] / P2[0, 0])
    T_rgb0_crect = np.eye(4, dtype=np.float64)
    T_rgb0_crect[:3, :3] = R1.T
    T_livox_crect = np.linalg.inv(T_rgb0_livox) @ T_rgb0_crect
    T_crect_livox = np.linalg.inv(T_livox_crect)
    T_imu_crect = T_imu_livox @ T_livox_crect

    return {
        "W": W, "H": H, "K0": K0, "D0": D0, "K1": K1, "D1": D1,
        "R1": R1, "R2": R2, "P1": P1, "P2": P2, "K_rect": K_rect,
        "baseline": baseline, "T_livox_crect": T_livox_crect,
        "T_crect_livox": T_crect_livox, "T_imu_crect": T_imu_crect,
    }


def iter_rosbag_sequential(bag_path, buf_mb=8):
    """Stream all CONNECTION & MESSAGE_DATA records strictly forward (ZERO seek!)."""
    conns = {}
    file_size = os.path.getsize(bag_path)
    bytes_read = 0
    with open(bag_path, "rb", buffering=buf_mb * 1024 * 1024) as f:
        magic = f.readline()
        bytes_read += len(magic)
        if not magic.startswith(b"#ROSBAG V2.0"):
            raise ValueError(f"Not a ROSBAG V2.0 file: {magic!r}")

        while True:
            hdr_len_b = f.read(4)
            if len(hdr_len_b) < 4:
                break
            hdr_len = struct.unpack("<I", hdr_len_b)[0]
            hdr_buf = f.read(hdr_len)
            data_len_b = f.read(4)
            if len(data_len_b) < 4:
                break
            data_len = struct.unpack("<I", data_len_b)[0]
            bytes_read += 8 + hdr_len + data_len

            hdr = parse_header_fields(hdr_buf)
            op = hdr.get("op", b"\x00")[0]

            if op == 0x05:  # CHUNK
                comp = hdr.get("compression", b"none").decode("ascii", errors="ignore")
                if comp != "none":
                    raise ValueError(f"Compressed chunks ({comp}) not supported")
                chunk_data = f.read(data_len)
                cpos = 0
                clen = len(chunk_data)
                while cpos < clen:
                    r_hlen = struct.unpack_from("<I", chunk_data, cpos)[0]
                    cpos += 4
                    rhdr = parse_header_fields(chunk_data[cpos : cpos + r_hlen])
                    cpos += r_hlen
                    r_dlen = struct.unpack_from("<I", chunk_data, cpos)[0]
                    cpos += 4
                    rdata = chunk_data[cpos : cpos + r_dlen]
                    cpos += r_dlen

                    rop = rhdr.get("op", b"\x00")[0]
                    if rop == 0x07:  # CONNECTION
                        cid = struct.unpack("<I", rhdr["conn"])[0]
                        topic = rhdr["topic"].decode("utf-8", errors="ignore")
                        chdr = parse_header_fields(rdata)
                        conns[cid] = {
                            "topic": topic,
                            "datatype": chdr.get("type", b"").decode("ascii", errors="ignore"),
                            "md5sum": chdr.get("md5sum", b"").decode("ascii", errors="ignore"),
                            "msg_def": chdr.get("message_definition", b"").decode("utf-8", errors="ignore"),
                            "latching": chdr.get("latching", b"0").decode("ascii", errors="ignore"),
                        }
                    elif rop == 0x02:  # MESSAGE_DATA
                        cid = struct.unpack("<I", rhdr["conn"])[0]
                        sec, nsec = struct.unpack("<II", rhdr["time"])
                        bag_t_ns = int(sec) * 1000000000 + int(nsec)
                        yield conns[cid], bag_t_ns, rdata, bytes_read, file_size
            elif op == 0x07:  # Top-level CONNECTION
                rdata = f.read(data_len)
                cid = struct.unpack("<I", hdr["conn"])[0]
                topic = hdr["topic"].decode("utf-8", errors="ignore")
                chdr = parse_header_fields(rdata)
                conns[cid] = {
                    "topic": topic,
                    "datatype": chdr.get("type", b"").decode("ascii", errors="ignore"),
                    "md5sum": chdr.get("md5sum", b"").decode("ascii", errors="ignore"),
                    "msg_def": chdr.get("message_definition", b"").decode("utf-8", errors="ignore"),
                    "latching": chdr.get("latching", b"0").decode("ascii", errors="ignore"),
                }
            elif op == 0x06:  # CHUNK_INFO -> strictly after all data chunks!
                break
            else:
                # Skip BAG_HEADER (0x03), INDEX_DATA (0x04), etc. forward without seek!
                rem = data_len
                while rem > 0:
                    chunk = f.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        break
                    rem -= len(chunk)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_bag", required=True)
    parser.add_argument("--calib", required=True)
    parser.add_argument("--work_dir", required=True)
    parser.add_argument("--left_topic", default="/dalsa_color/left/image_raw")
    parser.add_argument("--right_topic", default="/dalsa_color/right/image_raw")
    parser.add_argument("--keep_topics", default="/livox/lidar,/livox/imu,/imu/data,/odom")
    parser.add_argument("--max_dt", type=float, default=0.005)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max_mb", type=float, default=0.0, help="Dry-run limit in MB (0=full)")
    args = parser.parse_args()

    keep_topics = {t.strip() for t in args.keep_topics.split(",") if t.strip()}
    calib = load_calib(args.calib)
    W, H = calib["W"], calib["H"]
    map1_l, map2_l = cv2.initUndistortRectifyMap(
        calib["K0"], calib["D0"], calib["R1"], calib["P1"], (W, H), cv2.CV_32FC1
    )
    map1_r, map2_r = cv2.initUndistortRectifyMap(
        calib["K1"], calib["D1"], calib["R2"], calib["P2"], (W, H), cv2.CV_32FC1
    )

    left_tmp = os.path.join(args.work_dir, "left_tmp")
    right_tmp = os.path.join(args.work_dir, "right_tmp")
    left_dir = os.path.join(args.work_dir, "left_rect")
    right_dir = os.path.join(args.work_dir, "right_rect")
    for d in (left_tmp, right_tmp, left_dir, right_dir):
        os.makedirs(d, exist_ok=True)

    sensors_bag_path = os.path.join(args.work_dir, "slam_sensors.bag")
    with open(os.path.join(args.work_dir, "K_rect.txt"), "w") as f:
        f.write(" ".join(f"{v:.8f}" for v in calib["K_rect"].reshape(-1)) + "\n")
        f.write(f"{calib['baseline']:.8f}\n")

    # Cache synthetic RawMsg classes per datatype so rosbag.Bag.write(raw=True) is fast
    raw_cls_cache = {}
    left_index = {}   # stamp_ns -> bag_t_ns
    right_index = {}  # stamp_ns -> bag_t_ns
    kept_msgs = 0
    t0 = time.time()
    last_log_t = t0

    print(
        f"Streaming {args.in_bag} -> {args.work_dir} (keep={sorted(keep_topics)}, stride={args.stride})",
        flush=True,
    )

    with rosbag.Bag(sensors_bag_path, "w") as out_bag:
        for conn, bag_t_ns, rdata, bytes_read, file_size in iter_rosbag_sequential(args.in_bag):
            topic = conn["topic"]

            if topic in keep_topics:
                key = (conn["datatype"], conn["md5sum"])
                cls = raw_cls_cache.get(key)
                if cls is None:
                    cls = type(
                        "RawMsg",
                        (),
                        {
                            "_type": conn["datatype"],
                            "_md5sum": conn["md5sum"],
                            "_full_text": conn["msg_def"],
                        },
                    )
                    raw_cls_cache[key] = cls
                out_bag.write(
                    topic,
                    (conn["datatype"], rdata, conn["md5sum"], None, cls),
                    t=rospy.Time(secs=bag_t_ns // 1000000000, nsecs=bag_t_ns % 1000000000),
                    raw=True,
                )
                kept_msgs += 1
            elif topic == args.left_topic:
                stamp_ns, img_bgr = unpack_ros_image_bgr(rdata)
                rect_l = cv2.remap(img_bgr, map1_l, map2_l, cv2.INTER_LINEAR)
                cv2.imwrite(os.path.join(left_tmp, f"{stamp_ns}.png"), rect_l)
                left_index[stamp_ns] = bag_t_ns
            elif topic == args.right_topic:
                stamp_ns, img_bgr = unpack_ros_image_bgr(rdata)
                rect_r = cv2.remap(img_bgr, map1_r, map2_r, cv2.INTER_LINEAR)
                cv2.imwrite(os.path.join(right_tmp, f"{stamp_ns}.png"), rect_r)
                right_index[stamp_ns] = bag_t_ns

            now = time.time()
            if now - last_log_t >= 20.0:
                pct = 100.0 * bytes_read / max(file_size, 1)
                mbps = (bytes_read / (1024 * 1024)) / max(now - t0, 1e-3)
                eta_min = ((file_size - bytes_read) / (1024 * 1024)) / max(mbps, 0.1) / 60.0
                print(
                    f"  [{pct:5.1f}%] {bytes_read/1e9:.2f}/{file_size/1e9:.2f} GB | {mbps:.1f} MB/s | "
                    f"L={len(left_index)}, R={len(right_index)}, sensors={kept_msgs} | ETA ~{eta_min:.1f} min",
                    flush=True,
                )
                last_log_t = now

            if args.max_mb > 0.0 and bytes_read >= args.max_mb * 1024 * 1024:
                break

    print(
        f"Stream pass complete in {(time.time()-t0)/60.0:.1f} min: "
        f"L={len(left_index)}, R={len(right_index)}, sensor_msgs={kept_msgs}",
        flush=True,
    )

    # Match left and right timestamps and atomically move matched pairs into left_rect/ & right_rect/
    l_keys = sorted(left_index.keys())
    r_keys = sorted(right_index.keys())
    li, ri = 0, 0
    pair_cnt = 0
    saved_idx = 0
    vis_saved = False

    meta = {
        "image_width": W,
        "image_height": H,
        "K_rect": calib["K_rect"].tolist(),
        "P1": calib["P1"].tolist(),
        "R1": calib["R1"].tolist(),
        "baseline": calib["baseline"],
        "T_livox_crect": calib["T_livox_crect"].tolist(),
        "T_crect_livox": calib["T_crect_livox"].tolist(),
        "T_imu_crect": calib["T_imu_crect"].tolist(),
        "frames": [],
    }

    while li < len(l_keys) and ri < len(r_keys):
        dt = (l_keys[li] - r_keys[ri]) * 1e-9
        if abs(dt) <= args.max_dt:
            if pair_cnt % args.stride == 0:
                fname = f"{saved_idx:06d}.png"
                src_l = os.path.join(left_tmp, f"{l_keys[li]}.png")
                src_r = os.path.join(right_tmp, f"{r_keys[ri]}.png")
                dst_l = os.path.join(left_dir, fname)
                dst_r = os.path.join(right_dir, fname)
                os.rename(src_l, dst_l)
                os.rename(src_r, dst_r)

                if not vis_saved and saved_idx == 10:
                    il = cv2.imread(dst_l)
                    ir = cv2.imread(dst_r)
                    vis = np.hstack([il, ir])
                    for y in range(40, H, 40):
                        cv2.line(vis, (0, y), (2 * W - 1, y), (0, 255, 0), 1)
                    cv2.imwrite(os.path.join(args.work_dir, "rectify_check.png"), vis)
                    vis_saved = True

                meta["frames"].append(
                    {
                        "idx": saved_idx,
                        "file": fname,
                        "header_stamp_ns": l_keys[li],
                        "bag_time_ns": left_index[l_keys[li]],
                    }
                )
                saved_idx += 1
            pair_cnt += 1
            li += 1
            ri += 1
        elif dt < 0:
            li += 1
        else:
            ri += 1

    # Remove temp dirs (any unmatched or strided-out frames)
    shutil.rmtree(left_tmp, ignore_errors=True)
    shutil.rmtree(right_tmp, ignore_errors=True)

    with open(os.path.join(args.work_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Matched & saved {saved_idx} rectified stereo pairs (from {pair_cnt} synced pairs) -> {args.work_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
