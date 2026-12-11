#!/usr/bin/env python3
"""Pack FoundationStereo depth maps and rectified left RGB + CameraInfo into a new ROS1 bag.

Copies ALL original messages from the input bag verbatim (`raw=True`, preserving
`livox_ros_driver/CustomMsg` and every sensor topic bit-for-bit), and injects:
  - /dalsa_color/left/image_rect       (sensor_msgs/Image, bgr8)
  - /dalsa_color/left/depth_rect       (sensor_msgs/Image, 32FC1, meters, 0.0 = invalid)
  - /dalsa_color/left/camera_info_rect (sensor_msgs/CameraInfo, zero distortion)

Runs with system Python 3.8 (native ROS Noetic `rosbag`).
"""

import argparse
import json
import os
import cv2
import numpy as np
import rosbag
import rospy
from sensor_msgs.msg import CameraInfo, Image


def make_camera_info(W, H, K_rect, P1, frame_id, stamp):
    msg = CameraInfo()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.width = W
    msg.height = H
    msg.distortion_model = "plumb_bob"
    msg.D = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg.K = [float(x) for x in np.asarray(K_rect).reshape(9)]
    msg.R = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.P = [float(x) for x in np.asarray(P1).reshape(12)]
    return msg


def make_image_msg(arr, encoding, frame_id, stamp):
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = arr.shape[0]
    msg.width = arr.shape[1]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = arr.strides[0]
    msg.data = arr.tobytes()
    return msg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_bag", required=True, help="Original ROS1 bag")
    parser.add_argument("--work_dir", required=True, help="Directory with left_rect/, depth_npy/, meta.json")
    parser.add_argument("--out_bag", required=True, help="Output augmented ROS1 bag")
    parser.add_argument("--frame_id", default="dalsa_rgb0_rect")
    parser.add_argument("--drop_raw_stereo", action="store_true", help="Drop raw stereo topics to save disk space")
    args = parser.parse_args()

    with open(os.path.join(args.work_dir, "meta.json"), "r") as f:
        meta = json.load(f)

    W = int(meta["image_width"])
    H = int(meta["image_height"])
    K_rect = np.array(meta["K_rect"], dtype=np.float64)
    P1 = np.array(meta["P1"], dtype=np.float64)

    left_dir = os.path.join(args.work_dir, "left_rect")
    depth_dir = os.path.join(args.work_dir, "depth_npy")

    # Build lookup by header_stamp_ns -> frame entry
    frames_by_bag_t = sorted(meta["frames"], key=lambda x: x["bag_time_ns"])
    frame_ptr = 0
    n_frames = len(frames_by_bag_t)

    drop_topics = set()
    if args.drop_raw_stereo:
        drop_topics = {
            "/dalsa_color/left/image_raw",
            "/dalsa_color/right/image_raw",
            "/dalsa_gray/left/image_raw",
            "/dalsa_gray/right/image_raw",
        }

    written_rgbd = 0
    copied_orig = 0

    def write_frame(out_bag, fr):
        nonlocal written_rgbd
        fname = fr["file"]
        stem = os.path.splitext(fname)[0]
        depth_path = os.path.join(depth_dir, f"{stem}.npy")
        img_path = os.path.join(left_dir, fname)
        if not (os.path.exists(depth_path) and os.path.exists(img_path)):
            return

        stamp = rospy.Time.from_sec(fr["header_stamp_ns"] * 1e-9)
        bag_t = rospy.Time.from_sec(fr["bag_time_ns"] * 1e-9)

        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        depth_f32 = np.load(depth_path).astype(np.float32)

        out_bag.write(
            "/dalsa_color/left/image_rect",
            make_image_msg(img_bgr, "bgr8", args.frame_id, stamp),
            t=bag_t,
        )
        out_bag.write(
            "/dalsa_color/left/depth_rect",
            make_image_msg(depth_f32, "32FC1", args.frame_id, stamp),
            t=bag_t,
        )
        out_bag.write(
            "/dalsa_color/left/camera_info_rect",
            make_camera_info(W, H, K_rect, P1, args.frame_id, stamp),
            t=bag_t,
        )
        written_rgbd += 1
        if written_rgbd % 100 == 0:
            print(f"Packed {written_rgbd}/{n_frames} RGB-D frames...", flush=True)

    print(f"Writing {args.out_bag} from {args.in_bag} ...")
    with rosbag.Bag(args.in_bag, "r") as in_bag, rosbag.Bag(args.out_bag, "w") as out_bag:
        for topic, raw_msg, t in in_bag.read_messages(raw=True):
            t_ns = t.to_nsec()
            while frame_ptr < n_frames and frames_by_bag_t[frame_ptr]["bag_time_ns"] <= t_ns:
                write_frame(out_bag, frames_by_bag_t[frame_ptr])
                frame_ptr += 1

            if topic not in drop_topics:
                out_bag.write(topic, raw_msg, t=t, raw=True)
                copied_orig += 1

        while frame_ptr < n_frames:
            write_frame(out_bag, frames_by_bag_t[frame_ptr])
            frame_ptr += 1

    print(f"Done! Copied {copied_orig} original msgs, injected {written_rgbd} RGB-D triplets into {args.out_bag}")


if __name__ == "__main__":
    main()
