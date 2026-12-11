#!/usr/bin/env python3
"""Live ROS1 node for M1 verification: subscribes to FAST-LIO2 `/Odometry` and
augmented RGB-D bag topics (`/dalsa_color/left/image_rect`, `/dalsa_color/left/depth_rect`,
`/dalsa_color/left/camera_info_rect`), transforms the 2D->3D RGB-D point cloud into
FAST-LIO2's world frame (`camera_init`) using interpolated IMU pose + official extrinsic
`T_imu_crect`, and publishes `/rgbd_cloud_world` for RViz overlay with `/Laser_map`.
"""

import collections
import struct
import threading
import numpy as np
import rospy
import yaml
import cv2
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
import message_filters


def quat_to_rot(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp(q0, q1, alpha):
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        return q / np.linalg.norm(q)
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta_0 = np.sin(theta_0)
    s0 = np.sin((1.0 - alpha) * theta_0) / sin_theta_0
    s1 = np.sin(alpha * theta_0) / sin_theta_0
    return s0 * q0 + s1 * q1


def compute_T_imu_crect(calib_yaml):
    with open(calib_yaml, "r") as f:
        cfg = yaml.safe_load(f)
    W, H = int(cfg["image_width"]), int(cfg["image_height"])
    K0 = np.array([[cfg["cam0"]["fx"], 0, cfg["cam0"]["cx"]], [0, cfg["cam0"]["fy"], cfg["cam0"]["cy"]], [0, 0, 1]], dtype=np.float64)
    D0 = np.array(cfg["cam0"]["dist_coeffs"], dtype=np.float64)
    K1 = np.array([[cfg["cam1"]["fx"], 0, cfg["cam1"]["cx"]], [0, cfg["cam1"]["fy"], cfg["cam1"]["cy"]], [0, 0, 1]], dtype=np.float64)
    D1 = np.array(cfg["cam1"]["dist_coeffs"], dtype=np.float64)
    T_rgb0_rgb1 = np.array(cfg["T_rgb0_rgb1"], dtype=np.float64)
    T_rgb1_rgb0 = np.linalg.inv(T_rgb0_rgb1)
    R1, _, P1, _, _, _, _ = cv2.stereoRectify(
        K0, D0, K1, D1, (W, H), T_rgb1_rgb0[:3, :3], T_rgb1_rgb0[:3, 3], flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    T_rgb0_crect = np.eye(4, dtype=np.float64)
    T_rgb0_crect[:3, :3] = R1.T
    T_livox_rgb0 = np.linalg.inv(np.array(cfg["T_rgb0_livox"], dtype=np.float64))
    T_imu_livox = np.array(cfg["T_imu_livox"], dtype=np.float64)
    return T_imu_livox @ T_livox_rgb0 @ T_rgb0_crect, P1[:3, :3]


def pack_xyzrgb_pc2(pts, rgb, frame_id, stamp):
    n = len(pts)
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = n
    msg.is_bigendian = False
    msg.is_dense = True
    msg.point_step = 16
    msg.row_step = 16 * n
    msg.fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
        PointField("rgb", 12, PointField.FLOAT32, 1),
    ]
    buf = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("b", "u1"), ("g", "u1"), ("r", "u1"), ("a", "u1")])
    buf["x"] = pts[:, 0].astype(np.float32)
    buf["y"] = pts[:, 1].astype(np.float32)
    buf["z"] = pts[:, 2].astype(np.float32)
    buf["r"] = rgb[:, 0].astype(np.uint8)
    buf["g"] = rgb[:, 1].astype(np.uint8)
    buf["b"] = rgb[:, 2].astype(np.uint8)
    buf["a"] = 255
    msg.data = buf.tobytes()
    return msg


class RgbdLidarAlignNode:
    def __init__(self):
        calib_path = rospy.get_param("~calib_yaml", "config/botanic_calib.yaml")
        self.stride = int(rospy.get_param("~pixel_stride", 3))
        self.max_depth = float(rospy.get_param("~max_depth", 20.0))
        self.min_depth = float(rospy.get_param("~min_depth", 0.5))

        self.T_imu_crect, self.K = compute_T_imu_crect(calib_path)
        self.odom_lock = threading.Lock()
        self.odom_buf = collections.deque(maxlen=300)

        self.pub_cloud = rospy.Publisher("/rgbd_cloud_world", PointCloud2, queue_size=2)
        rospy.Subscriber("/Odometry", Odometry, self.odom_cb, queue_size=50)

        sub_rgb = message_filters.Subscriber("/dalsa_color/left/image_rect", Image)
        sub_depth = message_filters.Subscriber("/dalsa_color/left/depth_rect", Image)
        self.sync = message_filters.ApproximateTimeSynchronizer([sub_rgb, sub_depth], queue_size=10, slop=0.02)
        self.sync.registerCallback(self.rgbd_cb)
        rospy.loginfo("RgbdLidarAlignNode ready. Publishing /rgbd_cloud_world in frame camera_init.")

    def odom_cb(self, msg):
        t = msg.header.stamp.to_sec()
        p = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z], dtype=np.float64)
        q = np.array([msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w], dtype=np.float64)
        with self.odom_lock:
            self.odom_buf.append((t, p, q))

    def lookup_T_world_imu(self, t_query):
        with self.odom_lock:
            if len(self.odom_buf) < 2:
                return None
            buf = list(self.odom_buf)
        if t_query < buf[0][0] - 0.1 or t_query > buf[-1][0] + 0.1:
            return None
        for i in range(len(buf) - 1):
            t0, p0, q0 = buf[i]
            t1, p1, q1 = buf[i + 1]
            if t0 <= t_query <= t1:
                alpha = (t_query - t0) / max(t1 - t0, 1e-9)
                p = (1.0 - alpha) * p0 + alpha * p1
                q = slerp(q0, q1, alpha)
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = quat_to_rot(q)
                T[:3, 3] = p
                return T
        # Nearest edge within 0.1s
        t_edge, p_edge, q_edge = buf[-1] if t_query > buf[-1][0] else buf[0]
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = quat_to_rot(q_edge)
        T[:3, 3] = p_edge
        return T

    def rgbd_cb(self, rgb_msg, depth_msg):
        t_img = rgb_msg.header.stamp.to_sec()
        T_w_imu = self.lookup_T_world_imu(t_img)
        if T_w_imu is None:
            return

        img_bgr = np.frombuffer(rgb_msg.data, dtype=np.uint8).reshape(rgb_msg.height, rgb_msg.width, 3)
        depth = np.frombuffer(depth_msg.data, dtype=np.float32).reshape(depth_msg.height, depth_msg.width)

        H, W = depth.shape
        vv, uu = np.meshgrid(np.arange(0, H, self.stride), np.arange(0, W, self.stride), indexing="ij")
        zz = depth[vv, uu]
        valid = (zz >= self.min_depth) & (zz <= self.max_depth)
        if valid.sum() < 50:
            return

        uu, vv, zz = uu[valid], vv[valid], zz[valid]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        pts_c = np.stack([(uu - cx) * zz / fx, (vv - cy) * zz / fy, zz], axis=1)
        T_w_crect = T_w_imu @ self.T_imu_crect
        pts_w = (T_w_crect[:3, :3] @ pts_c.T).T + T_w_crect[:3, 3]
        rgb = img_bgr[vv, uu][:, ::-1]

        pc2 = pack_xyzrgb_pc2(pts_w, rgb, "camera_init", rgb_msg.header.stamp)
        self.pub_cloud.publish(pc2)


if __name__ == "__main__":
    rospy.init_node("rgbd_lidar_align_node")
    RgbdLidarAlignNode()
    rospy.spin()
