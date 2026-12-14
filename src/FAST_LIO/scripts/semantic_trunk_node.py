#!/home/fxq/anaconda3/envs/foundation_stereo/bin/python
"""Real-time Tree-Trunk 2D Instance Segmentation + 2D->3D Cross-Modal LiDAR Matching & Semantic Map Node.

Launched directly alongside FAST-LIO2 via:
    roslaunch fast_lio mapping_botanic_semantic.launch

Publishes (all in `camera_init` with Decay Time = 0 in RViz, immune to wall-clock vs bag-time mismatch):
  - /semantic/seg_image          (sensor_msgs/Image, bgr8)       -> Real-time 2D tree trunk segmentation
  - /semantic/bg_map             (sensor_msgs/PointCloud2, RGB8) -> Real-time accumulated 3D FAST-LIO2 map (light gray)
  - /semantic/matched_map        (sensor_msgs/PointCloud2, RGB8) -> Real-time accumulated 3D tree trunks (unified color)
  - /semantic/matched_cloud      (sensor_msgs/PointCloud2, RGB8) -> Current-frame matched 3D tree trunks (unified color)
  - /semantic/object_rgbd_cloud  (sensor_msgs/PointCloud2, RGB8) -> Current-frame camera 2D->3D trunk cloud (debug)
"""

import collections
import os
import sys
import threading
import time

for _ros_p in ("/opt/ros/noetic/lib/python3/dist-packages",):
    if _ros_p not in sys.path:
        sys.path.append(_ros_p)

for _k in ("ALL_PROXY", "all_proxy"):
    if os.environ.get(_k, "").startswith("socks://"):
        os.environ.pop(_k, None)

import cv2
import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree
from ultralytics import YOLOE

import message_filters
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, PointCloud2, PointField

try:
    from std_srvs.srv import Trigger, TriggerResponse
except ImportError:
    Trigger = None
    TriggerResponse = None


def save_pcd(path, pts, colors_rgb):
    """Save XYZRGB point cloud in standard PCL binary .pcd (VERSION 0.7) for pcl_viewer."""
    n = len(pts)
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
    )
    r = colors_rgb[:, 0].astype(np.uint32)
    g = colors_rgb[:, 1].astype(np.uint32)
    b = colors_rgb[:, 2].astype(np.uint32)
    rgb_u32 = (r << 16) | (g << 8) | b
    rgb_f32 = rgb_u32.view(np.float32)

    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    data = np.empty(n, dtype=dtype)
    data["x"] = pts[:, 0].astype(np.float32)
    data["y"] = pts[:, 1].astype(np.float32)
    data["z"] = pts[:, 2].astype(np.float32)
    data["rgb"] = rgb_f32
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        data.tofile(f)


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
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_t = np.sin(theta)
    return (np.sin((1.0 - alpha) * theta) / sin_t) * q0 + (np.sin(alpha * theta) / sin_t) * q1


def load_calib_matrices(calib_yaml):
    with open(calib_yaml, "r") as f:
        cfg = yaml.safe_load(f)
    W, H = int(cfg["image_width"]), int(cfg["image_height"])
    K0 = np.array(
        [[cfg["cam0"]["fx"], 0, cfg["cam0"]["cx"]], [0, cfg["cam0"]["fy"], cfg["cam0"]["cy"]], [0, 0, 1]],
        dtype=np.float64,
    )
    D0 = np.array(cfg["cam0"]["dist_coeffs"], dtype=np.float64)
    K1 = np.array(
        [[cfg["cam1"]["fx"], 0, cfg["cam1"]["cx"]], [0, cfg["cam1"]["fy"], cfg["cam1"]["cy"]], [0, 0, 1]],
        dtype=np.float64,
    )
    D1 = np.array(cfg["cam1"]["dist_coeffs"], dtype=np.float64)
    T_rgb1_rgb0 = np.linalg.inv(np.array(cfg["T_rgb0_rgb1"], dtype=np.float64))
    R1, _, P1, _, _, _, _ = cv2.stereoRectify(
        K0, D0, K1, D1, (W, H), T_rgb1_rgb0[:3, :3], T_rgb1_rgb0[:3, 3], flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    T_rgb0_crect = np.eye(4, dtype=np.float64)
    T_rgb0_crect[:3, :3] = R1.T
    T_livox_rgb0 = np.linalg.inv(np.array(cfg["T_rgb0_livox"], dtype=np.float64))
    T_imu_livox = np.array(cfg["T_imu_livox"], dtype=np.float64)
    T_imu_crect = T_imu_livox @ T_livox_rgb0 @ T_rgb0_crect
    return T_imu_crect, P1[:3, :3]


def parse_xyz_pc2(msg):
    n = msg.width * msg.height
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    step = msg.point_step
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, step)
    xyz = arr[:, :12].copy().view(np.float32).reshape(n, 3)
    valid = np.isfinite(xyz).all(axis=1)
    return xyz[valid]


def pack_xyzrgb_uniform_pc2(pts, rgb_tuple, frame_id, stamp):
    """Fast vectorized PointCloud2 packing where all points share one RGB color."""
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
    if n == 0:
        msg.data = b""
        return msg
    buf = np.empty(
        n,
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("b", "u1"), ("g", "u1"), ("r", "u1"), ("a", "u1")],
    )
    buf["x"] = pts[:, 0].astype(np.float32)
    buf["y"] = pts[:, 1].astype(np.float32)
    buf["z"] = pts[:, 2].astype(np.float32)
    buf["r"] = int(rgb_tuple[0])
    buf["g"] = int(rgb_tuple[1])
    buf["b"] = int(rgb_tuple[2])
    buf["a"] = 255
    msg.data = buf.tobytes()
    return msg


def pack_bgr_image(img_bgr, frame_id, stamp):
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = img_bgr.shape[0]
    msg.width = img_bgr.shape[1]
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = img_bgr.strides[0]
    msg.data = img_bgr.tobytes()
    return msg


def filter_duplicate_masks(masks_raw, boxes, confs, H, W, overlap_thresh=0.40, min_area=350):
    order = np.argsort(-confs)
    kept_masks, kept_boxes, kept_confs = [], [], []
    for idx in order:
        m = cv2.resize(masks_raw[idx], (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
        area = int(m.sum())
        if area < min_area:
            continue
        is_dup = False
        for km in kept_masks:
            inter = int(np.logical_and(m, km).sum())
            if inter / max(1, min(area, int(km.sum()))) > overlap_thresh:
                is_dup = True
                break
        if not is_dup:
            kept_masks.append(m)
            kept_boxes.append(boxes[idx])
            kept_confs.append(float(confs[idx]))
    return kept_masks, kept_boxes, kept_confs


def voxel_downsample_xyz(pts, voxel_size):
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / voxel_size).astype(np.int64)
    _, unique_idx = np.unique(keys, axis=0, return_index=True)
    return pts[unique_idx]


class FastVoxelAccumulator:
    """Fast vectorized 3D voxel point accumulator using packed int64 keys."""

    def __init__(self, voxel_size, max_points=300000):
        self.vs = float(voxel_size)
        self.max_points = int(max_points)
        self._keys = np.empty(0, dtype=np.int64)
        self._pts = np.empty((0, 3), dtype=np.float32)

    @staticmethod
    def _pack_keys(pts, vs):
        ijk = np.floor(pts / vs).astype(np.int64) + 500000
        return (ijk[:, 0] << 40) | (ijk[:, 1] << 20) | ijk[:, 2]

    def add(self, pts):
        if len(pts) == 0 or len(self._pts) >= self.max_points:
            return
        pts32 = np.asarray(pts, dtype=np.float32)
        k = self._pack_keys(pts32, self.vs)
        uk, idx = np.unique(k, return_index=True)
        if len(self._keys) == 0:
            self._keys = uk
            self._pts = pts32[idx]
            return
        # Fast vectorized membership check via sorted search
        pos = np.searchsorted(self._keys, uk)
        pos_clipped = np.minimum(pos, len(self._keys) - 1)
        is_new = self._keys[pos_clipped] != uk
        if not np.any(is_new):
            return
        new_k = uk[is_new]
        new_p = pts32[idx[is_new]]
        merged_k = np.concatenate([self._keys, new_k])
        merged_p = np.vstack([self._pts, new_p])
        order = np.argsort(merged_k)
        self._keys = merged_k[order]
        self._pts = merged_p[order]

    @property
    def points(self):
        return self._pts

    def __len__(self):
        return len(self._pts)


class SemanticTrunkNode:
    def __init__(self):
        self.calib_yaml = rospy.get_param("~calib_yaml")
        self.model_path = rospy.get_param("~model_path")
        self.text_pe_path = rospy.get_param("~text_pe_path", "")
        self.prompt = rospy.get_param("~prompt", "tree trunk")
        self.conf = float(rospy.get_param("~conf", 0.10))
        self.imgsz = int(rospy.get_param("~imgsz", 960))
        self.min_depth = float(rospy.get_param("~min_depth", 0.8))
        self.max_depth = float(rospy.get_param("~max_depth", 12.0))
        self.mask_erode_px = int(rospy.get_param("~mask_erode_px", 3))
        self.pixel_stride = int(rospy.get_param("~pixel_stride", 2))
        self.match_radius = float(rospy.get_param("~match_radius", 0.16))
        self.lat_tol = float(rospy.get_param("~lat_tol", 0.14))
        self.local_map_frames = int(rospy.get_param("~local_map_frames", 20))
        self.local_voxel = float(rospy.get_param("~local_voxel", 0.04))
        self.bg_map_voxel = float(rospy.get_param("~bg_map_voxel", 0.12))
        self.trunk_map_voxel = float(rospy.get_param("~trunk_map_voxel", 0.05))
        self.min_matched_pts = int(rospy.get_param("~min_matched_pts", 15))
        self.fallback_rgbd = bool(rospy.get_param("~fallback_rgbd", True))
        self.save_map_on_exit = bool(rospy.get_param("~save_map_on_exit", True))
        self.save_map_dir = str(rospy.get_param("~save_map_dir", "")).strip()
        self.save_map_prefix = str(rospy.get_param("~save_map_prefix", "semantic")).strip() or "semantic"
        self._saved_on_shutdown = False

        # Unified semantic color for ALL detected tree trunks (default vivid emerald green)
        color_str = str(rospy.get_param("~trunk_color_rgb", "0,255,80"))
        self.trunk_rgb = tuple(int(c.strip()) for c in color_str.split(","))
        self.trunk_bgr = (self.trunk_rgb[2], self.trunk_rgb[1], self.trunk_rgb[0])
        self.bg_rgb = (180, 180, 188)

        rospy.loginfo(f"[semantic_trunk] Loading calibration from {self.calib_yaml}")
        self.T_imu_crect, self.K = load_calib_matrices(self.calib_yaml)

        rospy.loginfo(f"[semantic_trunk] Loading YOLOE model from {self.model_path} ...")
        self.model = YOLOE(self.model_path)
        prompts = [p.strip() for p in self.prompt.split(",") if p.strip()]
        if self.text_pe_path and os.path.exists(self.text_pe_path):
            rospy.loginfo(f"[semantic_trunk] Using cached prompt embedding: {self.text_pe_path}")
            pe = torch.load(self.text_pe_path, map_location="cpu", weights_only=True)
            self.model.set_classes(prompts, pe)
        else:
            rospy.loginfo(f"[semantic_trunk] Encoding text prompt {prompts} ...")
            self.model.set_classes(prompts, self.model.get_text_pe(prompts))

        # GPU warmup
        dummy = np.zeros((600, 960, 3), dtype=np.uint8)
        _ = self.model.predict(dummy, conf=self.conf, imgsz=self.imgsz, iou=0.45, verbose=False, device=0)
        torch.cuda.synchronize()
        rospy.loginfo(f"[semantic_trunk] YOLOE ready on GPU! Unified trunk RGB = {self.trunk_rgb}")

        # State buffers
        self.odom_lock = threading.Lock()
        self.odom_buf = collections.deque(maxlen=400)

        self.lidar_lock = threading.Lock()
        self.trunk_lock = threading.Lock()
        self.lidar_frames = collections.deque(maxlen=self.local_map_frames)
        self.bg_map = FastVoxelAccumulator(self.bg_map_voxel, max_points=350000)
        self.trunk_map = FastVoxelAccumulator(self.trunk_map_voxel, max_points=250000)
        self.lidar_cnt = 0

        # Latest RGB-D frame slot (drop old frames so visualization stays strictly real-time)
        self.frame_lock = threading.Lock()
        self.latest_rgbd = None
        self.frame_event = threading.Event()

        # Publishers (latch=True on maps so RViz receives latest map immediately)
        self.pub_seg_img = rospy.Publisher("/semantic/seg_image", Image, queue_size=2)
        self.pub_bg_map = rospy.Publisher("/semantic/bg_map", PointCloud2, queue_size=1, latch=True)
        self.pub_matched_cloud = rospy.Publisher("/semantic/matched_cloud", PointCloud2, queue_size=2)
        self.pub_matched_map = rospy.Publisher("/semantic/matched_map", PointCloud2, queue_size=1, latch=True)
        self.pub_obj_rgbd = rospy.Publisher("/semantic/object_rgbd_cloud", PointCloud2, queue_size=2)

        # Subscribers
        rospy.Subscriber("/Odometry", Odometry, self.odom_cb, queue_size=100)
        rospy.Subscriber("/cloud_registered", PointCloud2, self.lidar_cb, queue_size=20)

        sub_rgb = message_filters.Subscriber("/dalsa_color/left/image_rect", Image)
        sub_depth = message_filters.Subscriber("/dalsa_color/left/depth_rect", Image)
        self.sync = message_filters.ApproximateTimeSynchronizer([sub_rgb, sub_depth], queue_size=10, slop=0.03)
        self.sync.registerCallback(self.rgbd_cb)

        if Trigger is not None:
            self.srv_save_map = rospy.Service("/semantic/save_map", Trigger, self.handle_save_map)

        rospy.on_shutdown(self.on_shutdown)

        self.worker = threading.Thread(target=self.process_loop, daemon=True)
        self.worker.start()
        rospy.loginfo(
            f"[semantic_trunk] Node ready. save_map_on_exit={self.save_map_on_exit}, "
            f"save_map_dir='{self.save_map_dir}', prefix='{self.save_map_prefix}'"
        )

    def save_maps(self):
        if not self.save_map_dir:
            return False, "save_map_dir is empty; skipped saving PCD."

        with self.lidar_lock:
            bg_pts = self.bg_map.points.copy()
        with self.trunk_lock:
            trunk_pts = self.trunk_map.points.copy()

        if len(bg_pts) == 0 and len(trunk_pts) == 0:
            return False, "Both background map and trunk map are empty; nothing to save."

        os.makedirs(self.save_map_dir, exist_ok=True)
        saved_files = []

        # 1. Save trunk-only semantic PCD
        if len(trunk_pts) > 0:
            trunk_rgb = np.tile(np.array([self.trunk_rgb], dtype=np.uint8), (len(trunk_pts), 1))
            trunk_path = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_trunks_only.pcd")
            save_pcd(trunk_path, trunk_pts, trunk_rgb)
            saved_files.append(f"{trunk_path} ({len(trunk_pts)} pts)")

        # 2. Save fused global semantic map PCD (gray background + colored tree trunks;
        #    prune gray background points overlapping trunk surfaces for crisp visualization)
        if len(bg_pts) > 0 and len(trunk_pts) > 0:
            tree_t = cKDTree(trunk_pts)
            d_bg, _ = tree_t.query(bg_pts, k=1, distance_upper_bound=0.10)
            bg_clean = bg_pts[~np.isfinite(d_bg)]
            bg_rgb = np.tile(np.array([self.bg_rgb], dtype=np.uint8), (len(bg_clean), 1))
            trunk_rgb = np.tile(np.array([self.trunk_rgb], dtype=np.uint8), (len(trunk_pts), 1))
            full_pts = np.vstack([bg_clean, trunk_pts])
            full_rgb = np.vstack([bg_rgb, trunk_rgb])
        elif len(bg_pts) > 0:
            full_pts = bg_pts
            full_rgb = np.tile(np.array([self.bg_rgb], dtype=np.uint8), (len(bg_pts), 1))
        else:
            full_pts = trunk_pts
            full_rgb = np.tile(np.array([self.trunk_rgb], dtype=np.uint8), (len(trunk_pts), 1))

        full_path = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_full_map.pcd")
        save_pcd(full_path, full_pts, full_rgb)
        saved_files.append(f"{full_path} ({len(full_pts)} pts)")

        msg = "Saved global semantic PCD map(s): " + " | ".join(saved_files)
        return True, msg

    def handle_save_map(self, _req):
        ok, msg = self.save_maps()
        if ok:
            rospy.loginfo(f"[semantic_trunk] {msg}")
        else:
            rospy.logwarn(f"[semantic_trunk] {msg}")
        return TriggerResponse(success=ok, message=msg)

    def on_shutdown(self):
        if self._saved_on_shutdown or not self.save_map_on_exit:
            return
        self._saved_on_shutdown = True
        try:
            ok, msg = self.save_maps()
            print(f"[semantic_trunk] {msg}", flush=True)
        except Exception as exc:
            print(f"[semantic_trunk] Failed to save PCD on exit: {exc}", flush=True)

    def odom_cb(self, msg):
        t = msg.header.stamp.to_sec()
        p = np.array(
            [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z],
            dtype=np.float64,
        )
        q = np.array(
            [
                msg.pose.pose.orientation.x,
                msg.pose.pose.orientation.y,
                msg.pose.pose.orientation.z,
                msg.pose.pose.orientation.w,
            ],
            dtype=np.float64,
        )
        with self.odom_lock:
            self.odom_buf.append((t, p, q))

    def lidar_cb(self, msg):
        pts = parse_xyz_pc2(msg)
        if len(pts) == 0:
            return
        pts_local = voxel_downsample_xyz(pts, self.local_voxel)
        with self.lidar_lock:
            self.lidar_frames.append(pts_local)
            self.bg_map.add(pts_local)
            self.lidar_cnt += 1
            should_pub = (self.lidar_cnt % 3 == 0)
            bg_pts = self.bg_map.points.copy() if should_pub else None

        if bg_pts is not None and len(bg_pts) > 0:
            self.pub_bg_map.publish(
                pack_xyzrgb_uniform_pc2(bg_pts, self.bg_rgb, "camera_init", msg.header.stamp)
            )

    def rgbd_cb(self, rgb_msg, depth_msg):
        with self.frame_lock:
            self.latest_rgbd = (rgb_msg, depth_msg)
        self.frame_event.set()

    def lookup_T_world_imu(self, t_query):
        with self.odom_lock:
            if len(self.odom_buf) < 2:
                return None
            buf = list(self.odom_buf)
        if t_query < buf[0][0] - 0.15 or t_query > buf[-1][0] + 0.15:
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
        _, p_e, q_e = buf[-1] if t_query > buf[-1][0] else buf[0]
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = quat_to_rot(q_e)
        T[:3, 3] = p_e
        return T

    def mask_to_camera_cloud(self, mask_bool, depth):
        if self.mask_erode_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.mask_erode_px, self.mask_erode_px))
            mask_eroded = cv2.erode(mask_bool.astype(np.uint8), k, iterations=1) > 0
            if mask_eroded.sum() >= 30:
                mask_bool = mask_eroded

        ys, xs = np.where(mask_bool)
        if len(xs) < 20:
            return np.empty((0, 3), dtype=np.float64)

        if self.pixel_stride > 1:
            keep = ((ys % self.pixel_stride) == 0) & ((xs % self.pixel_stride) == 0)
            ys, xs = ys[keep], xs[keep]

        zs = depth[ys, xs]
        valid = (zs >= self.min_depth) & (zs <= self.max_depth) & np.isfinite(zs)
        ys, xs, zs = ys[valid], xs[valid], zs[valid]
        if len(zs) < 15:
            return np.empty((0, 3), dtype=np.float64)

        q25, med, q75 = np.percentile(zs, [25, 50, 75])
        iqr = max(float(q75 - q25), 0.15)
        inlier = np.abs(zs - med) <= max(0.40, 1.5 * iqr)
        ys, xs, zs = ys[inlier], xs[inlier], zs[inlier]
        if len(zs) < 15:
            return np.empty((0, 3), dtype=np.float64)

        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        xc = (xs.astype(np.float64) - cx) * zs / fx
        yc = (ys.astype(np.float64) - cy) * zs / fy
        return np.stack([xc, yc, zs.astype(np.float64)], axis=1)

    def match_with_lidar(self, pts_w_obj, local_lidar, cam_origin_w):
        if len(local_lidar) == 0 or len(pts_w_obj) == 0:
            return np.empty((0, 3), dtype=np.float32)

        centroid = np.median(pts_w_obj, axis=0)
        ray = centroid - cam_origin_w
        dist_c = float(np.linalg.norm(ray))
        if dist_c < 0.3:
            return np.empty((0, 3), dtype=np.float32)
        r_hat = ray / dist_c

        rad_tol = float(np.clip(0.09 * dist_c, 0.30, 1.40))
        mn = pts_w_obj.min(axis=0) - rad_tol
        mx = pts_w_obj.max(axis=0) + rad_tol
        in_box = (
            (local_lidar[:, 0] >= mn[0]) & (local_lidar[:, 0] <= mx[0])
            & (local_lidar[:, 1] >= mn[1]) & (local_lidar[:, 1] <= mx[1])
            & (local_lidar[:, 2] >= mn[2]) & (local_lidar[:, 2] <= mx[2])
        )
        cand = local_lidar[in_box]
        if len(cand) == 0:
            return np.empty((0, 3), dtype=np.float32)

        scale_r = self.lat_tol / rad_tol

        def compress(P):
            d = P - cam_origin_w
            proj = (d @ r_hat)[:, None] * r_hat[None, :]
            return (d - proj) + scale_r * proj

        tree_aniso = cKDTree(compress(pts_w_obj))
        dists_a, nn_idx = tree_aniso.query(compress(cand), k=1, distance_upper_bound=self.lat_tol)
        hit_a = np.isfinite(dists_a)
        if hit_a.sum() < 10:
            return np.empty((0, 3), dtype=np.float32)

        dz = float(np.median((cand[hit_a] - pts_w_obj[nn_idx[hit_a]]) @ r_hat))
        dz = float(np.clip(dz, -rad_tol, rad_tol))
        pts_aligned = pts_w_obj + dz * r_hat[None, :]

        tree_tight = cKDTree(pts_aligned)
        dists_t, _ = tree_tight.query(cand, k=1, distance_upper_bound=self.match_radius)
        return cand[np.isfinite(dists_t)]

    def process_loop(self):
        while not rospy.is_shutdown():
            if not self.frame_event.wait(timeout=0.1):
                continue
            self.frame_event.clear()
            with self.frame_lock:
                pair = self.latest_rgbd
                self.latest_rgbd = None
            if pair is None:
                continue

            t_start = time.perf_counter()
            rgb_msg, depth_msg = pair
            stamp = rgb_msg.header.stamp
            t_img = stamp.to_sec()

            img_bgr = np.frombuffer(rgb_msg.data, dtype=np.uint8).reshape(rgb_msg.height, rgb_msg.width, 3)
            depth = np.frombuffer(depth_msg.data, dtype=np.float32).reshape(depth_msg.height, depth_msg.width)
            H, W = img_bgr.shape[:2]

            # Step 1: Zero-shot tree trunk instance segmentation
            t_seg0 = time.perf_counter()
            res = self.model.predict(img_bgr, conf=self.conf, imgsz=self.imgsz, iou=0.45, verbose=False, device=0)[0]
            torch.cuda.synchronize()
            seg_ms = (time.perf_counter() - t_seg0) * 1000.0

            T_w_imu = self.lookup_T_world_imu(t_img)
            with self.lidar_lock:
                local_lidar = (
                    np.vstack(list(self.lidar_frames))
                    if len(self.lidar_frames) > 0
                    else np.empty((0, 3), dtype=np.float32)
                )

            vis = img_bgr.copy()
            matched_pts_all = []
            rgbd_pts_all = []

            n_det = 0
            n_matched_inst = 0

            if res.masks is not None and len(res.masks) > 0:
                masks, boxes, confs = filter_duplicate_masks(
                    res.masks.data.cpu().numpy(),
                    res.boxes.xyxy.cpu().numpy(),
                    res.boxes.conf.cpu().numpy(),
                    H,
                    W,
                )
                n_det = len(masks)
                T_w_crect = (T_w_imu @ self.T_imu_crect) if T_w_imu is not None else None

                for i, m in enumerate(masks):
                    pts_c = self.mask_to_camera_cloud(m, depth)
                    n_lpts = 0
                    used_fallback = False

                    if T_w_crect is not None and len(pts_c) >= 15:
                        pts_w_obj = (T_w_crect[:3, :3] @ pts_c.T).T + T_w_crect[:3, 3]
                        rgbd_pts_all.append(pts_w_obj.astype(np.float32))
                        matched_l = self.match_with_lidar(pts_w_obj, local_lidar, T_w_crect[:3, 3])

                        if len(matched_l) >= self.min_matched_pts:
                            n_lpts = len(matched_l)
                            n_matched_inst += 1
                            matched_pts_all.append(matched_l)
                            with self.trunk_lock:
                                self.trunk_map.add(matched_l)
                        elif self.fallback_rgbd:
                            pts_fb = voxel_downsample_xyz(pts_w_obj.astype(np.float32), self.local_voxel)
                            if len(pts_fb) >= self.min_matched_pts:
                                n_lpts = len(pts_fb)
                                used_fallback = True
                                n_matched_inst += 1
                                matched_pts_all.append(pts_fb)
                                with self.trunk_lock:
                                    self.trunk_map.add(pts_fb)

                    # Unified semantic color for all tree trunks in 2D image (matches 3D map color!)
                    bgr_col = self.trunk_bgr
                    vis[m] = (0.45 * vis[m] + 0.55 * np.array(bgr_col, dtype=np.float32)).astype(np.uint8)
                    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis, contours, -1, bgr_col, 2)

                    x1, y1, _, _ = [int(v) for v in boxes[i]]
                    tag = f"trunk {confs[i]:.2f}"
                    if n_lpts > 0:
                        tag += f" ({n_lpts}{'d' if used_fallback else 'L'})"
                    cv2.putText(vis, tag, (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, bgr_col, 2)

            with self.trunk_lock:
                trunk_map_pts = self.trunk_map.points.copy()

            total_ms = (time.perf_counter() - t_start) * 1000.0
            status = (
                f"Trunks: {n_det} det / {n_matched_inst} matched | "
                f"Seg {seg_ms:.0f}ms | Total {total_ms:.0f}ms | TrunkVoxels: {len(trunk_map_pts)}"
            )
            cv2.rectangle(vis, (0, 0), (W, 34), (20, 20, 20), -1)
            cv2.putText(vis, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

            self.pub_seg_img.publish(pack_bgr_image(vis, "dalsa_rgb0_rect", stamp))

            if matched_pts_all:
                self.pub_matched_cloud.publish(
                    pack_xyzrgb_uniform_pc2(np.vstack(matched_pts_all), self.trunk_rgb, "camera_init", stamp)
                )
            else:
                self.pub_matched_cloud.publish(
                    pack_xyzrgb_uniform_pc2(np.empty((0, 3), dtype=np.float32), self.trunk_rgb, "camera_init", stamp)
                )

            if len(trunk_map_pts) > 0:
                self.pub_matched_map.publish(
                    pack_xyzrgb_uniform_pc2(trunk_map_pts, self.trunk_rgb, "camera_init", stamp)
                )

            if rgbd_pts_all and self.pub_obj_rgbd.get_num_connections() > 0:
                self.pub_obj_rgbd.publish(
                    pack_xyzrgb_uniform_pc2(np.vstack(rgbd_pts_all), (0, 180, 255), "camera_init", stamp)
                )


if __name__ == "__main__":
    rospy.init_node("semantic_trunk_node")
    SemanticTrunkNode()
    rospy.spin()
