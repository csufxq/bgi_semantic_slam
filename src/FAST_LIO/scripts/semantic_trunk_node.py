#!/home/fxq/anaconda3/envs/foundation_stereo/bin/python
"""Real-time Tree-Trunk 2D Instance Segmentation + 2D->3D Cross-Modal LiDAR Matching,
3D Semantic Geometry Extraction (Diameter / 3D PCA Axis / DBH Spatial Position),
Cross-Frame Kalman Tracking, RViz Marker Visualization & Semantic Map/Landmark Export.

Launched directly alongside FAST-LIO2 via:
    roslaunch fast_lio mapping_botanic_semantic.launch

Publishes (all in `camera_init` with Decay Time = 0 in RViz):
  - /semantic/seg_image          (sensor_msgs/Image, bgr8)             -> Real-time 2D tree trunk seg + skeleton
  - /semantic/bg_map             (sensor_msgs/PointCloud2, RGB8)       -> Real-time accumulated 3D FAST-LIO2 map (auto-deformed after PGO)
  - /semantic/matched_map        (sensor_msgs/PointCloud2, RGB8)       -> Real-time accumulated 3D tree trunks (auto-deformed after PGO)
  - /semantic/matched_cloud      (sensor_msgs/PointCloud2, RGB8)       -> Current-frame matched 3D tree trunks
  - /semantic/trunk_markers      (visualization_msgs/MarkerArray)      -> 3D fitted cylinders, PCA axes, DBH & labels
  - /semantic/raw_path           (nav_msgs/Path)                       -> Raw FAST-LIO2 odometry trajectory
  - /semantic/opt_path           (nav_msgs/Path)                       -> Online PGO loop-closed trajectory (M4.5)
  - /semantic/loop_markers       (visualization_msgs/MarkerArray)      -> Detected semantic loop-closure edges (M4.5)
  - /semantic/object_rgbd_cloud  (sensor_msgs/PointCloud2, RGB8)       -> Camera 2D->3D trunk cloud (debug)
"""

import collections
import csv
import json
import os
import sys
import threading
import time

for _ros_p in ("/opt/ros/noetic/lib/python3/dist-packages",):
    if _ros_p not in sys.path:
        sys.path.append(_ros_p)

_SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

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
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry, Path as NavPath
from sensor_msgs.msg import Image, PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray

try:
    from std_srvs.srv import Trigger, TriggerResponse
except ImportError:
    Trigger = None
    TriggerResponse = None

from incremental_pgo import IncrementalPGOConfig, IncrementalPoseGraphSE3
from pose_graph_opt import (
    PGOConfig,
    deform_point_cloud_by_keyframes,
    detect_geometric_revisit_loop_edges,
    detect_semantic_loop_edges,
    rebuild_global_landmarks_after_pgo,
    se3_inv,
    so3_log,
    verify_submap_pair_icp,
)
from semantic_map import SemanticMapRecorder, build_local_submaps, rot_to_quat
from semantic_openloop_smoother import (
    OpenLoopSemanticConfig,
    _extract_window_observations,
    extract_local_ground_normal_body,
    solve_semantic_window,
)
from semantic_reloc import RelocConfig, SemanticTreeRelocalizer
from trunk_geometry import (
    Trunk3DTracker,
    TrunkGeomConfig,
    estimate_trunk_3d_geometry,
    extract_main_trunk_skeleton_and_vis_diam,
)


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
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q = q / n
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


def axis_z_to_vec_quat(v):
    """Quaternion (x, y, z, w) rotating +Z (0,0,1) onto unit vector v (v_z >= 0)."""
    v = np.asarray(v, dtype=np.float64)
    v = v / (np.linalg.norm(v) + 1e-12)
    if v[2] < 0:
        v = -v
    ax = np.array([-v[1], v[0], 0.0], dtype=np.float64)
    ax_norm = float(np.linalg.norm(ax))
    if ax_norm < 1e-6:
        return (0.0, 0.0, 0.0, 1.0)
    ax /= ax_norm
    angle = float(np.arccos(np.clip(v[2], -1.0, 1.0)))
    s = float(np.sin(0.5 * angle))
    c = float(np.cos(0.5 * angle))
    return (float(ax[0] * s), float(ax[1] * s), float(ax[2] * s), c)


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
        self.bg_map_voxel = float(rospy.get_param("~bg_map_voxel", 0.15))
        self.trunk_map_voxel = float(rospy.get_param("~trunk_map_voxel", 0.05))
        self.min_matched_pts = int(rospy.get_param("~min_matched_pts", 15))
        self.fallback_rgbd = bool(rospy.get_param("~fallback_rgbd", True))
        self.enable_geometry = bool(rospy.get_param("~enable_geometry", True))
        self.enable_openloop_smoother = bool(rospy.get_param("~enable_openloop_smoother", True))
        self.openloop_window_m = float(rospy.get_param("~openloop_window_m", 35.0))
        self.openloop_stride_m = float(rospy.get_param("~openloop_stride_m", 3.0))
        self.enable_ground_normal = bool(rospy.get_param("~enable_ground_normal", True))
        self.enable_loop_closure = bool(rospy.get_param("~enable_loop_closure", True))
        self.pgo_backend = str(rospy.get_param("~pgo_backend", "auto")).strip() or "auto"
        self.loop_check_interval_m = float(rospy.get_param("~loop_check_interval_m", 2.5))
        self.loop_min_travel_gap_m = float(rospy.get_param("~loop_min_travel_gap_m", 30.0))
        self.save_map_on_exit = bool(rospy.get_param("~save_map_on_exit", True))
        self.save_map_dir = str(rospy.get_param("~save_map_dir", "")).strip()
        self.save_map_prefix = str(rospy.get_param("~save_map_prefix", "semantic")).strip() or "semantic"
        self._saved_on_shutdown = False

        color_str = str(rospy.get_param("~trunk_color_rgb", "0,255,80"))
        self.trunk_rgb = tuple(int(c.strip()) for c in color_str.split(","))
        self.trunk_bgr = (self.trunk_rgb[2], self.trunk_rgb[1], self.trunk_rgb[0])
        self.bg_rgb = (180, 180, 188)

        # Semantic geometry & cross-frame tracker config (DBH = z_gnd + 1.3m)
        self.geom_cfg = TrunkGeomConfig(
            min_depth_m=self.min_depth,
            max_depth_m=self.max_depth,
            dbh_height_m=float(rospy.get_param("~dbh_height_m", 1.30)),
        )
        self.tracker = Trunk3DTracker(self.geom_cfg)
        self.tracker_lock = threading.Lock()
        self.map_recorder = SemanticMapRecorder(frame_id="camera_init")
        self.kf_scans_body = {}  # kf_id -> compact (N,3) float32 body-frame LiDAR scan for submap ICP
        self.map_lock = threading.Lock()
        self.prune_weak_on_save = bool(rospy.get_param("~prune_weak_on_save", False))

        # M4.5 Online Semantic Loop Closure (iSAM2-style Incremental SE(3) PGO) + Open-Loop SW-SBA state
        self.reloc_cfg = RelocConfig()
        self.pgo_cfg = PGOConfig()
        self.inc_pgo = IncrementalPoseGraphSE3(
            IncrementalPGOConfig(
                pgo=self.pgo_cfg,
                backend=self.pgo_backend,
                enable_active_subgraph=True,
                enable_chain_contraction=True,
                contraction_threshold=600,
                target_skeleton_nodes=240,
            )
        )
        self.openloop_cfg = OpenLoopSemanticConfig(
            window_travel_m=self.openloop_window_m,
            optimize_stride_m=self.openloop_stride_m,
            enable_ground_normal=self.enable_ground_normal,
        )
        self.pgo_lock = threading.Lock()
        self.loop_event = threading.Event()
        self.openloop_event = threading.Event()
        self._loop_force_full = False
        self._last_loop_check_travel = 0.0
        self._last_openloop_travel = 0.0
        self._last_ol_cloud_deform_travel = -999.0
        self.online_loop_edges = []
        self.openloop_poses = None
        self.openloop_n_kfs = 0
        self.T_ol_raw_tail = np.eye(4, dtype=np.float64)
        self.last_openloop_stats = {}
        self.opt_poses = None
        self.opt_landmarks = None
        self.opt_merged_pairs = []
        self.opt_bg_pts = None
        self.opt_trunk_pts = None
        self._opt_bg_raw_len = 0
        self._opt_trunk_raw_len = 0
        self.opt_n_kfs = 0
        self.pgo_n_kfs = 0
        self.T_opt_raw_tail = np.eye(4, dtype=np.float64)
        self.last_pgo_stats = {}
        self._frame_counter = 0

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

        dummy = np.zeros((600, 960, 3), dtype=np.uint8)
        _ = self.model.predict(dummy, conf=self.conf, imgsz=self.imgsz, iou=0.45, verbose=False, device=0)
        torch.cuda.synchronize()
        rospy.loginfo(
            f"[semantic_trunk] YOLOE ready! enable_geometry={self.enable_geometry}, "
            f"DBH={self.geom_cfg.dbh_height_m:.2f}m, trunk_rgb={self.trunk_rgb}"
        )

        # State buffers
        self.odom_lock = threading.Lock()
        self.odom_buf = collections.deque(maxlen=400)

        self.lidar_lock = threading.Lock()
        self.trunk_lock = threading.Lock()
        self.lidar_frames = collections.deque(maxlen=self.local_map_frames)
        self.bg_map = FastVoxelAccumulator(self.bg_map_voxel, max_points=1500000)
        self.trunk_map = FastVoxelAccumulator(self.trunk_map_voxel, max_points=500000)
        self.lidar_cnt = 0
        self.timing_stats = []

        self.frame_lock = threading.Lock()
        self.latest_rgbd = None
        self.frame_event = threading.Event()

        # Publishers
        self.pub_seg_img = rospy.Publisher("/semantic/seg_image", Image, queue_size=2)
        self.pub_bg_map = rospy.Publisher("/semantic/bg_map", PointCloud2, queue_size=1, latch=True)
        self.pub_matched_cloud = rospy.Publisher("/semantic/matched_cloud", PointCloud2, queue_size=2)
        self.pub_matched_map = rospy.Publisher("/semantic/matched_map", PointCloud2, queue_size=1, latch=True)
        self.pub_obj_rgbd = rospy.Publisher("/semantic/object_rgbd_cloud", PointCloud2, queue_size=2)
        self.pub_markers = rospy.Publisher("/semantic/trunk_markers", MarkerArray, queue_size=1, latch=True)
        self.pub_raw_path = rospy.Publisher("/semantic/raw_path", NavPath, queue_size=1, latch=True)
        self.pub_openloop_path = rospy.Publisher("/semantic/openloop_path", NavPath, queue_size=1, latch=True)
        self.pub_opt_path = rospy.Publisher("/semantic/opt_path", NavPath, queue_size=1, latch=True)
        self.pub_loop_markers = rospy.Publisher("/semantic/loop_markers", MarkerArray, queue_size=1, latch=True)

        # Subscribers
        rospy.Subscriber("/Odometry", Odometry, self.odom_cb, queue_size=100)
        rospy.Subscriber("/cloud_registered", PointCloud2, self.lidar_cb, queue_size=20)

        sub_rgb = message_filters.Subscriber("/dalsa_color/left/image_rect", Image)
        sub_depth = message_filters.Subscriber("/dalsa_color/left/depth_rect", Image)
        self.sync = message_filters.ApproximateTimeSynchronizer([sub_rgb, sub_depth], queue_size=10, slop=0.03)
        self.sync.registerCallback(self.rgbd_cb)

        if Trigger is not None:
            self.srv_save_map = rospy.Service("/semantic/save_map", Trigger, self.handle_save_map)
            self.srv_optimize_map = rospy.Service("/semantic/optimize_map", Trigger, self.handle_optimize_map)

        rospy.on_shutdown(self.on_shutdown)

        self.worker = threading.Thread(target=self.process_loop, daemon=True)
        self.worker.start()
        if self.enable_geometry and (self.enable_loop_closure or self.enable_openloop_smoother):
            self.loop_worker = threading.Thread(target=self.loop_closure_loop, daemon=True)
            self.loop_worker.start()
        rospy.loginfo(
            f"[semantic_trunk] Node ready. enable_openloop_smoother={self.enable_openloop_smoother}, "
            f"enable_loop_closure={self.enable_loop_closure}, "
            f"save_map_on_exit={self.save_map_on_exit}, save_map_dir='{self.save_map_dir}', prefix='{self.save_map_prefix}'"
        )

    @staticmethod
    def _build_nav_path(poses, stamp):
        path = NavPath()
        path.header.frame_id = "camera_init"
        path.header.stamp = stamp
        for T in poses:
            ps = PoseStamped()
            ps.header.frame_id = "camera_init"
            ps.header.stamp = stamp
            ps.pose.position.x = float(T[0, 3])
            ps.pose.position.y = float(T[1, 3])
            ps.pose.position.z = float(T[2, 3])
            qx, qy, qz, qw = rot_to_quat(T[:3, :3])
            ps.pose.orientation.x = qx
            ps.pose.orientation.y = qy
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw
            path.poses.append(ps)
        return path

    @staticmethod
    def _build_loop_markers(opt_poses, loop_edges, n_merged, stamp):
        ma = MarkerArray()
        del_m = Marker()
        del_m.header.frame_id = "camera_init"
        del_m.header.stamp = stamp
        del_m.action = Marker.DELETEALL
        ma.markers.append(del_m)

        if not loop_edges or opt_poses is None:
            return ma

        # Cyan lines connecting loop-closed keyframe pairs (elevated slightly for visibility)
        lines = Marker()
        lines.header.frame_id = "camera_init"
        lines.header.stamp = stamp
        lines.ns = "loop_edges"
        lines.id = 0
        lines.type = Marker.LINE_LIST
        lines.action = Marker.ADD
        lines.pose.orientation.w = 1.0
        lines.scale.x = 0.12
        lines.color.r = 0.0
        lines.color.g = 0.95
        lines.color.b = 1.0
        lines.color.a = 0.95

        nodes = Marker()
        nodes.header.frame_id = "camera_init"
        nodes.header.stamp = stamp
        nodes.ns = "loop_nodes"
        nodes.id = 1
        nodes.type = Marker.SPHERE_LIST
        nodes.action = Marker.ADD
        nodes.pose.orientation.w = 1.0
        nodes.scale.x = 0.35
        nodes.scale.y = 0.35
        nodes.scale.z = 0.35
        nodes.color.r = 0.0
        nodes.color.g = 0.95
        nodes.color.b = 1.0
        nodes.color.a = 1.0

        n_p = len(opt_poses)
        for le in loop_edges:
            i, j = int(le["i"]), int(le["j"])
            if i >= n_p or j >= n_p:
                continue
            pi = opt_poses[i][:3, 3]
            pj = opt_poses[j][:3, 3]
            p_a = Point(x=float(pi[0]), y=float(pi[1]), z=float(pi[2]) + 0.35)
            p_b = Point(x=float(pj[0]), y=float(pj[1]), z=float(pj[2]) + 0.35)
            lines.points.append(p_a)
            lines.points.append(p_b)
            nodes.points.append(p_a)
            nodes.points.append(p_b)

        ma.markers.append(lines)
        ma.markers.append(nodes)

        # Floating status badge at latest loop node
        last_j = min(int(loop_edges[-1]["j"]), n_p - 1)
        pj = opt_poses[last_j][:3, 3]
        txt = Marker()
        txt.header.frame_id = "camera_init"
        txt.header.stamp = stamp
        txt.ns = "loop_banner"
        txt.id = 2
        txt.type = Marker.TEXT_VIEW_FACING
        txt.action = Marker.ADD
        txt.pose.position.x = float(pj[0])
        txt.pose.position.y = float(pj[1])
        txt.pose.position.z = float(pj[2]) + 2.8
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.55
        txt.color.r = 0.0
        txt.color.g = 1.0
        txt.color.b = 1.0
        txt.color.a = 1.0
        txt.text = f"LOOP CLOSED! ({len(loop_edges)} edges | {n_merged} trunks merged)"
        ma.markers.append(txt)
        return ma

    def _build_live_submap_provider(self, keyframes, raw_poses, half_window_m=18.0, ball_radius_m=12.0, voxel_size=0.22):
        """Assemble direction-invariant centered 12m omnidirectional ball submaps (+/-18m accumulation)."""
        with self.map_lock:
            scans_snap = dict(self.kf_scans_body)
        if len(scans_snap) < 10:
            return None
        travels = np.array([float(kf["travel_m"]) for kf in keyframes], dtype=np.float64)
        kf_ids = [int(kf["kf_id"]) for kf in keyframes]
        n_kf = len(keyframes)
        cache = {}
        r2_max = float(ball_radius_m) ** 2

        def get_submap_body(kf_idx):
            kf_idx = int(kf_idx)
            if kf_idx in cache:
                return cache[kf_idx]
            s0 = travels[kf_idx]
            lo = max(0, int(np.searchsorted(travels, s0 - half_window_m, side="left")))
            hi = min(n_kf, int(np.searchsorted(travels, s0 + half_window_m, side="right")))
            T_inv = se3_inv(raw_poses[kf_idx])
            chunks = []
            for k in range(lo, hi):
                pts_b = scans_snap.get(kf_ids[k])
                if pts_b is None or len(pts_b) == 0:
                    continue
                T_rel = T_inv @ raw_poses[k]
                chunks.append((T_rel[:3, :3] @ pts_b.astype(np.float64).T).T + T_rel[:3, 3])
            if not chunks:
                out = np.empty((0, 3), dtype=np.float64)
            else:
                pb = np.vstack(chunks)
                r2 = np.sum(pb[:, :2] ** 2, axis=1)
                pb = pb[(r2 <= r2_max) & (pb[:, 2] >= -3.0) & (pb[:, 2] <= 8.0)]
                out = voxel_downsample_xyz(pb.astype(np.float32), voxel_size).astype(np.float64)
            cache[kf_idx] = out
            return out

        return get_submap_body

    def _run_online_loop_and_pgo(self, force_full=False):
        """M4.5: Run semantic + geometric revisit loop detection with ICP verification & incremental SE(3) PGO."""
        with self.tracker_lock:
            with self.map_lock:
                payload = self.map_recorder.build_map_payload(
                    self.tracker,
                    self.T_imu_crect,
                    self.K,
                    self._summarize_timings(),
                    prune_weak=False,
                )

        keyframes = payload["keyframes"]
        landmarks = payload["landmarks"]
        if len(keyframes) < 20 or len(landmarks) < 6:
            return False, "Not enough keyframes/landmarks yet."

        raw_poses = [np.asarray(kf["T_w_imu"], dtype=np.float64) for kf in keyframes]
        n_kf = len(keyframes)

        # Build best available reference poses (SW-SBA open-loop smoothed poses when available)
        with self.pgo_lock:
            ol_base = list(self.openloop_poses) if (self.enable_openloop_smoother and self.openloop_poses is not None) else None
        if ol_base is not None and len(ol_base) > 0:
            pgo_init_poses = [T.copy() for T in ol_base[:n_kf]]
            for idx in range(len(pgo_init_poses), n_kf):
                pgo_init_poses.append(pgo_init_poses[-1] @ (se3_inv(raw_poses[idx - 1]) @ raw_poses[idx]))
        else:
            pgo_init_poses = raw_poses

        submap_provider = self._build_live_submap_provider(keyframes, raw_poses)

        if force_full:
            sem_edges, _ = detect_semantic_loop_edges(
                payload,
                SemanticTreeRelocalizer,
                self.reloc_cfg,
                build_local_submaps,
                mode="pos_diam_pca",
                min_travel_gap_m=self.loop_min_travel_gap_m,
                window_travel_m=15.0,
                stride_kf=5,
                min_edge_spacing_kf=15,
                ref_poses=pgo_init_poses,
                submap_provider=submap_provider,
            )
            geo_edges = detect_geometric_revisit_loop_edges(
                keyframes,
                pgo_init_poses,
                submap_provider,
                existing_edges=sem_edges,
                min_travel_gap_m=max(50.0, self.loop_min_travel_gap_m),
            )
            new_edges = sorted(sem_edges + geo_edges, key=lambda e: e["j"])
            if not new_edges:
                return False, "No verified semantic or geometric loop closures detected yet."
        else:
            # Fast incremental tail check: semantic global reloc + ICP verify, plus bidirectional geometric revisit
            cur_travel = float(keyframes[-1]["travel_m"])
            if cur_travel < self.loop_min_travel_gap_m + 5.0:
                return False, "Below min loop travel gap."

            with self.pgo_lock:
                existing = list(self.online_loop_edges)
            added_any = False

            hist_lms = [
                l for l in landmarks
                if l.get("last_travel_m") is not None
                and float(l["last_travel_m"]) <= cur_travel - self.loop_min_travel_gap_m
            ]
            if len(hist_lms) >= 3:
                tail_start = n_kf - 1
                while tail_start > 0 and (cur_travel - float(keyframes[tail_start]["travel_m"])) < 22.0:
                    tail_start -= 1
                tail_kfs = keyframes[tail_start:]
                min_req_trunks = 3 if submap_provider is not None else 4
                tail_submaps = build_local_submaps(
                    {"keyframes": tail_kfs},
                    window_travel_m=15.0,
                    min_landmarks=min_req_trunks,
                    stride_kf=5,
                )
                tail_submaps = [s for s in tail_submaps if (cur_travel - s["travel_m"]) <= 10.0 and len(s["trunks"]) >= min_req_trunks]
                if tail_submaps:
                    reloc = SemanticTreeRelocalizer(hist_lms, self.reloc_cfg)
                    lm_by_id = {int(l["id"]): l for l in landmarks}
                    kf_idx_by_id = {int(kf["kf_id"]): idx for idx, kf in enumerate(keyframes)}

                    for s in tail_submaps:
                        j_idx = kf_idx_by_id.get(int(s["anchor_kf_id"]))
                        if j_idx is None:
                            continue
                        if any(abs(j_idx - e["j"]) < 15 for e in existing):
                            continue
                        res = reloc.relocalize(s["trunks"], mode="pos_diam_pca")
                        if not res["success"]:
                            continue
                        if submap_provider is None and int(res["n_inliers"]) < 4:
                            continue

                        matched_prior_ids = [int(mid) for _, mid in res["matches"]]
                        matched_pairs = [
                            (int(s["trunks"][qi]["gt_landmark_id"]), int(mid)) for qi, mid in res["matches"]
                        ]
                        kf_votes = {}
                        for mid in matched_prior_ids:
                            for kid in lm_by_id[mid].get("kf_ids", []):
                                kf_votes[int(kid)] = kf_votes.get(int(kid), 0) + 1
                        if not kf_votes:
                            continue
                        max_v = max(kf_votes.values())
                        best_kfs = sorted(k for k, v in kf_votes.items() if v == max_v)
                        prior_kf_id = best_kfs[len(best_kfs) // 2]
                        i_idx = kf_idx_by_id.get(prior_kf_id)
                        if i_idx is None or j_idx - i_idx < 30:
                            continue

                        T_w_i = raw_poses[i_idx]
                        T_map_j = np.asarray(res["T_map_query"], dtype=np.float64)
                        Z_ij = se3_inv(T_w_i) @ T_map_j

                        # Unified kinematic reachability & tilt gate (evaluated on SW-SBA ref poses)
                        travel_gap = abs(float(keyframes[j_idx]["travel_m"]) - float(keyframes[i_idx]["travel_m"]))
                        T_pred_j = pgo_init_poses[i_idx] @ Z_ij
                        implied_drift = float(np.linalg.norm(T_pred_j[:3, 3] - pgo_init_poses[j_idx][:3, 3]))
                        if implied_drift > min(22.0, max(6.5, 0.06 * travel_gap)):
                            continue
                        tilt_err = float(
                            np.degrees(np.arccos(np.clip(float(np.dot(T_pred_j[:3, 2], pgo_init_poses[j_idx][:3, 2])), -1.0, 1.0)))
                        )
                        if tilt_err > 22.0:
                            continue

                        # Local 3D submap ICP geometric verification & refinement
                        icp_fit_sym = None
                        icp_rmse_m = None
                        if submap_provider is not None:
                            ver = verify_submap_pair_icp(
                                submap_provider(i_idx), submap_provider(j_idx), Z_ij, coarse_dist=0.90, fine_dist=0.32
                            )
                            fit_best = max(ver["fit_ji"], ver["fit_ij"])
                            if (
                                not ver["ok"]
                                or fit_best < 0.42
                                or ver["rmse_m"] > 0.18
                                or ver["dt_init_m"] > 1.0
                                or ver["dr_init_deg"] > 8.0
                            ):
                                continue
                            Z_ij = ver["Z_icp"]
                            icp_fit_sym = round(fit_best, 3)
                            icp_rmse_m = round(ver["rmse_m"], 4)

                        existing.append(
                            {
                                "i": i_idx,
                                "j": j_idx,
                                "prior_kf_id": prior_kf_id,
                                "revisit_kf_id": int(s["anchor_kf_id"]),
                                "travel_i": float(keyframes[i_idx]["travel_m"]),
                                "travel_j": float(keyframes[j_idx]["travel_m"]),
                                "Z_ij": Z_ij,
                                "n_inliers": int(res["n_inliers"]),
                                "pos_rmse_m": float(res["pos_rmse_m"]),
                                "score": float(res["score"]),
                                "matched_pairs": matched_pairs,
                                "source": "semantic_trunk_icp" if submap_provider is not None else "semantic_trunk",
                                "icp_fit_sym": icp_fit_sym,
                                "icp_rmse_m": icp_rmse_m,
                            }
                        )
                        added_any = True

            # Bidirectional geometric revisit fallback on newest keyframe (for 180-deg opposite revisits)
            if submap_provider is not None:
                geo_tail = detect_geometric_revisit_loop_edges(
                    keyframes,
                    pgo_init_poses,
                    submap_provider,
                    existing_edges=existing,
                    min_travel_gap_m=max(50.0, self.loop_min_travel_gap_m),
                    j_indices=[n_kf - 1],
                )
                if geo_tail:
                    existing.extend(geo_tail)
                    added_any = True

            if not added_any:
                return False, "No new loop closure edge on tail."
            existing.sort(key=lambda e: e["j"])
            new_edges = existing

        # Solve incremental SE(3) Pose Graph Optimization (active-subgraph + warm-start + chain contraction / optional GTSAM iSAM2)
        if force_full or len(self.inc_pgo.loop_edges) == 0:
            self.inc_pgo.reset()
            self.inc_pgo.sync_odometry(pgo_init_poses)
            opt_poses, pgo_stats = self.inc_pgo.add_loop_edges(new_edges, force_full=force_full)
        else:
            self.inc_pgo.sync_odometry(pgo_init_poses)
            opt_poses, pgo_stats = self.inc_pgo.add_loop_edges(new_edges, force_full=False)
        opt_landmarks, merged_pairs, _ = rebuild_global_landmarks_after_pgo(payload, opt_poses, new_edges)

        with self.lidar_lock:
            bg_raw = self.bg_map.points.copy()
        with self.trunk_lock:
            trunk_raw = self.trunk_map.points.copy()

        opt_bg, _ = deform_point_cloud_by_keyframes(
            bg_raw, raw_poses, opt_poses, landmarks=landmarks, keyframes=keyframes, is_trunk_cloud=False
        )
        opt_trunk, _ = deform_point_cloud_by_keyframes(
            trunk_raw, raw_poses, opt_poses, landmarks=landmarks, keyframes=keyframes, is_trunk_cloud=True
        )
        T_tail = opt_poses[-1] @ se3_inv(raw_poses[-1])

        with self.pgo_lock:
            self.online_loop_edges = new_edges
            self.opt_poses = opt_poses
            self.opt_landmarks = opt_landmarks
            self.opt_merged_pairs = merged_pairs
            self.opt_bg_pts = opt_bg.astype(np.float32)
            self.opt_trunk_pts = opt_trunk.astype(np.float32)
            self._opt_bg_raw_len = len(bg_raw)
            self._opt_trunk_raw_len = len(trunk_raw)
            self.opt_n_kfs = len(opt_poses)
            self.pgo_n_kfs = len(opt_poses)
            self.T_opt_raw_tail = T_tail
            self.last_pgo_stats = pgo_stats

        # Immediately refresh RViz topics!
        stamp = rospy.Time.from_sec(float(keyframes[-1]["stamp"]))
        self.pub_opt_path.publish(self._build_nav_path(opt_poses, stamp))
        self.pub_loop_markers.publish(self._build_loop_markers(opt_poses, new_edges, len(merged_pairs), stamp))
        if len(opt_bg) > 0:
            self.pub_bg_map.publish(pack_xyzrgb_uniform_pc2(opt_bg, self.bg_rgb, "camera_init", stamp))
        if len(opt_trunk) > 0:
            self.pub_matched_map.publish(pack_xyzrgb_uniform_pc2(opt_trunk, self.trunk_rgb, "camera_init", stamp))
        self.pub_markers.publish(self.build_trunk_markers(stamp))

        msg = (
            f"[ONLINE LOOP CLOSURE | {pgo_stats.get('backend', 'inc')}] {len(new_edges)} edges | "
            f"active={pgo_stats.get('n_active_nodes', len(opt_poses))}/{len(opt_poses)} "
            f"(contract={pgo_stats.get('contracted', False)}) | {pgo_stats.get('iters', 0)} iters "
            f"({pgo_stats.get('solve_ms', 0.0):.1f} ms) | loop res: "
            f"{pgo_stats.get('init_loop_trans_med_m', 0.0):.2f}m -> {pgo_stats.get('final_loop_trans_med_cm', 0.0):.2f}cm | "
            f"Landmarks: {len(landmarks)} -> {len(opt_landmarks)} ({len(merged_pairs)} loop pairs merged)"
        )
        rospy.loginfo(f"[semantic_trunk] {msg}")
        return True, msg

    def _run_online_openloop_smoother(self):
        """Causal open-loop sliding-window semantic-geometric BA (ZERO loop closure)."""
        with self.tracker_lock:
            with self.map_lock:
                payload = self.map_recorder.build_map_payload(
                    self.tracker,
                    self.T_imu_crect,
                    self.K,
                    self._summarize_timings(),
                    prune_weak=False,
                )
        keyframes = payload["keyframes"]
        landmarks = payload["landmarks"]
        K = len(keyframes)
        if K < self.openloop_cfg.min_window_kfs:
            return False, "Not enough keyframes for open-loop window."

        raw_poses = [np.asarray(kf["T_w_imu"], dtype=np.float64) for kf in keyframes]
        travels = [float(kf["travel_m"]) for kf in keyframes]

        with self.pgo_lock:
            prev_ol = list(self.openloop_poses) if self.openloop_poses is not None else None
            has_loop = len(self.online_loop_edges) > 0

        # Initialize/propagate causal open-loop poses up to current keyframe K-1
        if prev_ol is None or len(prev_ol) == 0:
            cur_poses = [T.copy() for T in raw_poses]
        else:
            cur_poses = [T.copy() for T in prev_ol[:K]]
            for idx in range(len(cur_poses), K):
                Z_step = se3_inv(raw_poses[idx - 1]) @ raw_poses[idx]
                cur_poses.append(cur_poses[-1] @ Z_step)

        # Slice causal sliding window covering last window_travel_m meters
        k_end = K - 1
        k_start = k_end
        while k_start > 0 and (travels[k_end] - travels[k_start]) < self.openloop_cfg.window_travel_m:
            k_start -= 1
        k_start = max(k_start, k_end - self.openloop_cfg.max_window_kfs + 1)

        win_odom = []
        for idx in range(k_start, k_end):
            Z_ij = se3_inv(raw_poses[idx]) @ raw_poses[idx + 1]
            ds = float(np.linalg.norm(Z_ij[:3, 3]))
            dth = float(np.linalg.norm(so3_log(Z_ij[:3, :3])))
            win_odom.append((Z_ij, ds, dth))

        win_obs, _ = _extract_window_observations(keyframes, k_start, k_end, self.openloop_cfg)
        win_gnd = []
        if self.openloop_cfg.enable_ground_normal:
            for local_i, gk in enumerate(range(k_start, k_end + 1)):
                nb = keyframes[gk].get("ground_normal_body")
                if nb is not None and len(nb) == 3:
                    v = np.asarray(nb, dtype=np.float64)
                    vn = float(np.linalg.norm(v))
                    if vn > 1e-6:
                        win_gnd.append({"kf_idx": local_i, "n_body": v / vn, "weight": 1.0})

        if not win_obs and not win_gnd:
            return False, "No semantic trunk or ground observations in current window."

        win_cfg = OpenLoopSemanticConfig(
            **{**self.openloop_cfg.__dict__, "max_iters": self.openloop_cfg.incremental_max_iters}
        )
        opt_win, _, ol_stats = solve_semantic_window(
            init_poses=cur_poses[k_start : k_end + 1],
            odom_rel=win_odom,
            obs_list=win_obs,
            lm_init=None,
            ground_obs=win_gnd,
            anchor_pose=cur_poses[k_start],
            cfg=win_cfg,
        )
        cur_poses[k_start : k_end + 1] = opt_win
        T_ol_tail = cur_poses[-1] @ se3_inv(raw_poses[-1])

        stamp = rospy.Time.from_sec(float(keyframes[-1]["stamp"]))
        self.pub_openloop_path.publish(self._build_nav_path(cur_poses, stamp))

        # Before any loop closure triggers (or in pure open-loop mode), also refresh RViz opt_path
        # and periodically deform full clouds (every 20m to avoid GIL/CPU contention with YOLOE).
        if not has_loop:
            do_cloud_deform = (travels[-1] - self._last_ol_cloud_deform_travel) >= 20.0
            opt_bg = None
            opt_trunk = None
            bg_raw_len = 0
            trunk_raw_len = 0
            if do_cloud_deform:
                self._last_ol_cloud_deform_travel = travels[-1]
                with self.lidar_lock:
                    bg_raw = self.bg_map.points.copy()
                with self.trunk_lock:
                    trunk_raw = self.trunk_map.points.copy()
                bg_raw_len = len(bg_raw)
                trunk_raw_len = len(trunk_raw)
                opt_bg, _ = deform_point_cloud_by_keyframes(
                    bg_raw, raw_poses, cur_poses, landmarks=landmarks, keyframes=keyframes, is_trunk_cloud=False
                )
                opt_trunk, _ = deform_point_cloud_by_keyframes(
                    trunk_raw, raw_poses, cur_poses, landmarks=landmarks, keyframes=keyframes, is_trunk_cloud=True
                )
            with self.pgo_lock:
                self.openloop_poses = cur_poses
                self.openloop_n_kfs = K
                self.T_ol_raw_tail = T_ol_tail
                self.last_openloop_stats = ol_stats
                if len(self.online_loop_edges) == 0:
                    self.opt_poses = cur_poses
                    if opt_bg is not None:
                        self.opt_bg_pts = opt_bg.astype(np.float32)
                        self._opt_bg_raw_len = bg_raw_len
                    if opt_trunk is not None:
                        self.opt_trunk_pts = opt_trunk.astype(np.float32)
                        self._opt_trunk_raw_len = trunk_raw_len
                    self.opt_n_kfs = K
                    self.T_opt_raw_tail = T_ol_tail
            self.pub_opt_path.publish(self._build_nav_path(cur_poses, stamp))
            if opt_bg is not None and len(opt_bg) > 0:
                self.pub_bg_map.publish(pack_xyzrgb_uniform_pc2(opt_bg, self.bg_rgb, "camera_init", stamp))
            if opt_trunk is not None and len(opt_trunk) > 0:
                self.pub_matched_map.publish(pack_xyzrgb_uniform_pc2(opt_trunk, self.trunk_rgb, "camera_init", stamp))
        else:
            with self.pgo_lock:
                self.openloop_poses = cur_poses
                self.openloop_n_kfs = K
                self.T_ol_raw_tail = T_ol_tail
                self.last_openloop_stats = ol_stats

        msg = (
            f"[OPEN-LOOP SW-SBA] win=[{k_start}..{k_end}] ({ol_stats.get('n_lms', 0)} trunks, "
            f"{ol_stats.get('n_gnd', 0)} gnd) | {ol_stats.get('iters', 0)} iters ({ol_stats.get('solve_ms', 0.0):.0f} ms)"
        )
        rospy.loginfo(f"[semantic_trunk] {msg}")
        return True, msg

    def loop_closure_loop(self):
        while not rospy.is_shutdown():
            did_work = False
            if self.loop_event.is_set():
                self.loop_event.clear()
                did_work = True
                force = self._loop_force_full
                self._loop_force_full = False
                try:
                    self._run_online_loop_and_pgo(force_full=force)
                except Exception as exc:
                    rospy.logwarn(f"[semantic_trunk] Online loop-closure/PGO warning: {exc}")

            if self.openloop_event.is_set():
                self.openloop_event.clear()
                did_work = True
                try:
                    self._run_online_openloop_smoother()
                except Exception as exc:
                    rospy.logwarn(f"[semantic_trunk] Open-loop SW-SBA warning: {exc}")

            if not did_work:
                time.sleep(0.05)

    def handle_optimize_map(self, _req):
        if not self.enable_geometry:
            return TriggerResponse(success=False, message="enable_geometry is False.")
        try:
            ok, msg = self._run_online_loop_and_pgo(force_full=True)
            return TriggerResponse(success=ok, message=msg)
        except Exception as exc:
            return TriggerResponse(success=False, message=f"Optimize failed: {exc}")

    def build_trunk_markers(self, stamp):
        ma = MarkerArray()
        # Clear previous markers cleanly so updated cylinders/labels never ghost
        del_m = Marker()
        del_m.header.frame_id = "camera_init"
        del_m.header.stamp = stamp
        del_m.action = Marker.DELETEALL
        ma.markers.append(del_m)

        with self.pgo_lock:
            opt_lms = list(self.opt_landmarks) if self.opt_landmarks is not None else None

        if opt_lms is not None:
            items = [
                (
                    int(l["id"]),
                    np.asarray(l["p0_dbh"], dtype=np.float64),
                    np.asarray(l["pca_axis"], dtype=np.float64),
                    float(l["diameter_mm"]),
                    float(l.get("t_min_m", -0.8)),
                    float(l.get("t_max_m", 1.2)),
                    float(l["inclination_deg"]),
                    float(l["dist_origin_m"]),
                    len(l.get("merged_loop_ids", [])) > 0,
                )
                for l in opt_lms
            ]
        else:
            with self.tracker_lock:
                landmarks = list(self.tracker.all_confirmed_landmarks())
            items = [
                (
                    int(trk.track_id),
                    trk.p0,
                    trk.v,
                    float(trk.diam_mm),
                    float(trk.t_min),
                    float(trk.t_max),
                    float(trk.inclination_deg),
                    float(trk.dist_origin),
                    False,
                )
                for trk in landmarks
            ]

        for tid, p0, v, diam_mm, t_min, t_max, inc_deg, dist_orig, is_loop_merged in items:
            diam_m = max(0.06, diam_mm * 1e-3)
            t_lo = min(-0.6, t_min)
            t_hi = max(0.8, t_max)
            height = float(np.clip(t_hi - t_lo, 1.0, 6.0))
            p_mid = p0 + 0.5 * (t_lo + t_hi) * v
            p_bot = p0 + t_lo * v
            p_top = p0 + t_hi * v
            qx, qy, qz, qw = axis_z_to_vec_quat(v)

            # 1. Translucent 3D fitted cylinder (cyan-green for loop-merged trees!)
            cyl = Marker()
            cyl.header.frame_id = "camera_init"
            cyl.header.stamp = stamp
            cyl.ns = "trunk_cylinders"
            cyl.id = tid
            cyl.type = Marker.CYLINDER
            cyl.action = Marker.ADD
            cyl.pose.position.x = float(p_mid[0])
            cyl.pose.position.y = float(p_mid[1])
            cyl.pose.position.z = float(p_mid[2])
            cyl.pose.orientation.x = qx
            cyl.pose.orientation.y = qy
            cyl.pose.orientation.z = qz
            cyl.pose.orientation.w = qw
            cyl.scale.x = diam_m
            cyl.scale.y = diam_m
            cyl.scale.z = height
            if is_loop_merged:
                cyl.color.r = 0.05
                cyl.color.g = 0.95
                cyl.color.b = 0.95
                cyl.color.a = 0.62
            else:
                cyl.color.r = 0.15
                cyl.color.g = 0.95
                cyl.color.b = 0.40
                cyl.color.a = 0.45
            ma.markers.append(cyl)

            # 2. Bright yellow 3D PCA principal axis arrow
            arr = Marker()
            arr.header.frame_id = "camera_init"
            arr.header.stamp = stamp
            arr.ns = "trunk_pca_axes"
            arr.id = tid
            arr.type = Marker.ARROW
            arr.action = Marker.ADD
            arr.points = [
                Point(x=float(p_bot[0]), y=float(p_bot[1]), z=float(p_bot[2])),
                Point(x=float(p_top[0]), y=float(p_top[1]), z=float(p_top[2])),
            ]
            arr.scale.x = 0.045
            arr.scale.y = 0.10
            arr.scale.z = 0.16
            arr.color.r = 1.0
            arr.color.g = 0.92
            arr.color.b = 0.05
            arr.color.a = 0.95
            ma.markers.append(arr)

            # 3. Red sphere at DBH (z_gnd + 1.3m) anchor point p0
            sph = Marker()
            sph.header.frame_id = "camera_init"
            sph.header.stamp = stamp
            sph.ns = "trunk_dbh_anchors"
            sph.id = tid
            sph.type = Marker.SPHERE
            sph.action = Marker.ADD
            sph.pose.position.x = float(p0[0])
            sph.pose.position.y = float(p0[1])
            sph.pose.position.z = float(p0[2])
            sph.pose.orientation.w = 1.0
            sph.scale.x = 0.14
            sph.scale.y = 0.14
            sph.scale.z = 0.14
            sph.color.r = 1.0
            sph.color.g = 0.15
            sph.color.b = 0.15
            sph.color.a = 1.0
            ma.markers.append(sph)

            # 4. Floating text label above trunk
            txt = Marker()
            txt.header.frame_id = "camera_init"
            txt.header.stamp = stamp
            txt.ns = "trunk_labels"
            txt.id = tid
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = float(p_top[0])
            txt.pose.position.y = float(p_top[1])
            txt.pose.position.z = float(p_top[2] + 0.45)
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.35
            txt.color.r = 0.3 if is_loop_merged else 1.0
            txt.color.g = 1.0
            txt.color.b = 1.0
            txt.color.a = 0.95
            lc_tag = " [LC]" if is_loop_merged else ""
            txt.text = (
                f"T#{tid}{lc_tag} D:{diam_mm/10.0:.1f}cm\n"
                f"Inc:{inc_deg:.1f}deg d:{dist_orig:.1f}m"
            )
            ma.markers.append(txt)

        return ma

    def save_maps(self):
        if not self.save_map_dir:
            return False, "save_map_dir is empty; skipped saving."

        with self.lidar_lock:
            bg_pts = self.bg_map.points.copy()
        with self.trunk_lock:
            trunk_pts = self.trunk_map.points.copy()
        with self.tracker_lock:
            n_lm_now = len(self.tracker.all_confirmed_landmarks())
        with self.map_lock:
            n_kf_now = len(self.map_recorder.keyframes)

        if len(bg_pts) == 0 and len(trunk_pts) == 0 and n_lm_now == 0 and n_kf_now == 0:
            return False, "Maps, keyframes and landmarks are empty; nothing to save."

        os.makedirs(self.save_map_dir, exist_ok=True)
        saved_files = []

        if len(trunk_pts) > 0:
            trunk_rgb = np.tile(np.array([self.trunk_rgb], dtype=np.uint8), (len(trunk_pts), 1))
            trunk_path = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_trunks_only.pcd")
            save_pcd(trunk_path, trunk_pts, trunk_rgb)
            saved_files.append(f"{trunk_path} ({len(trunk_pts)} pts)")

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
        elif len(trunk_pts) > 0:
            full_pts = trunk_pts
            full_rgb = np.tile(np.array([self.trunk_rgb], dtype=np.uint8), (len(trunk_pts), 1))
        else:
            full_pts = np.empty((0, 3), dtype=np.float32)
            full_rgb = np.empty((0, 3), dtype=np.uint8)

        if len(full_pts) > 0:
            full_path = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_full_map.pcd")
            save_pcd(full_path, full_pts, full_rgb)
            saved_files.append(f"{full_path} ({len(full_pts)} pts)")

        if self.enable_geometry:
            with self.tracker_lock:
                with self.map_lock:
                    payload, map_saved = self.map_recorder.save_all(
                        self.save_map_dir,
                        self.save_map_prefix,
                        self.tracker,
                        self.T_imu_crect,
                        self.K,
                        self._summarize_timings(),
                        prune_weak=self.prune_weak_on_save,
                    )
            saved_files.extend(map_saved)

            # Open-loop SW-SBA final pass & export (also works when enable_loop_closure:=false!)
            if self.enable_openloop_smoother:
                with self.pgo_lock:
                    need_ol_final = len(payload["keyframes"]) > self.openloop_n_kfs
                if need_ol_final:
                    try:
                        self._run_online_openloop_smoother()
                    except Exception as exc:
                        rospy.logwarn(f"[semantic_trunk] Final open-loop SW-SBA warning: {exc}")

                with self.pgo_lock:
                    ol_poses = list(self.openloop_poses) if self.openloop_poses is not None else None
                    has_loops_saved = len(self.online_loop_edges) > 0
                if ol_poses is not None and len(ol_poses) == len(payload["keyframes"]):
                    ol_tum = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_openloop_trajectory.tum")
                    with open(ol_tum, "w") as f:
                        f.write("# timestamp tx ty tz qx qy qz qw\n")
                        for kf, T in zip(payload["keyframes"], ol_poses):
                            qx, qy, qz, qw = rot_to_quat(T[:3, :3])
                            f.write(
                                f"{kf['stamp']:.6f} {T[0,3]:.6f} {T[1,3]:.6f} {T[2,3]:.6f} "
                                f"{qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n"
                            )
                    saved_files.append(f"{ol_tum} ({len(ol_poses)} poses)")

                    if not self.enable_loop_closure or not has_loops_saved:
                        raw_p_all = [np.asarray(kf["T_w_imu"], dtype=np.float64) for kf in payload["keyframes"]]
                        if len(trunk_pts) > 0:
                            ol_trk, _ = deform_point_cloud_by_keyframes(
                                trunk_pts, raw_p_all, ol_poses,
                                landmarks=payload["landmarks"], keyframes=payload["keyframes"], is_trunk_cloud=True,
                            )
                            ol_trk_p = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_openloop_trunks_only.pcd")
                            save_pcd(ol_trk_p, ol_trk, np.tile(np.array([self.trunk_rgb], dtype=np.uint8), (len(ol_trk), 1)))
                            saved_files.append(f"{ol_trk_p} ({len(ol_trk)} pts)")
                        else:
                            ol_trk = np.empty((0, 3), dtype=np.float32)
                        if len(bg_pts) > 0:
                            ol_bg, _ = deform_point_cloud_by_keyframes(
                                bg_pts, raw_p_all, ol_poses,
                                landmarks=payload["landmarks"], keyframes=payload["keyframes"], is_trunk_cloud=False,
                            )
                            if len(ol_trk) > 0:
                                tree_olt = cKDTree(ol_trk)
                                d_olb, _ = tree_olt.query(ol_bg, k=1, distance_upper_bound=0.10)
                                bg_olc = ol_bg[~np.isfinite(d_olb)]
                                f_ol_pts = np.vstack([bg_olc, ol_trk])
                                f_ol_rgb = np.vstack([
                                    np.tile(np.array([self.bg_rgb], dtype=np.uint8), (len(bg_olc), 1)),
                                    np.tile(np.array([self.trunk_rgb], dtype=np.uint8), (len(ol_trk), 1)),
                                ])
                            else:
                                f_ol_pts = ol_bg
                                f_ol_rgb = np.tile(np.array([self.bg_rgb], dtype=np.uint8), (len(ol_bg), 1))
                            ol_full_p = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_openloop_full_map.pcd")
                            save_pcd(ol_full_p, f_ol_pts, f_ol_rgb)
                            saved_files.append(f"{ol_full_p} ({len(f_ol_pts)} pts)")

            # M4.5: Run final full-trajectory PGO pass (if loop closure enabled & frames added) and export opt outputs
            if self.enable_loop_closure:
                with self.pgo_lock:
                    need_final = (len(payload["keyframes"]) > self.pgo_n_kfs) or (len(self.online_loop_edges) == 0)
                if need_final:
                    try:
                        self._run_online_loop_and_pgo(force_full=True)
                    except Exception as exc:
                        rospy.logwarn(f"[semantic_trunk] Final PGO pass warning: {exc}")

                with self.pgo_lock:
                    opt_poses = list(self.opt_poses) if self.opt_poses is not None else None
                    opt_lms = list(self.opt_landmarks) if self.opt_landmarks is not None else None
                    opt_bg = self.opt_bg_pts.copy() if self.opt_bg_pts is not None else None
                    opt_trk = self.opt_trunk_pts.copy() if self.opt_trunk_pts is not None else None
                    merged_pairs = list(self.opt_merged_pairs)
                    pgo_stats = dict(self.last_pgo_stats)

                if opt_poses is not None and len(opt_poses) == len(payload["keyframes"]):
                    opt_tum = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_opt_trajectory.tum")
                    with open(opt_tum, "w") as f:
                        f.write("# timestamp tx ty tz qx qy qz qw\n")
                        for kf, T in zip(payload["keyframes"], opt_poses):
                            qx, qy, qz, qw = rot_to_quat(T[:3, :3])
                            f.write(
                                f"{kf['stamp']:.6f} {T[0,3]:.6f} {T[1,3]:.6f} {T[2,3]:.6f} "
                                f"{qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n"
                            )
                    saved_files.append(f"{opt_tum} ({len(opt_poses)} poses)")

                if opt_lms is not None:
                    opt_lm_json = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_opt_landmarks.json")
                    with open(opt_lm_json, "w") as f:
                        json.dump(
                            {
                                "frame_id": "camera_init",
                                "num_landmarks_before_pgo": len(payload["landmarks"]),
                                "num_landmarks_after_pgo": len(opt_lms),
                                "pgo_stats": pgo_stats,
                                "merged_loop_pairs": merged_pairs,
                                "landmarks": opt_lms,
                            },
                            f,
                            indent=2,
                        )
                    saved_files.append(f"{opt_lm_json} ({len(opt_lms)} trunks)")

                if opt_trk is not None and len(opt_trk) > 0:
                    opt_trk_path = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_opt_trunks_only.pcd")
                    save_pcd(opt_trk_path, opt_trk, np.tile(np.array([self.trunk_rgb], dtype=np.uint8), (len(opt_trk), 1)))
                    saved_files.append(f"{opt_trk_path} ({len(opt_trk)} pts)")

                if opt_bg is not None and len(opt_bg) > 0:
                    if opt_trk is not None and len(opt_trk) > 0:
                        tree_ot = cKDTree(opt_trk)
                        d_ob, _ = tree_ot.query(opt_bg, k=1, distance_upper_bound=0.10)
                        bg_c = opt_bg[~np.isfinite(d_ob)]
                        f_pts = np.vstack([bg_c, opt_trk])
                        f_rgb = np.vstack([
                            np.tile(np.array([self.bg_rgb], dtype=np.uint8), (len(bg_c), 1)),
                            np.tile(np.array([self.trunk_rgb], dtype=np.uint8), (len(opt_trk), 1)),
                        ])
                    else:
                        f_pts = opt_bg
                        f_rgb = np.tile(np.array([self.bg_rgb], dtype=np.uint8), (len(opt_bg), 1))
                    opt_full_path = os.path.join(self.save_map_dir, f"{self.save_map_prefix}_opt_full_map.pcd")
                    save_pcd(opt_full_path, f_pts, f_rgb)
                    saved_files.append(f"{opt_full_path} ({len(f_pts)} pts)")

        return True, "Saved semantic outputs: " + " | ".join(saved_files)

    def _summarize_timings(self):
        if not self.timing_stats:
            return {}
        arr = np.array(self.timing_stats, dtype=np.float64)
        return {
            "frames_processed": int(len(arr)),
            "mean_seg_ms": round(float(arr[:, 0].mean()), 2),
            "mean_skel_ms": round(float(arr[:, 1].mean()), 2),
            "mean_match_ms": round(float(arr[:, 2].mean()), 2),
            "mean_geom3d_ms": round(float(arr[:, 3].mean()), 2),
            "mean_total_ms": round(float(arr[:, 4].mean()), 2),
        }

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
            ts = self._summarize_timings()
            if ts:
                print(f"[semantic_trunk] Timing summary: {ts}", flush=True)
        except Exception as exc:
            print(f"[semantic_trunk] Failed to save outputs on exit: {exc}", flush=True)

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
            with self.pgo_lock:
                opt_bg = self.opt_bg_pts
                raw_len = self._opt_bg_raw_len
                T_tail = self.T_opt_raw_tail.copy()
            if opt_bg is not None and len(opt_bg) > 0:
                if len(bg_pts) > raw_len:
                    new_pts = bg_pts[raw_len:].astype(np.float64)
                    new_opt = ((T_tail[:3, :3] @ new_pts.T).T + T_tail[:3, 3]).astype(np.float32)
                    pub_pts = np.vstack([opt_bg, new_opt])
                else:
                    pub_pts = opt_bg
            else:
                pub_pts = bg_pts
            self.pub_bg_map.publish(
                pack_xyzrgb_uniform_pc2(pub_pts, self.bg_rgb, "camera_init", msg.header.stamp)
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
            T_w_crect = (T_w_imu @ self.T_imu_crect) if T_w_imu is not None else None
            kf_id, travel_m = None, None
            if T_w_imu is not None:
                with self.map_lock:
                    kf_id, travel_m = self.map_recorder.next_keyframe_meta(T_w_imu)

            with self.lidar_lock:
                local_lidar = (
                    np.vstack(list(self.lidar_frames))
                    if len(self.lidar_frames) > 0
                    else np.empty((0, 3), dtype=np.float32)
                )

            vis = img_bgr.copy()
            matched_pts_all = []
            rgbd_pts_all = []
            frame_obs = []
            frame_draw_meta = []

            skel_ms_sum, match_ms_sum, geom3d_ms_sum = 0.0, 0.0, 0.0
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

                for i, m in enumerate(masks):
                    # Option A: 2D skeleton fork removal + vision normal-ray fallback diameter
                    if self.enable_geometry:
                        skel_info = extract_main_trunk_skeleton_and_vis_diam(m, boxes[i], depth, self.K, self.geom_cfg)
                        active_mask = skel_info["main_mask"]
                        skel_ms_sum += skel_info["t_skel_ms"] + skel_info["t_vis_diam_ms"]
                    else:
                        skel_info = None
                        active_mask = m

                    t_m0 = time.perf_counter()
                    pts_c = self.mask_to_camera_cloud(active_mask, depth)
                    n_lpts = 0
                    used_fallback = False
                    geom = None

                    if T_w_crect is not None and len(pts_c) >= 15:
                        pts_w_obj = (T_w_crect[:3, :3] @ pts_c.T).T + T_w_crect[:3, 3]
                        rgbd_pts_all.append(pts_w_obj.astype(np.float32))
                        matched_l = self.match_with_lidar(pts_w_obj, local_lidar, T_w_crect[:3, 3])
                        match_ms_sum += (time.perf_counter() - t_m0) * 1000.0

                        pts_for_geom = None
                        if len(matched_l) >= self.min_matched_pts:
                            n_lpts = len(matched_l)
                            n_matched_inst += 1
                            matched_pts_all.append(matched_l)
                            pts_for_geom = matched_l
                            with self.trunk_lock:
                                self.trunk_map.add(matched_l)
                        elif self.fallback_rgbd:
                            pts_fb = voxel_downsample_xyz(pts_w_obj.astype(np.float32), self.local_voxel)
                            if len(pts_fb) >= self.min_matched_pts:
                                n_lpts = len(pts_fb)
                                used_fallback = True
                                n_matched_inst += 1
                                matched_pts_all.append(pts_fb)
                                pts_for_geom = pts_fb
                                with self.trunk_lock:
                                    self.trunk_map.add(pts_fb)

                        if self.enable_geometry and pts_for_geom is not None:
                            geom = estimate_trunk_3d_geometry(
                                pts_for_geom,
                                local_lidar,
                                T_w_crect[:3, 3],
                                d_vis_mm=skel_info["d_vis_mm"] if skel_info else 0.0,
                                cfg=self.geom_cfg,
                            )
                            geom3d_ms_sum += geom["t_total_3d_ms"]
                            if geom["valid"] and geom["geom_pass"]:
                                geom["conf"] = float(confs[i])
                                frame_obs.append((i, geom))
                    else:
                        match_ms_sum += (time.perf_counter() - t_m0) * 1000.0

                    frame_draw_meta.append((i, m, active_mask, boxes[i], confs[i], n_lpts, used_fallback, skel_info, geom))

            # Cross-frame Trunk3DTracker update + M3.1/M3.2 keyframe co-visibility recording
            det_to_trk = {}
            obs_track_pairs = []
            if self.enable_geometry and T_w_imu is not None:
                obs_only = [g for _, g in frame_obs]
                with self.tracker_lock:
                    local_map = self.tracker.update(
                        obs_only, stamp=t_img, kf_id=kf_id, travel_m=travel_m
                    )
                for obs_k, (orig_i, geom_item) in enumerate(frame_obs):
                    if obs_k in local_map:
                        trk = local_map[obs_k]
                        det_to_trk[orig_i] = trk
                        obs_track_pairs.append((geom_item, trk))
                ground_obs = None
                if self.enable_openloop_smoother and self.enable_ground_normal and len(local_lidar) >= 80:
                    ground_obs = extract_local_ground_normal_body(local_lidar, T_w_imu)
                # Cache compact body-frame scan (~250 pts @ 0.35m) for direction-invariant submap ICP loop verify
                kf_scan_b = None
                with self.lidar_lock:
                    last_scan_w = self.lidar_frames[-1] if len(self.lidar_frames) > 0 else None
                if last_scan_w is not None and len(last_scan_w) > 0:
                    R_wi, t_wi = T_w_imu[:3, :3], T_w_imu[:3, 3]
                    pb = (R_wi.T @ (last_scan_w.astype(np.float64) - t_wi).T).T
                    r2 = np.sum(pb[:, :2] ** 2, axis=1)
                    pb = pb[(r2 <= 18.0 ** 2) & (pb[:, 2] >= -2.5) & (pb[:, 2] <= 7.0)]
                    if len(pb) > 0:
                        kf_scan_b = voxel_downsample_xyz(pb.astype(np.float32), 0.35)
                with self.map_lock:
                    self.map_recorder.record_keyframe(
                        kf_id, t_img, travel_m, T_w_imu, T_w_crect, obs_track_pairs, ground_obs=ground_obs
                    )
                    if kf_scan_b is not None:
                        self.kf_scans_body[int(kf_id)] = kf_scan_b
                self._frame_counter += 1
                # Trigger non-blocking causal open-loop SW-SBA every openloop_stride_m
                if (
                    self.enable_openloop_smoother
                    and self._frame_counter >= self.openloop_cfg.min_window_kfs
                    and (travel_m - self._last_openloop_travel) >= self.openloop_stride_m
                ):
                    self._last_openloop_travel = travel_m
                    self.openloop_event.set()
                # Trigger non-blocking background loop-closure check every loop_check_interval_m
                if (
                    self.enable_loop_closure
                    and travel_m >= self.loop_min_travel_gap_m + 5.0
                    and (travel_m - self._last_loop_check_travel) >= self.loop_check_interval_m
                ):
                    self._last_loop_check_travel = travel_m
                    self.loop_event.set()

                # Publish raw & (if PGO active) optimized paths every 5 frames
                if self._frame_counter % 5 == 0:
                    with self.map_lock:
                        raw_kfs = [np.asarray(k["T_w_imu"], dtype=np.float64) for k in self.map_recorder.keyframes]
                    self.pub_raw_path.publish(self._build_nav_path(raw_kfs, stamp))
                    with self.pgo_lock:
                        opt_p = list(self.opt_poses) if self.opt_poses is not None else None
                        n_opt = self.opt_n_kfs
                        T_tail = self.T_opt_raw_tail.copy()
                    if opt_p is not None:
                        if len(raw_kfs) > n_opt:
                            opt_live = opt_p + [T_tail @ T for T in raw_kfs[n_opt:]]
                        else:
                            opt_live = opt_p
                        self.pub_opt_path.publish(self._build_nav_path(opt_live, stamp))

            # Draw 2D segmented image + pruned skeleton + tracked semantic labels
            bgr_col = self.trunk_bgr
            for i, m_raw, active_mask, box, conf, n_lpts, used_fb, skel_info, geom in frame_draw_meta:
                vis[active_mask] = (0.45 * vis[active_mask] + 0.55 * np.array(bgr_col, dtype=np.float32)).astype(np.uint8)
                contours, _ = cv2.findContours(active_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, contours, -1, bgr_col, 2)

                if skel_info is not None:
                    poly = skel_info["polyline_global"]
                    if len(poly) >= 2:
                        cv2.polylines(vis, [poly.reshape(-1, 1, 2)], False, (0, 255, 255), 2, cv2.LINE_AA)
                    for jx, jy in skel_info["junctions_global"]:
                        cv2.circle(vis, (jx, jy), 4, (255, 255, 255), -1)
                        cv2.circle(vis, (jx, jy), 2, (0, 0, 255), -1)

                x1, y1 = int(box[0]), int(box[1])
                if i in det_to_trk:
                    trk = det_to_trk[i]
                    tag = f"T#{trk.track_id} D:{trk.diam_mm/10.0:.1f}cm Inc:{trk.inclination_deg:.0f}d"
                elif geom is not None and geom["valid"]:
                    tag = f"trunk D:{geom['diam_mm']/10.0:.1f}cm ({n_lpts}{'d' if used_fb else 'L'})"
                else:
                    tag = f"trunk {conf:.2f}" + (f" ({n_lpts}{'d' if used_fb else 'L'})" if n_lpts > 0 else "")
                cv2.putText(vis, tag, (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)

            with self.trunk_lock:
                trunk_map_pts = self.trunk_map.points.copy()
            with self.pgo_lock:
                opt_trk = self.opt_trunk_pts
                trk_raw_len = self._opt_trunk_raw_len
                T_tail_trk = self.T_opt_raw_tail.copy()
                n_loops = len(self.online_loop_edges)
                n_opt_lms = len(self.opt_landmarks) if self.opt_landmarks is not None else None
            with self.tracker_lock:
                n_landmarks = n_opt_lms if n_opt_lms is not None else len(self.tracker.all_confirmed_landmarks())

            total_ms = (time.perf_counter() - t_start) * 1000.0
            self.timing_stats.append((seg_ms, skel_ms_sum, match_ms_sum, geom3d_ms_sum, total_ms))

            lc_str = f" | LC:{n_loops}" if n_loops > 0 else ""
            status = (
                f"Trunks:{n_det}/{n_matched_inst} | Landmarks:{n_landmarks}{lc_str} | "
                f"Seg:{seg_ms:.0f} Skel:{skel_ms_sum:.0f} Match:{match_ms_sum:.0f} G3D:{geom3d_ms_sum:.1f}ms (Tot:{total_ms:.0f}ms)"
            )
            cv2.rectangle(vis, (0, 0), (W, 34), (20, 20, 20), -1)
            cv2.putText(vis, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2)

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
                if opt_trk is not None and len(opt_trk) > 0:
                    if len(trunk_map_pts) > trk_raw_len:
                        new_t = trunk_map_pts[trk_raw_len:].astype(np.float64)
                        new_t_opt = ((T_tail_trk[:3, :3] @ new_t.T).T + T_tail_trk[:3, 3]).astype(np.float32)
                        pub_trk = np.vstack([opt_trk, new_t_opt])
                    else:
                        pub_trk = opt_trk
                else:
                    pub_trk = trunk_map_pts
                self.pub_matched_map.publish(
                    pack_xyzrgb_uniform_pc2(pub_trk, self.trunk_rgb, "camera_init", stamp)
                )

            if self.enable_geometry:
                self.pub_markers.publish(self.build_trunk_markers(stamp))

            if rgbd_pts_all and self.pub_obj_rgbd.get_num_connections() > 0:
                self.pub_obj_rgbd.publish(
                    pack_xyzrgb_uniform_pc2(np.vstack(rgbd_pts_all), (0, 180, 255), "camera_init", stamp)
                )


if __name__ == "__main__":
    rospy.init_node("semantic_trunk_node")
    SemanticTrunkNode()
    rospy.spin()
