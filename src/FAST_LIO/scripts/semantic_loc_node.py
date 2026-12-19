#!/home/fxq/anaconda3/envs/foundation_stereo/bin/python
"""M5 Real-Time Zero-Initial-Guess Semantic-FAST-LIO-LOC Prior-Map Localization Node.

Follows the standard FAST-LIO-LOCALIZATION TF architecture (`map -> camera_init -> body`),
upgraded with M2/M3 tree-trunk semantic geometry for **zero-initial-guess global relocalization**:

  1. Loads pre-built M4 optimized prior map (`m4_optimized_full_map.pcd`) and 42 globally unique
     tree-trunk semantic landmarks (`m4_optimized_landmarks.json`) in `map` frame.
  2. Initialization Phase:
       - `init_mode == "semantic"` (default): Runs YOLOE-11s-seg + Option A skeleton fork-clipping +
         3D DBH/PCA/diameter extraction + local Trunk3DTracker in FAST-LIO2 `camera_init` (odom)
         frame. Once >= `min_init_trunks` (3) local trunks are confirmed, automatically executes
         M3.3 `Ours C (Pos + D + PCA)` global relocalization (~5 ms) verified & refined by Open3D
         Point-to-Plane ICP against the prior map -> locks `T_map_odom` with ZERO manual prior!
       - `init_mode == "manual"` (FAST-LIO-LOC baseline): Waits for RViz `/initialpose` (2D Pose
         Estimate) and refines with Open3D ICP. (Also supported as manual override in semantic mode.)
  3. Continuous Tracking Phase (FAST-LIO-LOC):
       - High-frequency (10 Hz) fusion on `/Odometry`: broadcasts `TF: map -> camera_init`, publishes
         `/localization/odometry`, `/localization/path`, and `/localization/aligned_scan` in `map`.
       - Background (~1 Hz) Open3D Point-to-Plane ICP thread continuously corrects `T_map_odom` to
         suppress long-term FAST-LIO2 odometry drift.
"""

import collections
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
import open3d as o3d
import torch
from scipy.spatial import cKDTree
from ultralytics import YOLOE

import message_filters
import rospy
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry, Path as NavPath
from sensor_msgs.msg import Image, PointCloud2, PointField
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray

try:
    from std_srvs.srv import Trigger, TriggerResponse
except ImportError:
    Trigger = None
    TriggerResponse = None

from semantic_map import rot_to_quat
from semantic_reloc import RelocConfig, SemanticTreeRelocalizer, se3_error
from semantic_trunk_node import (
    axis_z_to_vec_quat,
    filter_duplicate_masks,
    load_calib_matrices,
    pack_bgr_image,
    pack_xyzrgb_uniform_pc2,
    parse_xyz_pc2,
    quat_to_rot,
    slerp,
    voxel_downsample_xyz,
)
from trunk_geometry import (
    Trunk3DTracker,
    TrunkGeomConfig,
    estimate_trunk_3d_geometry,
    extract_main_trunk_skeleton_and_vis_diam,
)


def read_pcd_xyzrgb(path):
    """Fast binary PCL v0.7 XYZRGB reader -> (pts float64 (N,3), rgb uint8 (N,3))."""
    with open(path, "rb") as f:
        n_pts = 0
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("POINTS"):
                n_pts = int(line.split()[1])
            elif line.startswith("DATA"):
                break
        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
        arr = np.frombuffer(f.read(n_pts * 16), dtype=dtype)
        pts = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
        u32 = arr["rgb"].view(np.uint32)
        rgb = np.column_stack([((u32 >> 16) & 0xFF), ((u32 >> 8) & 0xFF), (u32 & 0xFF)]).astype(np.uint8)
        return pts, rgb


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
    buf["r"] = rgb[:, 0]
    buf["g"] = rgb[:, 1]
    buf["b"] = rgb[:, 2]
    buf["a"] = 255
    msg.data = buf.tobytes()
    return msg


def make_o3d_pcd(pts, voxel_size=0.0):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))
    if voxel_size > 0.0:
        pcd = pcd.voxel_down_sample(voxel_size)
    return pcd


class SemanticLocalizationNode:
    def __init__(self):
        # Prior map & mode parameters
        self.prior_map_pcd = rospy.get_param("~prior_map_pcd")
        self.prior_landmarks_json = rospy.get_param("~prior_landmarks_json")
        self.init_mode = str(rospy.get_param("~init_mode", "semantic")).strip().lower()
        self.min_init_trunks = int(rospy.get_param("~min_init_trunks", 3))
        self.reloc_window_travel_m = float(rospy.get_param("~reloc_window_travel_m", 30.0))
        self.init_icp_min_fitness = float(rospy.get_param("~init_icp_min_fitness", 0.42))
        self.init_icp_max_rmse = float(rospy.get_param("~init_icp_max_rmse", 0.24))
        self.track_icp_hz = float(rospy.get_param("~track_icp_hz", 1.0))
        self.track_icp_min_fitness = float(rospy.get_param("~track_icp_min_fitness", 0.45))
        self.map_voxel_size = float(rospy.get_param("~map_voxel_size", 0.22))
        self.scan_voxel_size = float(rospy.get_param("~scan_voxel_size", 0.20))

        # Frontend vision/LiDAR parameters (identical to M2/M3)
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
        self.min_matched_pts = int(rospy.get_param("~min_matched_pts", 15))

        # Output persistence
        self.save_on_exit = bool(rospy.get_param("~save_on_exit", True))
        self.save_dir = str(rospy.get_param("~save_dir", "")).strip()
        self.save_prefix = str(rospy.get_param("~save_prefix", "loc")).strip() or "loc"
        self._saved_on_shutdown = False

        # 1. Load pre-built M4 prior map PCD + 42 semantic tree-trunk landmarks
        t_load0 = time.perf_counter()
        rospy.loginfo(f"[semantic_loc] Loading prior map PCD: {self.prior_map_pcd}")
        prior_pts_raw, prior_rgb_raw = read_pcd_xyzrgb(self.prior_map_pcd)
        self.prior_o3d = make_o3d_pcd(prior_pts_raw, voxel_size=self.map_voxel_size)
        self.prior_o3d.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.65, max_nn=30)
        )
        # Keep full green trunks + uniformly strided background for crisp full-loop RViz display
        is_tr = prior_rgb_raw[:, 1] > 200
        bg_p, bg_c = prior_pts_raw[~is_tr], prior_rgb_raw[~is_tr]
        tr_p, tr_c = prior_pts_raw[is_tr], prior_rgb_raw[is_tr]
        bg_stride = max(1, len(bg_p) // 200000)
        tr_stride = max(1, len(tr_p) // 60000)
        self.prior_vis_pts = np.vstack([bg_p[::bg_stride], tr_p[::tr_stride]]).astype(np.float32)
        self.prior_vis_rgb = np.vstack([bg_c[::bg_stride], tr_c[::tr_stride]])

        rospy.loginfo(f"[semantic_loc] Loading prior semantic landmarks: {self.prior_landmarks_json}")
        with open(self.prior_landmarks_json, "r") as f:
            lm_data = json.load(f)
        self.prior_landmarks = lm_data["landmarks"]
        self.reloc_cfg = RelocConfig()
        self.relocalizer = SemanticTreeRelocalizer(self.prior_landmarks, self.reloc_cfg)
        rospy.loginfo(
            f"[semantic_loc] Prior map ready in {(time.perf_counter() - t_load0)*1000:.0f} ms: "
            f"{len(self.prior_o3d.points)} ICP pts, {len(self.prior_landmarks)} landmarks, "
            f"{self.relocalizer.num_triangles} triangles (init_mode='{self.init_mode}')"
        )

        # 2. Load calibration & YOLOE model (only needed for semantic init / live trunk overlay)
        self.T_imu_crect, self.K = load_calib_matrices(self.calib_yaml)
        self.geom_cfg = TrunkGeomConfig(
            min_depth_m=self.min_depth,
            max_depth_m=self.max_depth,
            dbh_height_m=float(rospy.get_param("~dbh_height_m", 1.30)),
            track_min_hits=2,  # Fast confirmation for rapid cold-start relocalization!
        )
        self.tracker = Trunk3DTracker(self.geom_cfg)
        self.tracker_lock = threading.Lock()

        self.model = None
        if self.init_mode == "semantic":
            rospy.loginfo(f"[semantic_loc] Loading YOLOE-11s-seg from {self.model_path} ...")
            self.model = YOLOE(self.model_path)
            prompts = [p.strip() for p in self.prompt.split(",") if p.strip()]
            if self.text_pe_path and os.path.exists(self.text_pe_path):
                pe = torch.load(self.text_pe_path, map_location="cpu", weights_only=True)
                self.model.set_classes(prompts, pe)
            else:
                self.model.set_classes(prompts, self.model.get_text_pe(prompts))
            dummy = np.zeros((600, 960, 3), dtype=np.uint8)
            _ = self.model.predict(dummy, conf=self.conf, imgsz=self.imgsz, iou=0.45, verbose=False, device=0)
            torch.cuda.synchronize()
            rospy.loginfo("[semantic_loc] YOLOE ready for zero-initial-guess relocalization!")

        # 3. Localization state (protected by state_lock)
        self.state_lock = threading.Lock()
        self.localized = False
        self.T_map_odom = np.eye(4, dtype=np.float64)
        self.first_odom_stamp = None
        self.first_odom_pos = None
        self.last_odom_pos = None
        self.odom_travel_m = 0.0
        self.init_info = {}
        self.loc_trajectory = []  # list of (stamp, T_map_body)
        self.icp_updates = 0
        self.icp_fitness_hist = []
        self.icp_rmse_hist = []
        self.icp_ms_hist = []

        # Sensor buffers
        self.odom_lock = threading.Lock()
        self.odom_buf = collections.deque(maxlen=400)
        self.lidar_lock = threading.Lock()
        self.lidar_frames = collections.deque(maxlen=self.local_map_frames)
        self.icp_scan_buf = collections.deque(maxlen=5)
        self.frame_lock = threading.Lock()
        self.latest_rgbd = None
        self.frame_event = threading.Event()
        self._last_reloc_try_t = 0.0
        self._last_path_pub_cnt = 0

        # 4. Publishers
        self.pub_tf = rospy.Publisher("/tf", TFMessage, queue_size=20)
        self.pub_prior_map = rospy.Publisher("/localization/prior_map", PointCloud2, queue_size=1, latch=True)
        self.pub_prior_markers = rospy.Publisher("/localization/prior_trunk_markers", MarkerArray, queue_size=1, latch=True)
        self.pub_loc_odom = rospy.Publisher("/localization/odometry", Odometry, queue_size=20)
        self.pub_loc_path = rospy.Publisher("/localization/path", NavPath, queue_size=1, latch=True)
        self.pub_aligned_scan = rospy.Publisher("/localization/aligned_scan", PointCloud2, queue_size=2)
        self.pub_seg_img = rospy.Publisher("/localization/seg_image", Image, queue_size=2)
        self.pub_status_marker = rospy.Publisher("/localization/status_marker", Marker, queue_size=1, latch=True)

        # Publish static prior map & 42 prior trunk landmarks right away!
        now_stamp = rospy.Time.now()
        self.pub_prior_map.publish(pack_xyzrgb_pc2(self.prior_vis_pts, self.prior_vis_rgb, "map", now_stamp))
        self.pub_prior_markers.publish(self._build_prior_trunk_markers(now_stamp))

        # 5. Subscribers & Services
        rospy.Subscriber("/Odometry", Odometry, self.odom_cb, queue_size=100)
        rospy.Subscriber("/cloud_registered", PointCloud2, self.lidar_cb, queue_size=20)
        rospy.Subscriber("/initialpose", PoseWithCovarianceStamped, self.initialpose_cb, queue_size=5)

        if self.init_mode == "semantic":
            sub_rgb = message_filters.Subscriber("/dalsa_color/left/image_rect", Image)
            sub_depth = message_filters.Subscriber("/dalsa_color/left/depth_rect", Image)
            self.sync = message_filters.ApproximateTimeSynchronizer([sub_rgb, sub_depth], queue_size=10, slop=0.03)
            self.sync.registerCallback(self.rgbd_cb)

        if Trigger is not None:
            self.srv_save = rospy.Service("/localization/save_result", Trigger, self.handle_save_result)

        rospy.on_shutdown(self.on_shutdown)

        # 6. Worker threads
        if self.init_mode == "semantic":
            self.sem_worker = threading.Thread(target=self.semantic_init_loop, daemon=True)
            self.sem_worker.start()
        self.icp_worker = threading.Thread(target=self.icp_tracking_loop, daemon=True)
        self.icp_worker.start()
        rospy.loginfo(
            f"[semantic_loc] Node ready (init_mode='{self.init_mode}'). "
            f"Waiting for sensor stream to localize on prior map..."
        )

    def _build_prior_trunk_markers(self, stamp):
        ma = MarkerArray()
        for lm in self.prior_landmarks:
            tid = int(lm["id"])
            p0 = np.asarray(lm["p0_dbh"], dtype=np.float64)
            v = np.asarray(lm["pca_axis"], dtype=np.float64)
            diam_m = max(0.08, float(lm["diameter_mm"]) * 1e-3)
            t_lo = min(-0.6, float(lm.get("t_min_m", -1.0)))
            t_hi = max(0.8, float(lm.get("t_max_m", 1.5)))
            h = float(np.clip(t_hi - t_lo, 1.2, 5.5))
            p_mid = p0 + 0.5 * (t_lo + t_hi) * v
            qx, qy, qz, qw = axis_z_to_vec_quat(v)

            cyl = Marker()
            cyl.header.frame_id = "map"
            cyl.header.stamp = stamp
            cyl.ns = "prior_trunks"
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
            cyl.scale.z = h
            cyl.color.r = 0.10
            cyl.color.g = 0.78
            cyl.color.b = 0.95
            cyl.color.a = 0.42
            ma.markers.append(cyl)
        return ma

    def _broadcast_map_to_odom_tf(self, T_map_odom, stamp):
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = "map"
        tf_msg.child_frame_id = "camera_init"
        tf_msg.transform.translation.x = float(T_map_odom[0, 3])
        tf_msg.transform.translation.y = float(T_map_odom[1, 3])
        tf_msg.transform.translation.z = float(T_map_odom[2, 3])
        qx, qy, qz, qw = rot_to_quat(T_map_odom[:3, :3])
        tf_msg.transform.rotation.x = qx
        tf_msg.transform.rotation.y = qy
        tf_msg.transform.rotation.z = qz
        tf_msg.transform.rotation.w = qw
        self.pub_tf.publish(TFMessage(transforms=[tf_msg]))

    def _run_open3d_icp(self, scan_odom_pts, T_init, coarse_dist=0.65, fine_dist=0.30):
        """Two-stage Open3D Point-to-Plane ICP (coarse -> fine) with Huber loss."""
        t0 = time.perf_counter()
        if len(scan_odom_pts) < 80:
            return T_init, 0.0, 1e9, 0.0
        src = make_o3d_pcd(scan_odom_pts, voxel_size=self.scan_voxel_size)
        if len(src.points) < 50:
            return T_init, 0.0, 1e9, 0.0

        loss = o3d.pipelines.registration.HuberLoss(k=0.15)
        est = o3d.pipelines.registration.TransformationEstimationPointToPlane(loss)

        # Stage 1: coarse alignment
        reg1 = o3d.pipelines.registration.registration_icp(
            src,
            self.prior_o3d,
            coarse_dist,
            T_init,
            est,
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
        )
        # Stage 2: tight fine alignment
        reg2 = o3d.pipelines.registration.registration_icp(
            src,
            self.prior_o3d,
            fine_dist,
            reg1.transformation,
            est,
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return np.asarray(reg2.transformation, dtype=np.float64), float(reg2.fitness), float(reg2.inlier_rmse), ms

    def initialpose_cb(self, msg):
        """Standard FAST-LIO-LOC manual /initialpose hook (works in both manual and semantic modes)."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        T_map_body_guess = np.eye(4, dtype=np.float64)
        T_map_body_guess[:3, :3] = quat_to_rot([q.x, q.y, q.z, q.w])
        T_map_body_guess[:3, 3] = [p.x, p.y, p.z]

        with self.odom_lock:
            if not self.odom_buf:
                rospy.logwarn("[semantic_loc] Received /initialpose before /Odometry.")
                return
            t_odom, p_odom, q_odom = self.odom_buf[-1]
        T_odom_body = np.eye(4, dtype=np.float64)
        T_odom_body[:3, :3] = quat_to_rot(q_odom)
        T_odom_body[:3, 3] = p_odom
        T_init = T_map_body_guess @ np.linalg.inv(T_odom_body)

        with self.lidar_lock:
            scan_pts = np.vstack(list(self.icp_scan_buf)) if self.icp_scan_buf else np.empty((0, 3))

        T_ref, fit, rmse, ms = self._run_open3d_icp(scan_pts, T_init, coarse_dist=1.5, fine_dist=0.35)
        with self.state_lock:
            self.T_map_odom = T_ref if fit >= 0.30 else T_init
            self.localized = True
            self.init_info = {
                "method": "manual_initialpose",
                "stamp": float(t_odom),
                "icp_fitness": round(fit, 3),
                "icp_rmse_m": round(rmse, 4),
                "icp_ms": round(ms, 2),
            }
        rospy.loginfo(
            f"[semantic_loc] Manual /initialpose locked! ICP fitness={fit:.3f}, rmse={rmse:.3f}m ({ms:.1f}ms)"
        )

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

        T_odom_body = np.eye(4, dtype=np.float64)
        T_odom_body[:3, :3] = quat_to_rot(q)
        T_odom_body[:3, 3] = p

        with self.state_lock:
            if self.first_odom_stamp is None:
                self.first_odom_stamp = t
                self.first_odom_pos = p.copy()
                self.last_odom_pos = p.copy()
            else:
                step = float(np.linalg.norm(p - self.last_odom_pos))
                if step < 3.0:
                    self.odom_travel_m += step
                self.last_odom_pos = p.copy()
            localized = self.localized
            T_map_odom = self.T_map_odom.copy()

        # Always broadcast TF: map -> camera_init (standard FAST-LIO-LOC convention)
        self._broadcast_map_to_odom_tf(T_map_odom, msg.header.stamp)

        if localized:
            T_map_body = T_map_odom @ T_odom_body
            with self.state_lock:
                self.loc_trajectory.append((t, T_map_body))
                n_loc = len(self.loc_trajectory)

            # Publish global Odometry in `map` frame
            od = Odometry()
            od.header.stamp = msg.header.stamp
            od.header.frame_id = "map"
            od.child_frame_id = "body"
            od.pose.pose.position.x = float(T_map_body[0, 3])
            od.pose.pose.position.y = float(T_map_body[1, 3])
            od.pose.pose.position.z = float(T_map_body[2, 3])
            qx, qy, qz, qw = rot_to_quat(T_map_body[:3, :3])
            od.pose.pose.orientation.x = qx
            od.pose.pose.orientation.y = qy
            od.pose.pose.orientation.z = qz
            od.pose.pose.orientation.w = qw
            self.pub_loc_odom.publish(od)

            # Publish global Path in `map` frame every 3 odom msgs
            if n_loc - self._last_path_pub_cnt >= 3 or n_loc <= 3:
                self._last_path_pub_cnt = n_loc
                with self.state_lock:
                    traj_snap = list(self.loc_trajectory)
                path = NavPath()
                path.header.frame_id = "map"
                path.header.stamp = msg.header.stamp
                for _, Tm in traj_snap:
                    ps = PoseStamped()
                    ps.header.frame_id = "map"
                    ps.header.stamp = msg.header.stamp
                    ps.pose.position.x = float(Tm[0, 3])
                    ps.pose.position.y = float(Tm[1, 3])
                    ps.pose.position.z = float(Tm[2, 3])
                    rq = rot_to_quat(Tm[:3, :3])
                    ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = rq
                    path.poses.append(ps)
                self.pub_loc_path.publish(path)

    def lidar_cb(self, msg):
        pts = parse_xyz_pc2(msg)
        if len(pts) == 0:
            return
        pts_local = voxel_downsample_xyz(pts, self.local_voxel)
        with self.lidar_lock:
            self.lidar_frames.append(pts_local)
            self.icp_scan_buf.append(pts_local)

        with self.state_lock:
            localized = self.localized
            T_map_odom = self.T_map_odom.copy()

        # Publish current scan in `map` frame ONLY after global lock so RViz never shows a misleading
        # scan floating at the map origin (0,0,0) while still searching!
        if localized:
            pts_map = ((T_map_odom[:3, :3] @ pts_local.astype(np.float64).T).T + T_map_odom[:3, 3]).astype(np.float32)
            self.pub_aligned_scan.publish(pack_xyzrgb_uniform_pc2(pts_map, (255, 60, 50), "map", msg.header.stamp))

    def rgbd_cb(self, rgb_msg, depth_msg):
        with self.frame_lock:
            self.latest_rgbd = (rgb_msg, depth_msg)
        self.frame_event.set()

    def lookup_T_odom_imu(self, t_query):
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
                a = (t_query - t0) / max(t1 - t0, 1e-9)
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = quat_to_rot(slerp(q0, q1, a))
                T[:3, 3] = (1.0 - a) * p0 + a * p1
                return T
        _, pe, qe = buf[-1] if t_query > buf[-1][0] else buf[0]
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = quat_to_rot(qe)
        T[:3, 3] = pe
        return T

    def mask_to_camera_cloud(self, mask_bool, depth):
        if self.mask_erode_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.mask_erode_px, self.mask_erode_px))
            m_e = cv2.erode(mask_bool.astype(np.uint8), k, iterations=1) > 0
            if m_e.sum() >= 30:
                mask_bool = m_e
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
        inl = np.abs(zs - med) <= max(0.40, 1.5 * iqr)
        ys, xs, zs = ys[inl], xs[inl], zs[inl]
        if len(zs) < 15:
            return np.empty((0, 3), dtype=np.float64)
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        return np.stack([(xs - cx) * zs / fx, (ys - cy) * zs / fy, zs.astype(np.float64)], axis=1)

    def match_with_lidar(self, pts_o_obj, local_lidar, cam_origin_o):
        if len(local_lidar) == 0 or len(pts_o_obj) == 0:
            return np.empty((0, 3), dtype=np.float32)
        centroid = np.median(pts_o_obj, axis=0)
        ray = centroid - cam_origin_o
        dist_c = float(np.linalg.norm(ray))
        if dist_c < 0.3:
            return np.empty((0, 3), dtype=np.float32)
        r_hat = ray / dist_c
        rad_tol = float(np.clip(0.09 * dist_c, 0.30, 1.40))
        mn, mx = pts_o_obj.min(axis=0) - rad_tol, pts_o_obj.max(axis=0) + rad_tol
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
            d = P - cam_origin_o
            proj = (d @ r_hat)[:, None] * r_hat[None, :]
            return (d - proj) + scale_r * proj

        tree_a = cKDTree(compress(pts_o_obj))
        da, nn = tree_a.query(compress(cand), k=1, distance_upper_bound=self.lat_tol)
        hit = np.isfinite(da)
        if hit.sum() < 10:
            return np.empty((0, 3), dtype=np.float32)
        dz = float(np.clip(np.median((cand[hit] - pts_o_obj[nn[hit]]) @ r_hat), -rad_tol, rad_tol))
        tree_t = cKDTree(pts_o_obj + dz * r_hat[None, :])
        dt, _ = tree_t.query(cand, k=1, distance_upper_bound=self.match_radius)
        return cand[np.isfinite(dt)]

    def _try_semantic_global_reloc(self, stamp, t_img):
        """Attempt zero-initial-guess 6-DoF global relocalization using recent sliding-window local trunks + ICP verify."""
        with self.state_lock:
            travel_now = float(self.odom_travel_m)
        with self.tracker_lock:
            all_lms = list(self.tracker.all_confirmed_landmarks())
        if len(all_lms) < self.min_init_trunks:
            return False

        # Use a recent travel sliding window (default 30 m) so long-distance local odom drift
        # cannot contaminate the rigid SE(3) tree-triangle match if searching takes >30 m.
        win_lms = [
            t for t in all_lms
            if (t.last_travel_m is None) or (travel_now - t.last_travel_m <= self.reloc_window_travel_m)
        ]
        if len(win_lms) < self.min_init_trunks:
            all_sorted = sorted(all_lms, key=lambda t: t.last_travel_m if t.last_travel_m is not None else 0.0)
            win_lms = all_sorted[-max(self.min_init_trunks, min(len(all_sorted), 8)) :]
        local_lms = win_lms

        # Build query trunk dicts directly in `camera_init` (odom) frame -> T_map_query IS T_map_odom!
        q_trunks = [
            {
                "local_id": int(t.track_id),
                "p0_local": t.p0.copy(),
                "v_local": t.v.copy(),
                "diameter_mm": float(t.diam_mm),
            }
            for t in local_lms
        ]
        res = self.relocalizer.relocalize(q_trunks, mode="pos_diam_pca")
        if not res["success"]:
            return False

        T_sem = res["T_map_query"]
        with self.lidar_lock:
            scan_pts = np.vstack(list(self.lidar_frames)) if self.lidar_frames else np.empty((0, 3))
        if len(scan_pts) < 100:
            return False

        T_icp, fit, rmse, icp_ms = self._run_open3d_icp(scan_pts, T_sem, coarse_dist=0.65, fine_dist=0.30)
        # Verify ICP confirms the semantic hypothesis (kills any false lock on sparse 3-tree ambiguity!)
        # Evaluate shift at current robot pose, not origin, to avoid lever-arm false rejections!
        T_odom_cur = self.lookup_T_odom_imu(t_img)
        if T_odom_cur is not None:
            dt_ver, dr_ver = se3_error(T_icp @ T_odom_cur, T_sem @ T_odom_cur)
        else:
            dt_ver, dr_ver = se3_error(T_icp, T_sem)

        cand_ids = [int(mid) for _, mid in res["matches"]]
        gate_standard = (
            fit >= self.init_icp_min_fitness
            and rmse <= self.init_icp_max_rmse
            and dt_ver <= 0.75
            and dr_ver <= 10.0
        )
        gate_semantic_consensus = (
            int(res["n_inliers"]) >= 4
            and float(res["pos_rmse_m"]) <= 0.22
            and fit >= 0.22
            and rmse <= 0.22
            and dt_ver <= 0.35
            and dr_ver <= 4.0
        )
        if not (gate_standard or gate_semantic_consensus):
            rospy.loginfo(
                f"[semantic_loc] Semantic candidate ({res['n_inliers']} trees {cand_ids}, {res['time_ms']:.1f}ms) "
                f"awaiting tighter ICP lock: fit={fit:.3f}, rmse={rmse:.3f}m, d_sem=({dt_ver:.2f}m,{dr_ver:.1f}deg)"
            )
            return False

        # LOCKED!
        with self.state_lock:
            self.T_map_odom = T_icp
            self.localized = True
            elapsed = float(t_img - self.first_odom_stamp) if self.first_odom_stamp is not None else 0.0
            travel = float(self.odom_travel_m)
            self.init_info = {
                "method": "semantic_pos_diam_pca_plus_icp",
                "lock_stamp": round(float(t_img), 6),
                "elapsed_sec_to_lock": round(elapsed, 2),
                "travel_m_to_lock": round(travel, 2),
                "local_trunks_seen": len(local_lms),
                "matched_inliers": int(res["n_inliers"]),
                "matched_prior_ids": [int(mid) for _, mid in res["matches"]],
                "semantic_pos_rmse_cm": round(float(res["pos_rmse_m"] * 100.0), 2),
                "semantic_time_ms": round(float(res["time_ms"]), 2),
                "icp_fitness": round(fit, 3),
                "icp_rmse_cm": round(rmse * 100.0, 2),
                "icp_time_ms": round(icp_ms, 2),
                "sem_to_icp_delta_cm": round(dt_ver * 100.0, 2),
                "sem_to_icp_delta_deg": round(dr_ver, 2),
            }

        self._broadcast_map_to_odom_tf(T_icp, stamp)
        rospy.loginfo(
            f"[semantic_loc] === ZERO-PRIOR GLOBAL RELOCALIZATION LOCKED! === "
            f"elapsed={elapsed:.1f}s, travel={travel:.1f}m | matched {res['n_inliers']} trees "
            f"{self.init_info['matched_prior_ids']} ({res['time_ms']:.1f}ms) | "
            f"ICP fit={fit:.3f}, rmse={rmse*100:.1f}cm ({icp_ms:.1f}ms)"
        )
        return True

    def semantic_init_loop(self):
        """Process RGB-D frames for zero-initial-guess semantic relocalization & live 2D overlay."""
        while not rospy.is_shutdown():
            if not self.frame_event.wait(timeout=0.1):
                continue
            self.frame_event.clear()
            with self.frame_lock:
                pair = self.latest_rgbd
                self.latest_rgbd = None
            if pair is None:
                continue

            rgb_msg, depth_msg = pair
            stamp = rgb_msg.header.stamp
            t_img = stamp.to_sec()
            img_bgr = np.frombuffer(rgb_msg.data, dtype=np.uint8).reshape(rgb_msg.height, rgb_msg.width, 3)
            depth = np.frombuffer(depth_msg.data, dtype=np.float32).reshape(depth_msg.height, depth_msg.width)
            H, W = img_bgr.shape[:2]

            with self.state_lock:
                already_loc = self.localized
                travel_now = self.odom_travel_m
                info = dict(self.init_info)

            # Once localized, we can keep lightweight 2D status image without burning GPU unless subscribed
            if already_loc:
                if self.pub_seg_img.get_num_connections() > 0:
                    vis = img_bgr.copy()
                    cv2.rectangle(vis, (0, 0), (W, 36), (18, 90, 35), -1)
                    txt = (
                        f"LOCALIZED ON PRIOR MAP (Zero-Prior Semantic + ICP) | "
                        f"Lock:{info.get('elapsed_sec_to_lock', 0):.1f}s/{info.get('travel_m_to_lock', 0):.1f}m | "
                        f"Trees:{info.get('matched_prior_ids', [])}"
                    )
                    cv2.putText(vis, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
                    self.pub_seg_img.publish(pack_bgr_image(vis, "dalsa_rgb0_rect", stamp))
                continue

            # Searching phase: extract local semantic tree trunks in FAST-LIO2 `camera_init` frame
            res = self.model.predict(img_bgr, conf=self.conf, imgsz=self.imgsz, iou=0.45, verbose=False, device=0)[0]
            torch.cuda.synchronize()
            T_odom_imu = self.lookup_T_odom_imu(t_img)
            with self.lidar_lock:
                local_lidar = np.vstack(list(self.lidar_frames)) if self.lidar_frames else np.empty((0, 3), dtype=np.float32)

            vis = img_bgr.copy()
            frame_obs = []
            if res.masks is not None and len(res.masks) > 0 and T_odom_imu is not None:
                masks, boxes, confs = filter_duplicate_masks(
                    res.masks.data.cpu().numpy(),
                    res.boxes.xyxy.cpu().numpy(),
                    res.boxes.conf.cpu().numpy(),
                    H,
                    W,
                )
                T_odom_crect = T_odom_imu @ self.T_imu_crect
                for i, m in enumerate(masks):
                    skel = extract_main_trunk_skeleton_and_vis_diam(m, boxes[i], depth, self.K, self.geom_cfg)
                    active_m = skel["main_mask"]
                    pts_c = self.mask_to_camera_cloud(active_m, depth)
                    if len(pts_c) >= 15:
                        pts_o = (T_odom_crect[:3, :3] @ pts_c.T).T + T_odom_crect[:3, 3]
                        matched_l = self.match_with_lidar(pts_o, local_lidar, T_odom_crect[:3, 3])
                        if len(matched_l) >= self.min_matched_pts:
                            geom = estimate_trunk_3d_geometry(
                                matched_l,
                                local_lidar,
                                T_odom_crect[:3, 3],
                                d_vis_mm=skel["d_vis_mm"],
                                cfg=self.geom_cfg,
                            )
                            if geom["valid"] and geom["geom_pass"]:
                                geom["conf"] = float(confs[i])
                                frame_obs.append(geom)
                    if self.pub_seg_img.get_num_connections() > 0:
                        vis[active_m] = (0.45 * vis[active_m] + 0.55 * np.array([80, 255, 0], dtype=np.float32)).astype(np.uint8)

            if T_odom_imu is not None:
                with self.tracker_lock:
                    self.tracker.update(frame_obs, stamp=t_img, travel_m=travel_now)
                    n_conf = len(self.tracker.all_confirmed_landmarks())

                # Try global relocalization every 0.4s once >= min_init_trunks confirmed
                if n_conf >= self.min_init_trunks and (time.perf_counter() - self._last_reloc_try_t) >= 0.35:
                    self._last_reloc_try_t = time.perf_counter()
                    self._try_semantic_global_reloc(stamp, t_img)
            else:
                n_conf = 0

            if self.pub_seg_img.get_num_connections() > 0:
                cv2.rectangle(vis, (0, 0), (W, 36), (30, 50, 140), -1)
                cv2.putText(
                    vis,
                    f"SEARCHING GLOBAL POSE (Zero Prior) | Local Trunks: {n_conf}/{self.min_init_trunks} | Travel: {travel_now:.1f}m",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (255, 255, 255),
                    2,
                )
                self.pub_seg_img.publish(pack_bgr_image(vis, "dalsa_rgb0_rect", stamp))

    def icp_tracking_loop(self):
        """FAST-LIO-LOC style low-frequency (~1 Hz) Point-to-Plane ICP drift correction in `map` frame."""
        period = 1.0 / max(self.track_icp_hz, 0.2)
        while not rospy.is_shutdown():
            time.sleep(period)
            with self.state_lock:
                if not self.localized:
                    continue
                T_cur = self.T_map_odom.copy()
            with self.lidar_lock:
                if len(self.icp_scan_buf) < 2:
                    continue
                scan_pts = np.vstack(list(self.icp_scan_buf))

            T_new, fit, rmse, ms = self._run_open3d_icp(scan_pts, T_cur, coarse_dist=0.45, fine_dist=0.25)
            # Evaluate pose jump at current robot pose for stability gating
            with self.odom_lock:
                if self.odom_buf:
                    _, po, qo = self.odom_buf[-1]
                    T_ob = np.eye(4, dtype=np.float64)
                    T_ob[:3, :3] = quat_to_rot(qo)
                    T_ob[:3, 3] = po
                else:
                    T_ob = np.eye(4, dtype=np.float64)
            dt, dr = se3_error(T_new @ T_ob, T_cur @ T_ob)

            if fit >= self.track_icp_min_fitness and rmse <= 0.22 and dt <= 0.85 and dr <= 8.0:
                with self.state_lock:
                    self.T_map_odom = T_new
                    self.icp_updates += 1
                    self.icp_fitness_hist.append(fit)
                    self.icp_rmse_hist.append(rmse)
                    self.icp_ms_hist.append(ms)

    def save_results(self):
        if not self.save_dir:
            return False, "save_dir is empty."
        os.makedirs(self.save_dir, exist_ok=True)
        with self.state_lock:
            traj = list(self.loc_trajectory)
            summary = {
                "init_mode": self.init_mode,
                "localized": bool(self.localized),
                "prior_map_pcd": self.prior_map_pcd,
                "prior_landmarks_json": self.prior_landmarks_json,
                "init_info": dict(self.init_info),
                "tracked_poses": len(traj),
                "icp_updates": int(self.icp_updates),
                "icp_mean_fitness": round(float(np.mean(self.icp_fitness_hist)), 3) if self.icp_fitness_hist else None,
                "icp_mean_rmse_cm": round(float(np.mean(self.icp_rmse_hist) * 100.0), 2) if self.icp_rmse_hist else None,
                "icp_mean_ms": round(float(np.mean(self.icp_ms_hist)), 2) if self.icp_ms_hist else None,
            }

        saved = []
        json_path = os.path.join(self.save_dir, f"{self.save_prefix}_loc_summary.json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        saved.append(json_path)

        if traj:
            tum_path = os.path.join(self.save_dir, f"{self.save_prefix}_loc_trajectory.tum")
            with open(tum_path, "w") as f:
                f.write("# timestamp tx ty tz qx qy qz qw\n")
                for ts, T in traj:
                    qx, qy, qz, qw = rot_to_quat(T[:3, :3])
                    f.write(
                        f"{ts:.6f} {T[0,3]:.6f} {T[1,3]:.6f} {T[2,3]:.6f} "
                        f"{qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n"
                    )
            saved.append(f"{tum_path} ({len(traj)} poses)")

        return True, "Saved localization outputs: " + " | ".join(saved)

    def handle_save_result(self, _req):
        ok, msg = self.save_results()
        rospy.loginfo(f"[semantic_loc] {msg}")
        return TriggerResponse(success=ok, message=msg)

    def on_shutdown(self):
        if self._saved_on_shutdown or not self.save_on_exit:
            return
        self._saved_on_shutdown = True
        try:
            _, msg = self.save_results()
            print(f"[semantic_loc] {msg}", flush=True)
        except Exception as exc:
            print(f"[semantic_loc] Failed to save on exit: {exc}", flush=True)


if __name__ == "__main__":
    rospy.init_node("semantic_loc_node")
    SemanticLocalizationNode()
    rospy.spin()
