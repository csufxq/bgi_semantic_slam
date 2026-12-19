# M5 阶段实验操作与核查指南（零先验树干语义先验地图实时重定位与持续跟踪）

> **分支**：`exp/botanic`  
> **依赖前置**：
> - M4 阶段产出的闭环优化轨迹 `src/FAST_LIO/PCD/semantic/m4_optimized_trajectory.tum`、42 棵全局唯一树干地标 `m4_optimized_landmarks.json` 以及纯树干语义点云 `m4_optimized_trunks_only.pcd`（参见 [M4_experiment_guide.md](M4_experiment_guide.md)）；
> - 补全后的全环路无空洞先验地图 `src/FAST_LIO/PCD/semantic/m4_optimized_full_map.pcd`（`917,797` 点，由 [rebuild_dense_prior_map.py](../scripts/rebuild_dense_prior_map.py) 4.5 秒一键重建）；
> - 原始测试数据包 `datasets/1018_00_VLIO_rgbd.bag` 与官方 Leica RTC360 真值 `datasets/gt_poses/gt_1018_00.tum`。  
> **阶段目标（M5）**：构建类 **FAST-LIO-LOC** 架构的先验地图实时定位模式，并用我们的 **6-DoF 树干语义三角形重定位（`Pos + D + PCA`）** 彻底取代 FAST-LIO-LOC 必须人工在 RViz 中点击 `2D Pose Estimate` 的限制——实现林区任意位置冷启动（Kidnapped Robot）下的**零初始位姿自动全局锁定 + 1 Hz Open3D Point-to-Plane ICP 持续无漂移跟踪**，同时保留 `/initialpose` 手动兼容接口。

---

## 一、本阶段已完成的工作与核心技术架构

### 1. 整体架构：Semantic-FAST-LIO-LOC 双线程解耦定位框架
核心节点位于 [semantic_loc_node.py](../src/FAST_LIO/scripts/semantic_loc_node.py)，采用与 FAST-LIO-LOC 一致的坐标系约定：
- **前端高帧率里程计**：原版 `fastlio_mapping` 在局部坐标系 `camera_init` 中以 10 Hz 输出 `/Odometry` 与 `/cloud_registered`；
- **全局定位与漂移校正变换**：`semantic_loc_node.py` 维护并实时广播 `TF: map -> camera_init`（即 $T_{\text{map}}^{\text{odom}}$），将局部里程计实时合成全局定位输出 `/localization/odometry` 与 `/localization/path`；
- **阶段 A — 零先验语义全局重定位线程（`semantic_init_loop`）**：
  1. 订阅同步双目 RGB-D（`/dalsa_color/left/{image_rect,depth_rect}`），调用 `YOLOE-11s-seg` + SAVPE 视觉提示词分割树干，并复用 M2 骨架分叉裁剪、射线感知 1-DoF LiDAR 匹配与 `Trunk3DTracker` 在 `camera_init` 局部系下快速构建局部确认树干（`track_min_hits = 2`）；
  2. 采用 **30 m 行程滑窗**筛选近期局部确认树干（避免长距离未锁时纯里程计漂移污染刚体几何），每 `0.35 s` 调用 M3 `SemanticTreeRelocalizer(mode="pos_diam_pca")` 与先验地图的 42 棵树干（2,226 个几何-语义三角形）匹配，约 **`0.8–4.1 ms`** 解出候选全局位姿 $T_{\text{sem}}$；
  3. 用 Open3D 两阶段 Huber Point-to-Plane ICP（粗配准 `0.65 m` → 精配准 `0.30 m`）在机器人当前位姿处验真，采用**双路鲁棒门控**锁定：
     - **常规紧 ICP 门控**（`>= 3` 棵树）：`fit >= 0.42` 且 `rmse <= 0.24 m` 且语义-ICP 位姿差 `<= (0.75 m, 10°)`；
     - **高语义共识门控**（`>= 4` 棵树）：语义位置 RMSE `<= 0.22 m` 且 `fit >= 0.22`、`rmse <= 0.22 m`、语义-ICP 高度一致 `<= (0.35 m, 4°)`；
  4. 锁定成功后即自动停止 GPU 分割推理（显著降低算力占用），无缝切入后台 ICP 持续跟踪模式。
- **阶段 B — 1 Hz 后台 Open3D Point-to-Plane ICP 持续跟踪线程（`icp_tracking_loop`）**：
  - 定期取最近 5 帧 LiDAR 局部点云（`scan_voxel_size = 0.20 m`）与先验地图（`map_voxel_size = 0.22 m`，预计算法向量）执行 Huber Point-to-Plane ICP，通过跳变门控（`fit >= 0.45`, `rmse <= 0.22 m`, `dt <= 0.85 m`, `dr <= 8°`）平滑修正 FAST-LIO2 累积漂移，单次耗时约 `~570 ms`（后台独立线程，不阻塞 10 Hz 前端里程计）。
- **手动兜底接口**：完整保留 RViz `2D Pose Estimate`（`/initialpose`）回调；也可通过 `init_mode:=manual` 切换为传统 FAST-LIO-LOC 模式做对照实验。

### 2. 关键排障与根因修复：消除先验地图“半圈空洞”
在首次 `-s 66`（北→西北入口）实机测试中，语义模块在播包 **5.9 秒**就已准确找到位姿（`d_sem = 0.07 m / 0.8°`），却被 ICP 拒锁长达 **42.3 秒** 直到开回起点。深度核查定位出 4 个根因并全部修复：
1. **先验背景地图 35 万点硬截断（核心元凶）**：原 [semantic_trunk_node.py](../src/FAST_LIO/scripts/semantic_trunk_node.py#L408) 中 `bg_map` 上限为 `350,000` 点（`voxel = 0.12 m`），在东上段 `(26, 12)` 附近即撞满停录，导致西北角 8 m 内仅剩 `182` 个背景点、西侧返程背景点完全为 **`0`**；
   - **修复**：将 `semantic_trunk_node.py` 的 `bg_map` 升级为 `voxel = 0.15 m, max_points = 1,500,000`（`trunk_map` 提至 `500,000`），并编写 [rebuild_dense_prior_map.py](../scripts/rebuild_dense_prior_map.py) 结合 M4 优化轨迹与原始 Livox 扫描，在 **4.5 秒**内重建出全环路均匀致密的 [m4_optimized_full_map.pcd](../src/FAST_LIO/PCD/semantic/m4_optimized_full_map.pcd)（`917,797` 点，西侧背景点 `0 → 35,879`，西北角 `182 → 40,041`，与原东侧致密区中位对齐误差仅 `7.59 cm`）。
2. **重定位查询无滑窗导致长距离漂移拉扯**：升级为 **30 m 行程滑窗查询**（`reloc_window_travel_m = 30.0`）。
3. **单一 ICP fitness 阈值过死**：升级为**常规紧 ICP + 4 树以上高语义共识双路门控**，并打印命中树干 ID 便于诊断。
4. **RViz 搜索期原点错画扫描帧与大地图渲染优化**：未锁定前暂停发布 `/localization/aligned_scan`，锁定瞬间才在真实地图位置亮起红色对齐扫描帧；RViz 先验图显示优先保留完整绿色树干点。

---

## 二、产物清单与存储位置

### 1. 纳入 Git 管理的核心代码、配置与文档（`exp/botanic` 分支）

| 文件路径 | 作用说明 |
| :--- | :--- |
| [src/FAST_LIO/scripts/semantic_loc_node.py](../src/FAST_LIO/scripts/semantic_loc_node.py) | **M5 核心定位节点**：零先验树干语义全局重定位 + 30 m 滑窗查询 + 双路验真门控 + 1 Hz Open3D Point-to-Plane ICP 跟踪 + `/initialpose` 兼容 + `TF: map -> camera_init` 广播 |
| [src/FAST_LIO/launch/localization_botanic_semantic.launch](../src/FAST_LIO/launch/localization_botanic_semantic.launch) | **M5 一键定位启动文件**：同时拉起 FAST-LIO2 前端、`semantic_loc_node.py` 与定制 RViz |
| [src/FAST_LIO/rviz_cfg/botanic_localization.rviz](../src/FAST_LIO/rviz_cfg/botanic_localization.rviz) | **M5 RViz 预设配置**：`map` 固定坐标系，含先验彩色点云地图、42 棵半透明青色先验树干柱体、红色实时对齐扫描帧、蓝色全局定位轨迹及左下角 2D 分割状态窗 |
| [src/FAST_LIO/scripts/semantic_trunk_node.py](../src/FAST_LIO/scripts/semantic_trunk_node.py) | 修复 `bg_map` 点云上限截断（`350k → 1.5M`，`voxel 0.12 → 0.15 m`），保障今后在线建图全环路无空洞 |
| [scripts/rebuild_dense_prior_map.py](../scripts/rebuild_dense_prior_map.py) | 离线快速全环路先验地图重建工具（零拷贝解析 `livox_ros_driver/CustomMsg`，4.5 s 重建运动去畸变致密地图并自动校验 9 区域密度） |
| [scripts/eval_m5_localization.py](../scripts/eval_m5_localization.py) | 多起点绑架冷启动定量评测脚本（严格使用单一固定全局变换 `T_gt_map` 对照官方 Leica GT，输出汇总表、JSON/CSV 与 5 起点高清图） |
| [docs/M5_experiment_guide.md](M5_experiment_guide.md) | 本文档（M5 架构说明、一键运行命令、排障重建与核查步骤） |
| [docs/M5_experiment_results.md](M5_experiment_results.md) | M5 实验结果展示与分析报告（含修复前后对比、5 起点官方 Leica 真值评测表与 2 张高清图） |
| [docs/assets/m5/m5_prior_map_fix_comparison.png](assets/m5/m5_prior_map_fix_comparison.png) | 修复前后全环路 9 区域先验地图密度对比 & 5 起点冷启动锁定耗时对比图 |
| [docs/assets/m5/m5_kidnapped_localization_eval.png](assets/m5/m5_kidnapped_localization_eval.png) | 5 起点零先验冷启动全环路轨迹叠合 Leica GT & 逐帧连续定位误差曲线图 |

### 2. 本地地图与评测产物（已由 `.gitignore` 忽略，不入 Git）

| 路径 | 内容说明 |
| :--- | :--- |
| `src/FAST_LIO/PCD/semantic/m4_optimized_full_map.pcd` | 重建后的全环路无空洞致密先验语义点云（`917,797` 点 = `831,067` 背景 + `86,730` 绿树干） |
| `src/FAST_LIO/PCD/semantic/m4_optimized_full_map.pcd.truncated_bak` | 修复前被 35 万上限截断的旧版点云备份（`422,291` 点，可用于对比观察） |
| `datasets/1018_00_stereo_work/m5_loc_eval/m5_s{28,48,66,78,95}_loc_{summary.json,trajectory.tum}` | 5 个冷启动实跑定位日志汇总与全局定位轨迹 |
| `datasets/1018_00_stereo_work/m5_loc_eval/m5_localization_{results.json,table.csv}` | 5 起点对照官方 Leica GT 的结构化评测汇总表 |

---

## 三、操作、复现与核查步骤

### 1. 一键运行实时先验地图定位（RViz 可视化，支持任意起点冷启动）
在两个终端中分别运行：
```bash
# 终端 1：启动 M5 零先验语义先验地图定位 + RViz
cd /home/fxq/bgi_slam_ws
source devel/setup.bash
roslaunch fast_lio localization_botanic_semantic.launch

# 终端 2：从任意时刻“绑架”冷启动播包（例如 -s 28 / -s 48 / -s 66 / -s 78 / -s 95）
cd /home/fxq/bgi_slam_ws
rosbag play datasets/1018_00_VLIO_rgbd.bag -s 66
```
**RViz 观察要点**：
- 刚启动时可立即看到完整的灰白色全环路先验点云地图与 42 棵半透明青色先验树干圆柱；
- 播包前数秒左下角 2D 画面顶部显示蓝底 `SEARCHING GLOBAL POSE (Zero Prior)`，此时 3D 视图保持干净；
- 一旦终端打印 `=== ZERO-PRIOR GLOBAL RELOCALIZATION LOCKED! ===`（如 `-s 66` 仅需 **4.7 秒**），2D 画面顶栏瞬间翻绿 `LOCALIZED ON PRIOR MAP`，3D 视图中**红色当前扫描帧**瞬间贴合到真实林区位置，**蓝色全局轨迹**沿着道路无漂移延伸；
- 若想对比传统 FAST-LIO-LOC 手动初始化模式，可在终端 1 加上 `init_mode:=manual`，并在 RViz 顶部点击 `2D Pose Estimate` 手动拖拽初始位姿。

### 2. 如需重新生成全环路无空洞先验地图（约 4.5 秒）
```bash
cd /home/fxq/bgi_slam_ws
python3 scripts/rebuild_dense_prior_map.py \
  --bag datasets/1018_00_VLIO_rgbd.bag \
  --traj src/FAST_LIO/PCD/semantic/m4_optimized_trajectory.tum \
  --trunks src/FAST_LIO/PCD/semantic/m4_optimized_trunks_only.pcd \
  --calib config/botanic_calib.yaml \
  --out src/FAST_LIO/PCD/semantic/m4_optimized_full_map.pcd \
  --voxel 0.15
```

### 3. 复现 5 起点定量评测与高清对比图生成
跑完 5 组无界面实时冷启动（`rviz:=false save_dir:=.../m5_loc_eval save_prefix:=m5_s{28,48,66,78,95}`）后，运行：
```bash
cd /home/fxq/bgi_slam_ws
python3 scripts/eval_m5_localization.py --cases s28,s48,s66,s78,s95
```
脚本会自动打印 5 起点全指标终端表格，并在 `datasets/1018_00_stereo_work/m5_loc_eval/` 更新 `m5_localization_results.json`、`m5_localization_table.csv` 与 `m5_kidnapped_localization_eval.png`。

### 4. 查看与调试常用 ROS 话题和服务
```bash
# 查看全局定位实时位姿（map -> body）
rostopic echo /localization/odometry -n 1

# 手动立即保存当前定位轨迹与统计 JSON
rosservice call /localization/save_result

# 检查 TF 树确认 map -> camera_init -> body 连通
rosrun tf tf_echo map body
```

---

## 四、后续可拓展方向
1. **局部子图裁剪加速 Open3D ICP**：目前后台 1 Hz ICP 直接在全环路 32 万点全局 KD-Tree 上搜索（耗时 `~570 ms`）；若按机器人当前位姿裁剪半径 `35 m` 内的局部先验子图，单次 ICP 耗时可进一步压低至 `< 100 ms`（支持 5 Hz 跟踪）。
2. **定位丢失自动检测与重定位恢复（Relocalization Recovery）**：当连续多次 ICP `fitness < 0.35` 或位姿跳变被拒时，自动重新唤醒 `semantic_init_loop` 进行零先验二次重定位。
3. **跨季节 / 跨时间重访鲁棒性测试**：在 BotanicGarden 其他同场景不同日期序列（如光照/植被变化）上进一步验证“树干永久语义地标 + 局部 ICP”对外观剧变的免疫能力。
