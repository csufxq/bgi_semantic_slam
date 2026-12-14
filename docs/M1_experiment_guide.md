# M1 阶段实验操作与核查指南

> **分支**：`exp/botanic`  
> **目标数据集**：BotanicGarden `1018_00_VLIO.bag`（植物园非结构化林木场景，Livox Avia + 双目 RGB + IMU）  
> **阶段目标**：离线使用 **FoundationStereo** 将双目 RGB 转换为高密度度量深度图并回写为增强 RGB-D ROS bag；结合 BotanicGarden 官方内外参完成 **2D 深度 → 3D 相机点云 → Livox/世界坐标系** 的跨模态几何对齐验证，为 M2（2D 实例分割 + 语义几何建图）奠定可靠底座。

---

## 一、本阶段完成的工作与实验流程

整个 M1 阶段共包含 **6 个有序环节**：

1. **隔离式深度学习环境配置**
   * 检查原有 `shuidao` 环境（Python 3.8），发现缺少 `timm`、`xformers`、`omegaconf`、`open3d` 等 FoundationStereo 依赖；为避免污染原有环境，新建了独立 Conda 环境 **`foundation_stereo`**（Python 3.11 + `torch 2.4.1+cu121` + `torchvision 0.19.1` + `xformers 0.0.28.post1` + `numpy 1.26.4` + `open3d 0.19.0` 等）。
   * 克隆外部参考仓库到 `third_party/`（已加入 `.gitignore`）：
     * `third_party/BotanicGarden`：获取官方 `960×600` 半分辨率双目内参与 `calib_chain.yaml` 传感器外参链。
     * `third_party/FoundationStereo`：下载官方 **ViT-Small (`11-33-40`)** 权重（752 MB），并修改 `third_party/FoundationStereo/depth_anything/dpt.py` 第 155 行使其直接加载本地自带的 `dinov2` 源码，避免 `torch.hub` 联网下载失败。
2. **官方内外参整理与外参链推导**
   * 将 BotanicGarden 官方标定汇总至 `config/botanic_calib.yaml`，明确以下坐标变换链：
     * 双目基线 $B = 0.253737\text{ m}$，校正后内参 $K_{\text{rect}}$（$f_x = f_y = 654.788,\ c_x = 462.138,\ c_y = 306.054$，零畸变）。
     * 校正左目 $C_{\text{rect}}$ 到 Livox 雷达的外参（必须乘入极线校正旋转矩阵转置 $R_1^\top$）：
       $$T_{\text{livox}}^{C_{\text{rect}}} = (T_{\text{rgb0\_livox}})^{-1} \cdot \begin{bmatrix} R_1^\top & \mathbf{0} \\ \mathbf{0}^\top & 1 \end{bmatrix}$$
     * 与 FAST-LIO2 `/Odometry` 对接的外参（经核查 `laserMapping.cpp` 中 `pointBodyToWorld`，FAST-LIO2 `/Odometry` 输出的是 Livox 内置 IMU 坐标系 $T_W^I$）：
       $$T_W^{C_{\text{rect}}}(t) = T_W^I(t) \cdot T_I^{\text{livox}} \cdot T_{\text{livox}}^{C_{\text{rect}}}$$
3. **双目图像提取与极线校正验证（实验 1）**
   * 运行 `scripts/extract_rectified_stereo.py`，从 `datasets/1018_00_VLIO.bag` 中按时间戳同步提取全部 **964 对** `960×600` 左右目图像，执行 `cv2.stereoRectify` + `cv2.remap` 极线校正，并生成水平极线检查图 `rectify_check.png`。
4. **官方外参 3D→2D 投影验证（实验 2）**
   * 运行 `scripts/verify_extrinsic_overlay.py`，提取 Frame 10 附近 $\pm 0.15\text{ s}$ 的 Livox 原始点云经 $T_{C_{\text{rect}}}^{\text{livox}}$ 投影到校正后左图 `left_rect/000010.png`，生成 `lidar_overlay_000010.png` 目视确认外参精度。
5. **FoundationStereo 全包离线深度推理与增强 Bag 打包（实验 3）**
   * 先对前 15 帧做冒烟测试确认显存（RTX 4060 8 GB 无 OOM）与精度，再用 `scripts/run_foundation_stereo_batch.py`（`valid_iters=16`，FP16，支持 `--resume`）跑完全部 **964 帧**（耗时约 27 分钟，稳态约 `0.57 fps`）。
   * 运行 `scripts/pack_rgbd_bag.py`（使用系统 ROS Noetic Python 3.8 + `raw=True` 原样拷贝所有原始 topic），将校正后左图、深度图（`32FC1`，单位米）和 `CameraInfo` 回写打包生成 `datasets/1018_00_VLIO_rgbd.bag`。
6. **全轨迹多帧 2D→3D 定量对齐评估与实时 RViz 节点准备（实验 4）**
   * 运行 `scripts/verify_2d_to_3d_align.py`，在全轨迹均匀抽检 **Frame 10 / 200 / 500 / 800**，统计各距离段深度绝对/相对误差、3D 最近邻误差与命中率，并输出三联诊断图 `verify_*.png` 与融合点云 `fused_*.ply`。
   * 编写 `scripts/rgbd_lidar_align_node.py`，用于后续配合 FAST-LIO2 在 RViz 中实时查看 `/rgbd_cloud_world` 与 `/Laser_map` 的叠加效果。

---

## 二、产物清单与存储位置

### 1. 纳入 Git 管理的配置、脚本与文档（位于 `exp/botanic` 分支）

| 文件路径 | 作用说明 |
| :--- | :--- |
| `config/botanic_calib.yaml` | 整理后的 BotanicGarden 官方 `960×600` 双目内参及完整外参矩阵 |
| `scripts/extract_rectified_stereo.py` | 从 ROS1 bag 提取同步双目帧并做极线校正，导出 `meta.json` 与 `K_rect.txt` |
| `scripts/download_fs_weights.py` | FoundationStereo ViT-Small (`11-33-40`) 权重下载辅助脚本 |
| `scripts/run_foundation_stereo_batch.py` | FoundationStereo 批量 GPU 推理脚本（在 `foundation_stereo` 环境中运行） |
| `scripts/pack_rgbd_bag.py` | 原样保留原始 topic 并注入 RGB-D topic，生成增强 bag |
| `scripts/verify_extrinsic_overlay.py` | Livox 点云反投影到校正图像的外参核查脚本 |
| `scripts/verify_2d_to_3d_align.py` | 2D 深度 → 3D 点云与 Livox 激光点云定量对比、诊断图与融合 `.pcd`/`.ply` 生成脚本 |
| `scripts/rgbd_lidar_align_node.py` | 实时 ROS1 节点：订阅 FAST-LIO2 `/Odometry` 与 RGB-D，发布世界系 `/rgbd_cloud_world` |
| `docs/M1_experiment_guide.md` | 本文档（实验操作与产物核查指南） |
| `docs/M1_experiment_results.md` | M1 实验结果展示与结论报告 |
| `docs/assets/m1/*.jpg` | 结果展示报告引用的 7 张核心可视化图（压缩版，共 ~3.8 MB） |

### 2. 本地大体积数据与中间产物（已写入 `.gitignore`，不入 Git）

| 路径 | 大小 / 数量 | 内容说明 |
| :--- | :---: | :--- |
| `datasets/1018_00_VLIO_rgbd.bag` | **9.1 GB** | **最终 M1 核心数据产物**，包含原 bag 全部 topic + 964 帧对齐 RGB-D 三件套 |
| `datasets/1018_00_stereo_work/left_rect/` | 964 张 PNG | 极线校正后的左目彩色图（`960×600`） |
| `datasets/1018_00_stereo_work/right_rect/` | 964 张 PNG | 极线校正后的右目彩色图（`960×600`） |
| `datasets/1018_00_stereo_work/depth_npy/` | 964 个 `.npy` | FoundationStereo 输出的 `float32` 度量深度图（单位米，`0.0` 表示无效） |
| `datasets/1018_00_stereo_work/meta.json` | 1 个 JSON | 校正后 `K_rect`、`P1`、`R1`、`baseline`、`T_livox_crect`、`T_imu_crect` 及 964 帧精确时间戳 |
| `datasets/1018_00_stereo_work/rectify_check.png` | 2.3 MB | Frame 10 左右目拼接 + 水平绿线极线校正验证图 |
| `datasets/1018_00_stereo_work/lidar_overlay_000010.png` | 1.3 MB | Frame 10 Livox 原始点云投影到校正左图的外参验证图 |
| `datasets/1018_00_stereo_work/vis/` | 12 张 PNG | 每隔 100 帧保存的“左图 + 视差伪彩”质检图（含 `000010_vis.png`） |
| `datasets/1018_00_stereo_work/align_verify/verify_*.png` | 4 张 PNG | Frame 10/200/500/800 三联诊断图（左图 \| 深度伪彩 \| 误差散点叠加） |
| `datasets/1018_00_stereo_work/align_verify/fused_*.{pcd,ply}` | 各 4 个（约 2.3 MB/个） | Frame 10/200/500/800 融合 3D 点云（**真彩色 = FoundationStereo 2D→3D 点云，纯红色 = Livox 激光点云**；`.pcd` 供 `pcl_viewer`、`.ply` 供 Open3D） |
| `third_party/BotanicGarden/` | 518 MB | BotanicGarden 官方仓库（标定与配置来源） |
| `third_party/FoundationStereo/` | 790 MB | FoundationStereo 源码 + `pretrained_models/11-33-40/model_best_bp2.pth` |

> **磁盘清理提示**：在确认完成抽检且不再需要重新打包 bag 后，`datasets/1018_00_stereo_work/`（4.2 GB）中的中间图片和 `.npy` 可按需清理，不影响 `datasets/1018_00_VLIO_rgbd.bag` 的独立使用。

---

## 三、如何观察与核查各阶段产物

以下所有命令均默认在工作空间根目录 `/home/fxq/bgi_slam_ws` 下执行。

### 1. 查看融合 3D 点云（如 `fused_000010.pcd` / `.ply`）

每个 `fused_XXXXXX.{pcd,ply}` 文件都位于 **Livox 雷达坐标系**（X 向前、Y 向左、Z 向上）下，包含两类点：
* **真实 RGB 颜色点**：由 FoundationStereo 深度图经 `2D → 3D` 反投影并乘 $T_{\text{livox}}^{C_{\text{rect}}}$ 变换过来的点云（保留 0.5–25 m）；
* **纯红色点 `(255, 30, 30)`**：同一时刻（$\pm 0.10\text{ s}$）的 Livox 原始激光扫描点云（20 m 内）。

如果外参和深度都准确，你旋转视角后会看到**红色激光点像“蒙皮”一样紧紧贴合在彩色树干、地面和垃圾桶表面**。

#### 方法 A：使用 `foundation_stereo` 环境中的 Open3D 查看（最推荐，渲染清晰、交互流畅）
```bash
conda activate foundation_stereo
python -c "import open3d as o3d; pcd = o3d.io.read_point_cloud('datasets/1018_00_stereo_work/align_verify/fused_000010.ply'); o3d.visualization.draw_geometries([pcd], window_name='Fused FS(RGB) + LiDAR(Red)')"
```
* **常用操作**：
  * 鼠标左键拖动：旋转视角；滚轮：缩放；按住 `Shift + 左键` 或中键拖动：平移；
  * 按 `+` / `-` 键：放大/缩小点云尺寸（建议按 1–2 次 `-` 观察树干横截面贴合度）；
  * 按 `H` 键：在终端打印全部快捷键；按 `Q` / `Esc`：退出。

#### 方法 B：使用系统自带 `pcl_viewer`（无需切换 Conda 环境，需打开 `.pcd` 格式）
```bash
pcl_viewer datasets/1018_00_stereo_work/align_verify/fused_000010.pcd
```
* **常用操作**：
  * 按数字键 **`5`**（或确认默认即为 RGB 模式）确保按真实颜色显示；
  * 按 **`+` / `-`** 调整点的大小；按 **`r`** 重置相机视角；按 **`q`** 退出。

#### 方法 C：查看其他抽检帧或任意指定帧
已有现成文件：`fused_000010.{pcd,ply}`、`fused_000200.{pcd,ply}`、`fused_000500.{pcd,ply}`、`fused_000800.{pcd,ply}`。如果想额外生成任意帧（例如第 350 帧、第 650 帧）的融合点云和误差统计，直接运行：
```bash
python3 scripts/verify_2d_to_3d_align.py \
  --bag datasets/1018_00_VLIO.bag \
  --work_dir datasets/1018_00_stereo_work \
  --frames 350 650
```

---

### 2. 查看 2D 验证图片（极线校正、外参投影、深度图与误差图）

可直接在 VS Code 中点击打开，或在终端用系统看图工具 `eog` 打开：
```bash
# 查看双目极线校正效果（绿线两侧特征点是否严格同一行）
eog datasets/1018_00_stereo_work/rectify_check.png

# 查看官方外参 Livox 3D->2D 投影效果（树干与垃圾桶轮廓是否严丝合缝）
eog datasets/1018_00_stereo_work/lidar_overlay_000010.png

# 查看全轨迹 4 帧的三联定量诊断图（左图 | 深度伪彩 | 蓝=误差0m/红>=1m）
eog datasets/1018_00_stereo_work/align_verify/verify_*.png

# 查看每隔 100 帧的视差质检图
eog datasets/1018_00_stereo_work/vis/*_vis.png
```

---

### 3. 检查增强 RGB-D ROS Bag（`1018_00_VLIO_rgbd.bag`）

```bash
# 1) 查看全部 topic、消息数、时长与数据类型
rosbag info datasets/1018_00_VLIO_rgbd.bag

# 2) 用 rqt_image_view 播放查看校正后左图与深度图（需另开终端先跑 roscore）
rosbag play datasets/1018_00_VLIO_rgbd.bag
# 在另一终端执行：
rosrun image_view image_view image:=/dalsa_color/left/image_rect
rosrun image_view image_view image:=/dalsa_color/left/depth_rect _image_transport:=raw
```

---

### 4. 在 RViz 中实时观察 FAST-LIO2 建图与 RGB-D 2D→3D 点云叠加

开 **3 个终端**（均在 `/home/fxq/bgi_slam_ws` 下执行 `source devel/setup.bash`）：

* **终端 1：启动 FAST-LIO2**
  > **注意**：`src/FAST_LIO/config/botanic_avia.yaml` 默认 `blind: 4`（会过滤 4 m 内激光点）。如果你想在 RViz 中同时对比 1–4 m 近景树干与 RGB-D 点云的重合度，建议临时将 `blind` 改为 `0.5`。
  ```bash
  source devel/setup.bash
  roslaunch fast_lio mapping_botanic.launch
  ```

* **终端 2：启动 2D→3D 对齐叠加节点**（自动插值 `/Odometry` 位姿并乘 $T_{\text{imu}}^{C_{\text{rect}}}$ 发布 `/rgbd_cloud_world`）
  ```bash
  source devel/setup.bash
  python3 scripts/rgbd_lidar_align_node.py _calib_yaml:=config/botanic_calib.yaml _pixel_stride:=3 _max_depth:=20.0
  ```

* **终端 3：慢速或原速播放增强 RGB-D bag**
  ```bash
  rosbag play datasets/1018_00_VLIO_rgbd.bag -r 0.5
  ```

* **RViz 显示配置**：
  1. 确认 `Fixed Frame` 为 `camera_init`；
  2. 点击左下角 `Add` → `By topic` → 选择 `/rgbd_cloud_world` (`PointCloud2`)；
  3. 将该点云的 `Color Transformer` 改为 `RGB8`，`Size (m)` 设为 `0.03`；
  4. 与 FAST-LIO2 自带的 `/Laser_map`（或 `/cloud_registered`）同时勾选，即可实时观察跨模态点云在全局地图中的贴合效果。

---

## 四、全流程一键复现命令参考

如果后续要对 BotanicGarden 的其他序列（如 `1005_00`、`1018_13` 等）重复整个 M1 流程，按以下 4 步执行即可：

```bash
# Step 1: 提取并极线校正双目帧（系统 Python 3.8）
python3 scripts/extract_rectified_stereo.py \
  --bag datasets/<你的包>.bag \
  --calib config/botanic_calib.yaml \
  --out_dir datasets/<序列名>_stereo_work

# Step 2: FoundationStereo 离线批量推理（foundation_stereo 环境，支持断点续跑 --resume）
/home/fxq/anaconda3/envs/foundation_stereo/bin/python scripts/run_foundation_stereo_batch.py \
  --work_dir datasets/<序列名>_stereo_work \
  --ckpt third_party/FoundationStereo/pretrained_models/11-33-40/model_best_bp2.pth \
  --valid_iters 16 --vis_every 100 --resume

# Step 3: 回写生成增强 RGB-D bag（系统 Python 3.8）
python3 scripts/pack_rgbd_bag.py \
  --in_bag datasets/<你的包>.bag \
  --work_dir datasets/<序列名>_stereo_work \
  --out_bag datasets/<序列名>_rgbd.bag

# Step 4: 多帧定量对齐评估与融合点云导出
python3 scripts/verify_2d_to_3d_align.py \
  --bag datasets/<你的包>.bag \
  --work_dir datasets/<序列名>_stereo_work \
  --frames 10 200 500 800
```
