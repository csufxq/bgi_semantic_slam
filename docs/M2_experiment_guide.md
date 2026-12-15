# M2 阶段实验操作与核查指南（树干实时分割、跨模态赋色建图与 3D 语义几何提取）

> **分支**：`exp/botanic`  
> **依赖前置**：M1 阶段生成的 `datasets/1018_00_VLIO_rgbd.bag` 与官方标定 `config/botanic_calib.yaml`（参见 [M1_experiment_guide.md](M1_experiment_guide.md)）  
> **阶段目标（M2-Part1 + M2-Part2）**：聚焦单一刚性语义目标 **树干（`tree trunk`）**，在 FAST-LIO2 底座上完整打通：
> 1. **M2-Part1**：零样本轻量实例分割（`YOLOE-11s-seg` + SAVPE）→ 2D 掩码 + 深度反投影 → 射线感知 3D 跨模态激光匹配与统一赋色 → 一键 `roslaunch` + RViz 实时建图与全局 `.pcd` 导出；
> 2. **M2-Part2**：2D 骨架剪枝去分叉（方案 A）→ 三个核心 3D 语义几何属性提取（**3D PCA 主方向、多层垂直切片圆拟合直径 + 视觉法线测径兜底、离地 1.3 m 固定胸高 DBH 空间锚点**）→ 跨帧自适应卡尔曼滤波追踪（`Trunk3DTracker`）→ RViz 3D 几何 `MarkerArray` 可视化与全局 `landmarks.json/.csv` 自动导出。

---

## 一、本阶段已完成的工作与实验流程

整个 M2 阶段共完成了 **7 个有序环节与核心实验**：

1. **Python 3.11 GPU 环境与 ROS1 Noetic 直连打通**
   * 在 M1 已建好的 `foundation_stereo` 环境（Python 3.11 + `torch 2.4.1+cu121`）中安装了 `ultralytics 8.4.233` 以及纯 Python ROS 桥接依赖（`rospkg`、`catkin_pkg`、`defusedxml`、`netifaces`）。
   * 实测验证 `foundation_stereo` 环境的 Python 3.11 可直接 `import rospy` / `message_filters` / `sensor_msgs` / `nav_msgs` / `visualization_msgs`（图像与点云零拷贝解码，不依赖 Python 3.8 编译的 `cv_bridge`），GPU 节点可直接由 `roslaunch` 一键拉起。

2. **零样本轻量树干实例分割选型与提示工程（实验 1）**
   * 选用 **Ultralytics `YOLOE-11s-seg`**（仅 **27 MB** 单阶段开放词汇实例分割模型，无需任何标注与训练）。
   * 利用内置 **SAVPE 视觉提示机制**：运行 `scripts/test_yoloe_vp.py`，从 Frame 10 和 Frame 200 的少量典型树干框提取并 L2 归一化融合出 **3.2 KB** 视觉提示向量 `config/tree_trunk_pe.pt`（Frame 500、800 严格作为未见泛化测试帧）。
   * 运行时直接加载 `yoloe-11s-seg.pt + config/tree_trunk_pe.pt`，无需加载 572 MB MobileCLIP，启动 `< 1 s`、峰值显存仅 **209 MB**、`imgsz=960` 下推理 **~13 ms（77 FPS）**；配合掩码包含度 NMS（`overlap_thresh=0.40`）消除重复框。

3. **2D 骨架剪枝去分叉（方案 A）与 2D→3D 反投影（实验 2）**
   * 借鉴视觉章茶花枝干拓扑解析方法，在 `src/FAST_LIO/scripts/trunk_geometry.py` 中实现了快速 2D 骨架提取（大掩码按 `skel_max_dim=220` 降采样提速，单树均值仅 `4.73 ms`）+ 自适应毛刺剪枝 + 分支点（`neighbors >= 3`）打断。
   * 选出最下方/最长的主干段并在上方分支点处裁剪 2D 掩码，干净切掉 Y 形分叉树冠枝条；同步计算视觉章的 **2D 骨架法线 3D 测径 $D_{\text{vis}}$**（作为稀疏兜底及跨模态消融对照）。
   * 对去分叉后的主干掩码做 `3×3` 椭圆核腐蚀 + `0.8–12.0 m` 深度截断 + 中值/IQR 鲁棒滤波，经 $K_{\text{rect}}$ 反投影与外参链 $T_W^I(t_{\text{img}}) \cdot T_I^{\text{livox}} \cdot T_{\text{livox}}^{C_{\text{rect}}}$ 映射到世界系 `camera_init`。

4. **3D–3D 跨模态匹配算法对比与改进（实验 3）**
   * 新增 `src/FAST_LIO/config/botanic_avia_semantic.yaml`，将 FAST-LIO2 `blind` 从 `4.0` 调小为 `0.5`，确保 1–4 m 近景树干具备完整激光点。
   * 通过 `scripts/verify_m2_trunk_matching.py` 对比**方案 A（各向同性固定球 `0.22 m` / `0.60 m`）**与**方案 B（两阶段射线感知 1-DoF 径向对齐 + `0.16 m` 紧致 KD-Tree 匹配）**：方案 B 先沿视线单位向量 $\hat{\mathbf{r}}$ 估计并补偿双目径向深度偏移 $\Delta z$，再收紧匹配半径至 `0.16 m`，6–11 m 处树干激光点召回提升 **2×–18×** 且零地面/背景串色。

5. **三个 3D 树干语义几何属性提取与离线消融基准（实验 4，M2-Part2 核心）**
   * 在 `src/FAST_LIO/scripts/trunk_geometry.py` 中实现，并通过 `scripts/verify_m2_geometry.py` 在 4 帧上完成跨模态对比与逐环节耗时基准：
     1. **3D PCA 主方向 $\mathbf{v}$**：对匹配激光点云去掉上下 10% 高度并做两轮鲁棒 PCA（剔除径向离群点），强制 Z 轴朝上（$v_z \ge 0$），计算物理倾角 $\theta = \arccos(|v_z|)$ 与线性度 $L = (\lambda_1 - \lambda_2)/\lambda_1$，并以 $L \ge 0.55,\ \theta \le 35^\circ$ 过滤非树干杂点。
     2. **近似直径 $D$（跨模态混合方案）**：在垂直于 $\mathbf{v}$ 的正交截面（横轴 $\mathbf{u}_1$、视线径向 $\mathbf{u}_2$）沿主轴 `[15%, 85%]` 切出 6 层厚度 `0.22 m` 的薄片，执行向量化 3 点 RANSAC + Kåsa 最小二乘 2D 圆拟合，并施加**弦宽物理护栏**（$0.85\,w_{\text{chord}} \le 2R \le 1.65\,w_{\text{chord}}$、$\text{RMSE} \le 38\text{ mm}$、圆心不越过前弧面）；要求 $\ge 2$ 层有效圆切片采用 `lidar_circle`，不足时平滑回退到带单侧偏移补偿的 `lidar_chord`，激光稀疏（$< 35$ 点）时由视觉法线测径 $D_{\text{vis}}$ 兜底。
     3. **固定胸高 DBH 空间位置 $\mathbf{p}_0$（`z_gnd + 1.3 m`）**：取各切片拟合圆心中位数得到真实几何轴心 $\mathbf{p}_{\text{axis}}$（消除单侧扫描 ~12 cm 偏心）；在树干周边 `[0.45 m, 2.20 m]` 环形地面激光点取 `P10` 得局部地面高程 $z_{\text{gnd}}$；沿 $\mathbf{v}$ 投影至 $z_{\text{dbh}} = z_{\text{gnd}} + 1.30\text{ m}$ 得锚点 $\mathbf{p}_0$（同时记录相对原点距离 $\|\mathbf{p}_0\|$ 与可见高度区间 `[t_min, t_max]`）。

6. **跨帧时序追踪与自适应卡尔曼滤波融合（实验 5，M2-Part2 核心）**
   * 将视觉章的 `Branch3DTrack` / `Branch3DTracker` 移植并升级为 `Trunk3DTrack` / `Trunk3DTracker`：
     * 质量自适应 1D 卡尔曼滤波融合直径（`lidar_circle` 权重最高，随有效点数与置信度动态调整观测方差 $R$）；
     * 质量加权滑动平均融合 3D PCA 主轴 $\mathbf{v}$；
     * 垂直主轴法平面更新 $\mathbf{p}_0$ 并平滑锁定 `z_gnd + 1.3 m`；
     * 两阶段（高置信度匹配 + 低置信度救回）匈牙利关联（点线距 + 轴向夹角 + 相对直径差）+ 共线归并 + 离场确认地标永久归档。

7. **一键 `roslaunch` 实时联动、RViz 3D 几何可视化与全产物自动落盘（实验 6）**
   * `semantic_trunk_node.py` 内部维护向量化体素累加器（`/semantic/bg_map`、`/semantic/matched_map`，`latch=True` + RViz `Decay Time = 0`，彻底解决时间戳过期丢点问题），并新增 **`/semantic/trunk_markers`**（`MarkerArray`）实时渲染半透明拟合圆柱、黄色 PCA 箭头、红色 DBH 锚点球和悬浮文字标注。
   * 退出按 `Ctrl+C` 或调用 `/semantic/save_map` 服务时，自动同步导出 4 份产物：`<prefix>_full_map.pcd`、`<prefix>_trunks_only.pcd`、`<prefix>_landmarks.json`、`<prefix>_landmarks.csv`。

---

## 二、产物清单与存储位置

### 1. 纳入 Git 管理的配置、脚本与文档（位于 `exp/botanic` 分支）

| 文件路径 | 作用说明 |
| :--- | :--- |
| `src/FAST_LIO/launch/mapping_botanic_semantic.launch` | **一键启动入口**：拉起 FAST-LIO2、实时树干分割/匹配/几何追踪节点与预配置 RViz |
| `src/FAST_LIO/scripts/semantic_trunk_node.py` | 实时 ROS1 主节点：YOLOE 树干分割 + 射线匹配 + 3D 几何与卡尔曼追踪 + RViz Marker + 地图/地标落盘 |
| `src/FAST_LIO/scripts/trunk_geometry.py` | **M2-Part2 核心算法库**：2D 骨架去分叉、视觉法线测径、3D 鲁棒 PCA、向量化多层圆拟合、DBH 锚点与 `Trunk3DTracker` |
| `src/FAST_LIO/config/botanic_avia_semantic.yaml` | FAST-LIO2 语义建图专用配置（`blind: 0.5`，保证近景 1–4 m 树干激光点完整） |
| `src/FAST_LIO/rviz_cfg/botanic_semantic.rviz` | 预配置 RViz 界面（2D 分割+骨架窗、3D 实时建图、亮绿树干点云、3D 拟合圆柱/PCA 箭头/DBH 锚点与标签） |
| `config/tree_trunk_pe.pt` | 3.2 KB 多视角树干 SAVPE 视觉提示向量（通过 `.gitignore` 白名单入库） |
| `scripts/test_yoloe_vp.py` | 树干多视角 SAVPE 提示向量生成与 4 帧分割基准脚本 |
| `scripts/verify_m2_trunk_matching.py` | M2-Part1 离线 4 帧匹配消融脚本（`--mode {radial,isotropic}`，输出对比图与 `.pcd/.ply`） |
| `scripts/verify_m2_geometry.py` | **M2-Part2 离线 4 帧几何验证脚本**：输出纯视觉 vs LiDAR 测径对比表（CSV）、各步毫秒耗时与 4 帧双联诊断图 |
| `docs/M2_experiment_guide.md` | 本文档（M2 全阶段实验操作、产物核查与后续规划指南） |
| `docs/M2_experiment_results.md` | M2 实验结果展示与结论报告（含 Part1 消融、Part2 4 帧跨模态对比及全轨迹 875 帧实机地标统计） |
| `docs/assets/m2/*.jpg` | 结果报告引用的 10 张核心可视化图（Part1 6 张 + Part2 4 张，共 ~4.5 MB） |

### 2. 本地大体积模型与运行产物（已由 `.gitignore` 忽略，不入 Git）

| 路径 | 大小 / 数量 | 内容说明 |
| :--- | :---: | :--- |
| `third_party/weights/yoloe-11s-seg.pt` | 27 MB | YOLOE-11s-seg 零样本实例分割权重（运行时必须存在） |
| `datasets/1018_00_stereo_work/lidar_cache/` | 4 个 `.npy` | Frame 10/200/500/800 预提取 Livox 原始点云缓存 |
| `datasets/1018_00_stereo_work/seg_bench/grid_yoloe11s_imgsz960_clean.jpg` | 756 KB | 4 帧树干实例分割四宫格质检图 |
| `datasets/1018_00_stereo_work/m2_verify/` & `m2_verify_iso{022,060}/` | 消融产物 | 方案 B（`0.16m`）与方案 A（`0.22m`/`0.60m`）对比图及 `.pcd/.ply` |
| `datasets/1018_00_stereo_work/m2_geom_verify/geom_panel_*.jpg` | 4 张 JPG | **M2-Part2 4 帧双联诊断图**（左：去分叉骨架+法线测径；右：3D PCA 箭头+DBH 拟合圆环） |
| `datasets/1018_00_stereo_work/m2_geom_verify/m2_geom_table.csv` | 1 个 CSV | 4 帧 8 棵树的纯视觉 vs LiDAR 测径与全环节耗时对比数据表 |
| `src/FAST_LIO/PCD/semantic/<prefix>_{full_map,trunks_only}.pcd` | 实时运行生成 | 退出自动保存的全局 3D 语义地图（淡灰背景+亮绿树干）与纯树干点云 |
| `src/FAST_LIO/PCD/semantic/<prefix>_landmarks.{json,csv}` | 实时运行生成 | 退出自动保存的全局确认树干语义地标库（含 `p0_dbh`、`pca_axis`、`diameter_mm`、`hits` 与整帧耗时统计） |

---

## 三、如何运行、观察与调参确认

以下所有命令默认在 `/home/fxq/bgi_slam_ws` 目录下执行。

### 1. 一键在 RViz 中实时观看 2D 分割 + 3D 建图赋色 + 3D 几何地标（圆柱 / PCA / DBH）

```bash
# 终端 1：启动 FAST-LIO2 + 实时树干分割、赋色与 3D 几何追踪 + RViz
source /opt/ros/noetic/setup.bash
source devel/setup.bash
roslaunch fast_lio mapping_botanic_semantic.launch

# 终端 2：播放 M1 生成的增强 RGB-D bag（-s 15 跳过开头 15 秒无激光数据空白段）
rosbag play datasets/1018_00_VLIO_rgbd.bag -s 15
```

* **RViz 显示项说明**：
  * `Real-Time Tree Trunk Segmentation`（`/semantic/seg_image`）：实时 2D 去分叉树干掩码、黄色中心骨架、红心分支点、`T#ID D/Inc` 标签以及底部状态栏实时耗时分解（`Seg / Skel / Match / G3D / Tot`）。
  * `3D Mapping Background (FAST-LIO2)`（`/semantic/bg_map`，淡灰色）与 `Current LiDAR Scan`（`/cloud_registered`，白色）：实时 FAST-LIO2 全局 3D 建图。
  * `Colored Tree Trunks (3D Map / Current Frame)`（`/semantic/matched_map`、`/semantic/matched_cloud`，**亮翠绿色**）：跨模态匹配的 3D 树干激光点云。
  * **`Tree Trunk Geometry (Cylinders / PCA / DBH)`（`/semantic/trunk_markers`）**：
    * `trunk_cylinders`：按卡尔曼滤波后直径与实测高度绘制的半透明绿色 3D 拟合圆柱；
    * `trunk_pca_axes`：亮黄色 3D PCA 主方向箭头（重力朝上）；
    * `trunk_dbh_anchors`：红色小球标记离地 `1.3 m` 胸高处真实几何轴心 $\mathbf{p}_0$；
    * `trunk_labels`：树顶悬浮文字标注 `T#ID D:xx.xcm / Inc:x.xdeg d:x.xm`（可在左侧展开 `Namespaces` 按需勾选/隐藏任意一项）。
  * **RViz 视口调节提示**：如右侧 3D 视口偏窄，在顶部菜单 `Panels` 中取消勾选 `Time` 面板即可自由拉宽 3D 视口；也可双击 2D 图像窗标题栏拖为独立悬浮窗。

* **常用启动调参 & 产物保存命令**：
  ```bash
  # 1) 默认运行：播放结束后 Ctrl+C 自动导出 full_map.pcd、trunks_only.pcd、landmarks.json 与 landmarks.csv
  roslaunch fast_lio mapping_botanic_semantic.launch

  # 2) 自定义输出前缀（避免覆盖历史实验结果）与胸高高度（默认 1.30 m）
  roslaunch fast_lio mapping_botanic_semantic.launch save_map_prefix:=1018_full dbh_height_m:=1.30

  # 3) 仅跑纯赋色建图（关闭 3D 几何拟合与骨架）
  roslaunch fast_lio mapping_botanic_semantic.launch enable_geometry:=false

  # 4) 运行中不退出，随时手动触发保存一次 PCD + landmarks
  rosservice call /semantic/save_map

  # 5) 用 pcl_viewer 离线查看导出的全局 3D 语义地图（按 5 切换 RGB 模式，+/- 调点大小）
  pcl_viewer src/FAST_LIO/PCD/semantic/semantic_full_map.pcd
  ```

### 2. 复现 M2-Part2 离线 4 帧跨模态测径与耗时基准
```bash
# 运行 4 帧（Frame 10 / 200 / 500 / 800）离线几何验证，输出对比表、CSV 与 4 张双联诊断图
/home/fxq/anaconda3/envs/foundation_stereo/bin/python scripts/verify_m2_geometry.py

# 查看 4 帧双联诊断图与数据表
eog datasets/1018_00_stereo_work/m2_geom_verify/geom_panel_*.jpg
column -t -s, datasets/1018_00_stereo_work/m2_geom_verify/m2_geom_table.csv
```

### 3. 离线查看单帧 3D 赋色点云与 M2-Part1 消融图
```bash
# pcl_viewer 直接打开 .pcd（按 5 切换 RGB，+/- 调点大小）
pcl_viewer datasets/1018_00_stereo_work/m2_verify/m2_matched_000500.pcd
pcl_viewer datasets/1018_00_stereo_work/m2_verify_iso022/m2_matched_000500.pcd
pcl_viewer datasets/1018_00_stereo_work/m2_verify_iso060/m2_matched_000500.pcd

# 查看消融对比总图
eog docs/assets/m2/m2_ablation_comparison.jpg
```

---

## 四、后续阶段计划（下一步要做的事情）

1. **M3：全轨迹多帧语义地标精细化与全局去重检查**
   * 当前 `Trunk3DTracker` 已在全轨迹跑出 **49 棵**确认树干地标（全部 `lidar_circle`）；下一步可在 `semantic_landmarks.json` 上检查重访路段是否存在因纯 LIO 累计 Z 漂移（例如约 `1.5 m` 高度漂移）导致的同一棵树重复建标，为闭环/重定位做好地标清洗与评估。
2. **M4：基于树干语义地标的跨模态重定位与闭环**
   * 直接读取 `<prefix>_landmarks.json` 中的 `p0_dbh`、`pca_axis` 和 `diameter_mm`，构建 SE(3) 不变**树干三角形/子图拓扑描述子**（边长 + 顶点直径差 + 主轴夹角约束，参考 `STD` / `TreeLoc` / `Outram`）；
   * 在重访路段或切分轨迹上验证单帧/短窗口 6-DoF 重定位精度与召回率，并进一步接入后端位姿图优化（GTSAM）消除 FAST-LIO2 的长距离漂移。
