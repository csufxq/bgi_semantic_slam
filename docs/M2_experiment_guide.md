# M2 阶段实验操作与核查指南（树干实时分割与 2D→3D 跨模态赋色建图）

> **分支**：`exp/botanic`  
> **依赖前置**：M1 阶段生成的 `datasets/1018_00_VLIO_rgbd.bag` 与官方标定 `config/botanic_calib.yaml`（参见 [M1_experiment_guide.md](M1_experiment_guide.md)）  
> **当前阶段范围（M2-Part1）**：聚焦单一刚性语义目标 **树干（`tree trunk`）**，完成零样本轻量分割模型选型、2D 掩码 + 深度反投影、与 FAST-LIO2 3D 激光点云的跨模态匹配与统一赋色，以及一键 `roslaunch` + RViz 实时联动展示。（三个语义几何属性——直径、PCA 主方向、空间位置——将在下一小节商榷计算细节后接入。）

---

## 一、本阶段已完成的工作与实验流程

整个 M2（Part1）共完成了 **5 个关键环节与对比实验**：

1. **Python 3.11 GPU 环境与 ROS1 Noetic 直连打通**
   * 在 M1 已建好的 `foundation_stereo` 环境（Python 3.11 + `torch 2.4.1+cu121`）中安装了 `ultralytics 8.4.233` 以及纯 Python ROS 桥接依赖（`rospkg`、`catkin_pkg`、`defusedxml`、`netifaces`）。
   * 实测验证 `foundation_stereo` 环境的 Python 3.11 可直接 `import rospy` / `message_filters` / `sensor_msgs` / `nav_msgs`（图像与点云均通过 `np.frombuffer` / `tobytes` 零拷贝转换，不依赖 Python 3.8 编译的 `cv_bridge`），因此 GPU 分割节点可直接通过 `roslaunch` 一键拉起，无跨进程 IPC 延迟。

2. **零样本轻量树干实例分割选型与提示工程（实验 1）**
   * 选用 **Ultralytics `YOLOE-11s-seg`**（仅 **27 MB** 单阶段开放词汇实例分割模型，无需任何标注与训练）。
   * 采用其内置的 **SAVPE 视觉提示机制**：运行 `scripts/test_yoloe_vp.py`，从 Frame 10 和 Frame 200 的少量典型树干框提取并 L2 归一化融合出一个仅 **3.2 KB** 的多视角树干视觉提示向量 `config/tree_trunk_pe.pt`（Frame 500、800 严格作为未见过的泛化测试帧）。
   * **工程优势**：运行时直接加载 `yoloe-11s-seg.pt + config/tree_trunk_pe.pt`，无需加载 572 MB 的 MobileCLIP 文本编码器，节点启动 `< 1 s`、显存仅 **209 MB**、`imgsz=960` 下推理仅 **~13 ms（77 FPS）**。
   * **掩码去重后处理**：加入**掩码包含度 NMS**（`overlap_thresh=0.40`，`min_area=350`），有效抑制同一棵树干出现“上段 + 全段”重叠重复框的问题。

3. **2D 掩码 + 深度反投影得到相机系单物体点云（实验 2）**
   * 对每个树干实例掩码执行 3×3 椭圆核形态学腐蚀（去掉边界深度跳变“飞点”）；
   * 结合 M1 结论截取高精度深度区间 **`0.8 m – 12.0 m`**，并执行**中值 + IQR 鲁棒深度滤波**（`|Z - med| <= max(0.40, 1.5*IQR)`），剔除透过树皮边缘/树缝打到背景的异常点；
   * 按校正内参 $K_{\text{rect}}$ 反投影至相机坐标系 $C_{\text{rect}}$，再经外参链 $T_W^I(t_{\text{img}}) \cdot T_I^{\text{livox}} \cdot T_{\text{livox}}^{C_{\text{rect}}}$ 映射至世界坐标系 `camera_init`。

4. **3D–3D 跨模态匹配算法对比与改进（实验 3，关键突破）**
   * **FAST-LIO2 近景配置适配**：新增 `src/FAST_LIO/config/botanic_avia_semantic.yaml`，将 `blind` 从 `4.0` 调小为 `0.5`，保证 1–4 m 黄金近景树干保留完整激光点云（保留原 `botanic_avia.yaml` 未动）。
   * **对比实验（各向同性匹配 vs 射线感知 1-DoF 径向对齐匹配）**：
     * 初版（**方案 A**）用固定半径各向同性球面 KD-Tree 匹配时存在两难：半径取 `0.22 m` 时，6–11 m 处树干因双目深度存在约 `0.25–0.50 m` 径向漂移而严重漏匹配（例如 Frame 500 仅匹配 22 点）；若强行放大半径至 `0.60 m`，横向同步膨胀导致树根地面与邻近灌木大面积串色。
     * 改进为**两阶段射线感知匹配（方案 B）**：
       1. 沿相机光心到物体质心的单位视线向量 $\hat{\mathbf{r}}$ 构造各向异性搜索管（横向容差紧缩至 `0.14 m`，径向容差随距离自适应 `clip(0.09 * d, 0.30, 1.40)`），求得激光表面与视觉表面之间的中位径向偏差 $\Delta z$；
       2. 将视觉树干点云沿 $\hat{\mathbf{r}}$ 平移 $\Delta z$ 贴合到激光表面，再执行 **`0.16 m` 紧致各向同性 KD-Tree 匹配**。
     * 通过 `scripts/verify_m2_trunk_matching.py`（支持 `--mode {radial,isotropic}` 及 `.pcd`/`.ply` 双格式导出）在 4 帧（Frame 10 / 200 / 500 / 800）上完成方案 A（`0.22 m`、`0.60 m`）与方案 B（`0.16 m`）消融对比，树干召回点数较 `0.22 m` 提升 **2×–18×**，且彻底避免 `0.60 m` 的地面/背景串色。

5. **一键 `roslaunch` 集成与 RViz 实时建图+统一赋色调试（实验 4）**
   * 编写实时 ROS1 节点 `src/FAST_LIO/scripts/semantic_trunk_node.py`、一键启动文件 `src/FAST_LIO/launch/mapping_botanic_semantic.launch` 及预配置 RViz 视图 `src/FAST_LIO/rviz_cfg/botanic_semantic.rviz`。
   * **解决 RViz 实时建图不可见问题与自动保存全局 `.pcd` 地图**：原 `Decay Time: 1000` 会因 2022 年 bag 时间戳与当前系统时间不匹配而被 RViz 全部丢弃；现改为节点内部维护向量化 3D 体素累加器 `FastVoxelAccumulator`，持续以 `latch=True` + RViz `Decay Time = 0` 发布，并支持退出时（`Ctrl+C`）自动导出标准二进制 `.pcd` 全局语义地图（同时提供 `/semantic/save_map` 运行时即时保存服务）：
     * `/semantic/bg_map`（淡灰色实时 FAST-LIO2 全局 3D 背景建图，`0.12 m` 体素）
     * `/semantic/matched_map`（所有识别出的树干**统一赋予同一种语义亮翠绿色 `RGB=(0, 255, 80)`**，`0.05 m` 体素）
     * `/semantic/seg_image`（同色 2D 树干实时分割图）

---

## 二、产物清单与存储位置

### 1. 纳入 Git 管理的配置、脚本与文档（位于 `exp/botanic` 分支）

| 文件路径 | 作用说明 |
| :--- | :--- |
| `src/FAST_LIO/launch/mapping_botanic_semantic.launch` | **一键启动入口**：同时拉起 FAST-LIO2、实时树干分割赋色节点与预配置 RViz |
| `src/FAST_LIO/scripts/semantic_trunk_node.py` | 实时 ROS1 节点：YOLOE 树干分割 + 2D→3D 射线感知匹配 + 实时 3D 语义建图发布 + 退出自动保存全局 `.pcd` |
| `src/FAST_LIO/config/botanic_avia_semantic.yaml` | FAST-LIO2 语义建图专用配置（`blind: 0.5`，确保近景 1–4 m 树干激光点完整） |
| `src/FAST_LIO/rviz_cfg/botanic_semantic.rviz` | 预配置 RViz 界面（含 2D 分割图像窗 + 3D 实时建图 + 统一亮绿色树干点云，全 `Decay Time: 0`） |
| `config/tree_trunk_pe.pt` | 3.2 KB 离线提取的多视角树干 SAVPE 视觉提示向量（通过 `.gitignore` 白名单入库） |
| `scripts/test_yoloe_vp.py` | 树干多视角 SAVPE 视觉提示向量生成与 4 帧分割基准脚本 |
| `scripts/verify_m2_trunk_matching.py` | 离线 4 帧端到端验证与消融对比脚本（支持 `--mode {radial,isotropic}`，输出对比图与 `.pcd`/`.ply` 3D 赋色点云） |
| `docs/M2_experiment_guide.md` | 本文档（M2 实验操作、观察与后续规划指南） |
| `docs/M2_experiment_results.md` | M2 实验结果展示与结论报告 |
| `docs/assets/m2/*.jpg` | 结果报告引用的 6 张核心可视化图（含方案 A/B 消融对比总图，共 3.1 MB） |

### 2. 本地大体积模型与中间验证产物（已由 `.gitignore` 忽略，不入 Git）

| 路径 | 大小 / 数量 | 内容说明 |
| :--- | :---: | :--- |
| `third_party/weights/yoloe-11s-seg.pt` | 27 MB | YOLOE-11s-seg 零样本实例分割权重（运行时必须存在） |
| `datasets/1018_00_stereo_work/lidar_cache/` | 4 个 `.npy` | Frame 10/200/500/800 预提取的 Livox 原始点云缓存（供离线快速调参） |
| `datasets/1018_00_stereo_work/seg_bench/grid_yoloe11s_imgsz960_clean.jpg` | 756 KB | 4 帧树干实例分割四宫格质检图 |
| `datasets/1018_00_stereo_work/m2_verify/m2_panel_*.jpg` | 4 张 JPG | 方案 B（射线对齐 `0.16 m`）4 帧左右对比图（左：2D 分割 \| 右：匹配上的 3D 激光树干反投影） |
| `datasets/1018_00_stereo_work/m2_verify/m2_matched_*.{pcd,ply}` | 各 4 个（~0.9 MB/个） | 方案 B 单帧跨模态匹配 3D 点云（灰背景 LiDAR + 彩色匹配树干；`.pcd` 供 `pcl_viewer`、`.ply` 供 Open3D） |
| `datasets/1018_00_stereo_work/m2_verify_iso022/` | 4 张 JPG + 4 组 `.pcd/.ply` | 方案 A（各向同性固定球 `r=0.22 m`）消融产物（展示 6–11 m 漏配/断裂现象） |
| `datasets/1018_00_stereo_work/m2_verify_iso060/` | 4 张 JPG + 4 组 `.pcd/.ply` | 方案 A（各向同性放大球 `r=0.60 m`）消融产物（展示树根地面与邻物串色现象） |
| `datasets/1018_00_stereo_work/m2_verify_ablation/ablation_*.jpg` | 4 张高清 JPG | 单帧 4 列消融对比图（`2D Seg` \| `Plan A 0.22m` \| `Plan A 0.60m` \| `Plan B 0.16m`） |
| `src/FAST_LIO/PCD/semantic/<prefix>_{full_map,trunks_only}.pcd` | 实时运行后生成 | 实时语义建图退出自动导出的全局 3D 语义地图（淡灰背景+亮绿树干）与纯树干点云（`*.pcd` 已由 `.gitignore` 忽略） |

---

## 三、如何运行、观察与调参确认

以下所有命令默认在 `/home/fxq/bgi_slam_ws` 目录下执行。

### 1. 一键在 RViz 中观察实时 2D 树干分割 + 3D 实时建图与赋色

```bash
# 终端 1：启动 FAST-LIO2 + 实时树干分割与 3D 赋色节点 + RViz
source /opt/ros/noetic/setup.bash
source devel/setup.bash
roslaunch fast_lio mapping_botanic_semantic.launch

# 终端 2：播放 M1 生成的增强 RGB-D bag（-s 15 跳过开头 15 秒无激光数据空白段）
rosbag play datasets/1018_00_VLIO_rgbd.bag -s 15
```

* **RViz 界面各显示项说明**：
  * `Real-Time Tree Trunk Segmentation`（图像窗口）：订阅 `/semantic/seg_image`，显示实时 2D 树干轮廓、置信度、单棵树匹配激光点数（`L` 表示激光点，`d` 表示深度兜底点）以及耗时/累积体素数。若图像窗口遮挡中间 3D 区域，拖动其标题栏停靠到左下或右侧即可分屏查看。
  * `Current LiDAR Scan`（`/cloud_registered`，白色）：当前帧实时激光扫描。
  * `3D Mapping Background (FAST-LIO2)`（`/semantic/bg_map`，淡灰色）：实时累积的 FAST-LIO2 全局 3D 建图点云。
  * `Colored Tree Trunks (3D Map)`（`/semantic/matched_map`，**亮翠绿色**）：所有匹配到的树干激光点云在全局 3D 地图上的实时累积赋色。
  * `Colored Tree Trunks (Current Frame)`（`/semantic/matched_cloud`，亮翠绿色）：当前帧正在匹配赋色的树干点云。
  * `Camera 2D->3D Trunk Cloud (Debug)`（`/semantic/object_rgbd_cloud`，默认关闭）：勾选后可直观对比相机反投影出的原始蓝色 3D 树干点云与激光匹配结果的位置关系。

* **RViz 视口调节提示**：如果启动后右侧 3D 视口偏窄无法向左拖宽，可在顶部菜单 `Panels` 中取消勾选 `Time` 面板（或点 `Time` 面板右上角 `×` 关闭），随后即可自由拉宽右侧 3D 建图视口；也可双击 2D 图像标题栏将其拖成独立悬浮窗。

* **全局 3D 语义地图自动保存（`.pcd`）与常用启动调参示例**：
  * 播放完 bag 后在终端 1 按 `Ctrl+C` 退出节点，默认会自动保存两份标准二进制 `.pcd` 到 `src/FAST_LIO/PCD/semantic/`（运行时不退出也可通过 `rosservice call /semantic/save_map` 随时保存）：
    * `<prefix>_full_map.pcd`：淡灰背景建图 + 亮绿色树干的完整全局 3D 语义地图（已自动剔除树干表面 10 cm 内重叠的灰点，显示更锐利）；
    * `<prefix>_trunks_only.pcd`：仅包含匹配树干的全局 3D 点云。
  ```bash
  # 1) 默认运行：结束后按 Ctrl+C 自动导出 src/FAST_LIO/PCD/semantic/semantic_{full_map,trunks_only}.pcd
  roslaunch fast_lio mapping_botanic_semantic.launch

  # 2) 自定义输出目录和文件前缀（避免覆盖之前的结果）
  roslaunch fast_lio mapping_botanic_semantic.launch save_map_dir:=/home/fxq/bgi_slam_ws/src/FAST_LIO/PCD/semantic save_map_prefix:=1018_run1

  # 3) 更换树干统一配色、调低置信度，同时自定义保存前缀
  roslaunch fast_lio mapping_botanic_semantic.launch trunk_color_rgb:=255,70,30 conf:=0.08 max_depth:=14.0 save_map_prefix:=orange_run1

  # 4) 若临时调试不想保存 PCD，关闭开关即可
  roslaunch fast_lio mapping_botanic_semantic.launch save_map_on_exit:=false

  # 5) 运行过程中不退出节点，随时手动触发保存一次
  rosservice call /semantic/save_map

  # 6) 建图结束后直接用 pcl_viewer 打开查看（按 5 切换 RGB 模式，+/- 调点大小）
  pcl_viewer src/FAST_LIO/PCD/semantic/semantic_full_map.pcd
  pcl_viewer src/FAST_LIO/PCD/semantic/semantic_trunks_only.pcd
  ```

### 2. 离线查看单帧 3D 赋色匹配点云（`.pcd` / `.ply`）

#### 方法 A：系统自带 `pcl_viewer`（推荐，直接打开 `.pcd`，无需切换 Conda 环境）
```bash
# 查看方案 B（射线对齐 0.16m）3D 匹配效果
pcl_viewer datasets/1018_00_stereo_work/m2_verify/m2_matched_000500.pcd

# 对比查看方案 A（0.22m 漏配 vs 0.60m 地面串色）
pcl_viewer datasets/1018_00_stereo_work/m2_verify_iso022/m2_matched_000500.pcd
pcl_viewer datasets/1018_00_stereo_work/m2_verify_iso060/m2_matched_000500.pcd
```
（按 `5` 切换 RGB 彩色显示，按 `+/-` 调点尺寸，按 `r` 重置视角，按 `q` 退出。）

#### 方法 B：Open3D 交互查看（支持 `.ply` 与 `.pcd`，注意需在工作空间根目录执行）
```bash
conda activate foundation_stereo
python -c "import open3d as o3d; pcd = o3d.io.read_point_cloud('datasets/1018_00_stereo_work/m2_verify/m2_matched_000010.ply'); o3d.visualization.draw_geometries([pcd], window_name='M2 Matched Colored LiDAR Trunks')"
```

### 3. 查看离线 2D/3D 匹配对比图、消融对比图或重新评测其他参数
```bash
# 查看 4 帧分割图、3D 激光匹配对比图与方案 A/B 消融对比图
eog datasets/1018_00_stereo_work/seg_bench/grid_yoloe11s_imgsz960_clean.jpg
eog datasets/1018_00_stereo_work/m2_verify/m2_panel_*.jpg
eog docs/assets/m2/m2_ablation_comparison.jpg

# 如需测试方案 A（各向同性固定球）或方案 B（射线感知对齐）在不同半径下的效果：
/home/fxq/anaconda3/envs/foundation_stereo/bin/python scripts/verify_m2_trunk_matching.py \
  --lidar_cache_dir datasets/1018_00_stereo_work/lidar_cache \
  --model_path third_party/weights/yoloe-11s-seg.pt \
  --pe_path config/tree_trunk_pe.pt \
  --mode radial --match_radius 0.16 --out_dir datasets/1018_00_stereo_work/m2_verify

# 复现方案 A（各向同性 r=0.22m / r=0.60m）：
/home/fxq/anaconda3/envs/foundation_stereo/bin/python scripts/verify_m2_trunk_matching.py \
  --lidar_cache_dir datasets/1018_00_stereo_work/lidar_cache \
  --model_path third_party/weights/yoloe-11s-seg.pt \
  --pe_path config/tree_trunk_pe.pt \
  --mode isotropic --match_radius 0.22 --out_dir datasets/1018_00_stereo_work/m2_verify_iso022
```

### 4. 如需重新生成树干提示向量（例如更换场景/新树种）
修改 `scripts/test_yoloe_vp.py` 中参考帧的 2–3 个树干框坐标并重新运行，即可在 2 秒内刷新 `config/tree_trunk_pe.pt`：
```bash
/home/fxq/anaconda3/envs/foundation_stereo/bin/python scripts/test_yoloe_vp.py --imgsz 960 --conf 0.10
```

---

## 四、后续阶段计划（下一步要做的事情）

1. **M2-Part2：商榷并实现三个核心语义几何属性提取**
   * 与你共同敲定每棵树干的三个语义属性计算细节：
     * **空间位置**：3D 质心（或贴地根部点/胸高点）定义及是否做局部地面高度归一化；
     * **3D PCA 主方向**：协方差特征分解 + 重力方向统一约定（$v_z \ge 0$）+ 线性度/倾角滤波剔除树冠分支干扰；
     * **近似直径**：垂直主轴切片 + RANSAC 2D 圆拟合（或多高度切片中值半径），对比不同拟合方案在单侧遮挡下的鲁棒性。
   * 在 RViz 中增加 `MarkerArray` 显示（3D 拟合圆柱 + PCA 主轴箭头 + 直径/位置悬浮标签）。
2. **M3：多帧树干实例数据关联与全局语义地标融合**
   * 维护全局 `TreeLandmarkMap`（将连续多帧观测到的同一棵树干做 3D 关联与点云增量合并，消除重复重影实例，并持续平滑更新其质心、主方向与直径，输出结构化 `landmarks.json`）。
3. **M4：基于树干语义地标的跨模态重定位**
   * 基于全局树干地标构建 SE(3) 不变**三角形/子图拓扑描述子**（边长 + 顶点树干直径 + 主轴夹角约束，参考 `STD` / `TreeLoc` / `Outram`），在重访或切分轨迹上验证单帧/短窗口 6-DoF 重定位精度与召回率。
