# M3 阶段实验操作与核查指南（语义地标地图持久化、全局去重与 6-DoF 语义重定位）

> **分支**：`exp/botanic`  
> **依赖前置**：M2 阶段完成的实时树干分割、射线对齐跨模态匹配及 3D 语义几何提取框架（参见 [M2_experiment_guide.md](M2_experiment_guide.md)）  
> **阶段目标（M3.1 – M3.4）**：将 M2 的前端实时追踪产物升级为**去重、持久化、支持跨模态语义检索与无初值 6-DoF 全局重定位的树干语义地标地图系统**：
> 1. **M3.1**：升级语义地图数据结构至 `v2.0`（`semantic_map.json`），同步持久化 FAST-LIO2 关键帧轨迹、世界系/机体系局部观测与共视子图，并导出标准 TUM 轨迹；
> 2. **M3.2**：构建全局地标管理与短程去重融合层（归档重激活 + 逆方差/命中加权融合 + 长程回环防误并护栏），消除同趟遮挡碎片重影同时完整保留长程回环重访地标；
> 3. **M3.3**：基于 **DBH 锚点 $\mathbf{p}_0$ + 胸径 $D$ + 3D PCA 主方向 $\mathbf{v}$** 设计 SE(3) 不变树干语义三角描述子与耦合 PCA-SVD 的 6-DoF 全局重定位引擎；
> 4. **M3.4**：在 `1018_00_VLIO` 全轨迹上开展**真实回环重访重定位与全轨迹误闭环率评测**、**随机绑架（Kidnapped Robot）全图重定位压力测试**以及 **三组语义特征消融实验**。

---

## 一、本阶段已完成的工作与实验流程

整个 M3 阶段共按序推进并验证了 **4 项核心任务**：

### 1. M3.1：语义地图数据结构 v2.0 与关键帧/共视观测持久化
* 新增纯 Python + NumPy 模块 [semantic_map.py](../src/FAST_LIO/scripts/semantic_map.py)（无 ROS 运行依赖，在线节点与离线重定位/优化脚本共享同一套读写与子图接口）：
  * `SemanticMapRecorder`：逐帧记录有效 FAST-LIO2 关键帧位姿 $T_W^I$、相机位姿 $T_W^{C_{\text{rect}}}$、累计行程 `travel_m`，以及每棵观测树干在**世界系**与**当前关键帧 IMU 机体系**下的局部观测（`p0_dbh_imu`、`v_imu`、`diam_mm_obs`、`diam_vis_mm`、`inclination_deg_obs`、`linearity_obs`）。
  * 导出前自动调用 `tracker.consolidate_landmarks()` 并经由 `tracker.resolve_id()` 对历史观测做 ID 重映射，保证所有 `keyframes[*].observations` 均指向最终确认地标。
  * 同步提供 `build_local_submaps()`：仅利用局部相对里程计 $T_{a}^{k} = (T_W^a)^{-1} T_W^k$ 与机体系局部观测构建**零全局位姿泄露**的滑动窗口局部树干子图，直接用于 M3.3/M3.4 无初值重定位评测。
* 在 [semantic_trunk_node.py](../src/FAST_LIO/scripts/semantic_trunk_node.py) 中接入 `SemanticMapRecorder`，退出或触发 `/semantic/save_map` 服务时一次性输出 **6 份产物**：`<prefix>_map.json`、`<prefix>_landmarks.json`、`<prefix>_landmarks.csv`、`<prefix>_trajectory.tum`、`<prefix>_full_map.pcd`、`<prefix>_trunks_only.pcd`。

### 2. M3.2：全局语义地标管理、短程去重融合与长程回环护栏
* 针对 M2-Part2 实测中发现的两类现象——**同趟短程遮挡碎片重影**（如原 M2 的 `ID 18/19` 距 `0.13 m`、`ID 8/14` 距 `0.30 m`）与**长程回环重访漂移**（首尾 6 棵树经 114.5 m 行驶后累积漂移 `3.60–4.36 m`），在 [trunk_geometry.py](../src/FAST_LIO/scripts/trunk_geometry.py) 中实现了两级保护机制：
  1. **地标不确定性与时序元数据扩展（`Trunk3DTrack`）**：新增首/末次观测时间与关键帧号、累计行程区间 `[first_travel_m, last_travel_m]`、胸径/倾角/DBH 位置标准差（`diam_std_mm`、`diam_kf_std_mm`、`inc_std_deg`、`p0_std_m`）及 `merge_from()`（直径采用逆方差卡尔曼融合 $1/P_{\text{new}} = 1/P_1 + 1/P_2$，主轴 $\mathbf{v}$、锚点 $\mathbf{p}_0$ 与地面高程 $z_{\text{gnd}}$ 按观测命中数加权融合并重新锁定 `z_gnd + 1.30 m`）。
  2. **在线归档重激活（`_try_revive_archive`）+ 全局短程融合（`consolidate_landmarks`）**：仅当两地标满足**同趟护栏**（行程间隔 $\le 25\text{ m}$ 且时间间隔 $\le 35\text{ s}$）以及**空间-语义兼容门限**（水平距 $d_{xy} \le \max(0.55\text{ m},\ 1.25(r_1+r_2))$、高差 $d_z \le 0.35\text{ m}$、PCA 轴夹角 $\le 30^\circ$、胸径相对差 $\le 45\%$）时执行重激活或融合，并维护传递闭包映射 `id_remap` 与审计日志 `merge_events`。
  3. **长程回环防误并护栏**：在活跃关联 `_compute_cost()`、共线合并与全局归并三处同时施加行程间隔与高差门限（`dz > 0.75 m` 或 `travel_gap > 25 m` 禁止欧氏合并），确保长程闭环重访树干完整保留给 M3.3/M4。

### 3. M3.3：SE(3) 不变树干语义三角描述子与 6-DoF 全局重定位引擎
* 新增独立算法模块 [semantic_reloc.py](../src/FAST_LIO/scripts/semantic_reloc.py)（`SemanticTreeRelocalizer`）：
  1. **规范化三角形索引**：对所有边长在 `[1.0 m, 22.0 m]`、三角形最小垂高 $\ge 0.55\text{ m}$（剔除共线退化三树条带）的地标三元组，按对边长度 $l_0 \le l_1 \le l_2$ 规范排序并构建 3D `cKDTree`；对近等腰三角形（$|l_{k+1}-l_k| \le 0.35\text{ m}$）自动枚举置换以消除边界抖动。
  2. **三级语义剪枝与防翻转校验**：
     * **胸径过滤（`use_diam`）**：三顶点均满足 $|d_k^q - d_k^m| \le \max(65\text{ mm},\ 0.32\max(d_k^q, d_k^m))$；
     * **严格 SE(3) 不变 PCA 预过滤（`use_pca`）**：校验树间 PCA 夹角 $\theta_{jk} = \arccos(\mathbf{v}_j \cdot \mathbf{v}_k)$（容差 `14°`）及顶点 PCA 与邻边夹角 $\psi_{jk} = \arccos(\mathbf{v}_j \cdot \hat{\mathbf{e}}_{jk})$（容差 `14°`）；
     * **Kabsch 后有向（朝天）3D PCA 校验**：利用树干天然朝天生长的方向一致性，检查 $\arccos(\mathbf{R}\mathbf{v}_k^q \cdot \mathbf{v}_k^m) \le 15^\circ$，一步消除平面三角形 180° 上下镜像翻转和斜向相反的伪假设。
  3. **全子图一致性扩展 + 耦合 PCA 的闭式 6-DoF Kabsch SVD**：对全部候选假设进行 1-to-1 全子图内点扩展（$\le 4$ 棵树的极小子图要求 $\ge 3$ 内点，$\ge 5$ 棵树的多树子图要求 $\ge 4$ 一致性内点），最终对所有内点求解耦合 PCA 主轴的闭式 SE(3) 对齐：
     $$\min_{\mathbf{R} \in SO(3),\ \mathbf{t}} \sum_{k \in \mathcal{I}} \|\mathbf{R}\mathbf{p}_k^q + \mathbf{t} - \mathbf{p}_k^m\|^2 + \lambda_{\text{pca}} \sum_{k \in \mathcal{I}} \|\mathbf{R}\mathbf{v}_k^q - \mathbf{v}_k^m\|^2$$
     同时内置轻量化 Trimmed Point-to-Point ICP 精配准函数 `refine_se3_icp_point_to_point()` 供对比与 M4 调用。

### 4. M3.4：全轨迹闭环协议、随机绑架压力测试与三组语义消融
* 新增综合评测与绘图脚本 [eval_m3_reloc.py](../scripts/eval_m3_reloc.py)，在整包实机产出的 `m3_semantic_map.json` 上统一对比 3 种模式（严格配对相同随机查询集）：
  * **Baseline A (`pos_only`)**：仅使用 DBH 3D 空间位置 $\mathbf{p}_0$；
  * **Variant B (`pos_diam`)**：位置 $\mathbf{p}_0$ + 胸径 $D$；
  * **Ours C (`pos_diam_pca`)**：位置 $\mathbf{p}_0$ + 胸径 $D$ + 3D PCA 主方向 $\mathbf{v}$（含预过滤、有向校验与耦合 SVD）。
* 执行 3 组评测：**实验 1**（全轨迹 114.5 m 在线闭环协议：首尾真实重访召回 vs 中段非闭环误报率 FPR + 语义点云 ICP 精配准对比）、**实验 2**（随机大扰动 `±50 m / ±180° Yaw / ±15° Roll-Pitch` 绑架重定位：R1 完整局部子图 / R2 稀疏 3 树 / R3 稀疏 4 树 + 跨趟噪声）、**可视化图表生成**。

---

## 二、产物清单与存储位置

### 1. 纳入 Git 管理的核心代码、脚本与文档（`exp/botanic` 分支）

| 文件路径 | 作用说明 |
| :--- | :--- |
| `src/FAST_LIO/scripts/trunk_geometry.py` | 升级版 M3.2 追踪与去重库：不确定性/时序元数据、`merge_from`、归档重激活、短程融合与长程防误并护栏、离线去重接口 |
| `src/FAST_LIO/scripts/semantic_map.py` | **M3.1 新增**：`SemanticMapRecorder`、`semantic_map.json` v2.0 读写、TUM 轨迹导出及零泄露局部子图构建器 `build_local_submaps` |
| `src/FAST_LIO/scripts/semantic_trunk_node.py` | 实时 ROS1 节点升级：集成关键帧/局部观测录制、在线去重与 6 份全产物落盘 |
| `src/FAST_LIO/scripts/semantic_reloc.py` | **M3.3 新增**：SE(3) 不变树干语义三角描述子、`cKDTree` 检索、3 种消融模式、耦合 PCA-SVD 6-DoF 重定位与 Trimmed ICP |
| `scripts/eval_m3_reloc.py` | **M3.4 新增**：全轨迹闭环协议评测、随机绑架 3 场景消融基准、ICP 精配准测试及双联/三联诊断图生成 |
| `docs/M3_experiment_guide.md` | 本文档（M3 全阶段实验操作、产物核查与 M4 衔接指南） |
| `docs/M3_experiment_results.md` | M3 实验结果展示与结论报告（含 M3.1/3.2 实机地图体检、实验 1/2 消融量化表及诊断图展示） |
| `docs/assets/m3/m3_loop_revisit_reloc.png` | 114.5 m 全图地标分布与首尾 6 树真实回环重定位前后对齐对比图（252 KB） |
| `docs/assets/m3/m3_ablation_charts.png` | 三组语义属性消融综合对比柱状图（143 KB） |

### 2. 本地运行产物（已由 `.gitignore` 忽略，不入 Git）

| 路径 | 大小 / 内容 | 说明 |
| :--- | :---: | :--- |
| `src/FAST_LIO/PCD/semantic/m3_semantic_map.json` | 2.14 MB | **M3 v2.0 完整语义地图**：869 关键帧、1,459 条世界/机体系观测、48 棵去重地标、标定与 `merge_events` |
| `src/FAST_LIO/PCD/semantic/m3_semantic_landmarks.{json,csv}` | 48 棵地标 | 兼容 M2-Part2 的精简地标摘要与 CSV（含 `diam_std_mm`、`first/last_travel_m`、`merged_from` 等新字段） |
| `src/FAST_LIO/PCD/semantic/m3_semantic_trajectory.tum` | 869 位姿 | 标准 TUM 格式 FAST-LIO2 轨迹（可直接用于 `evo_traj` / 绘图） |
| `src/FAST_LIO/PCD/semantic/m3_semantic_{full_map,trunks_only}.pcd` | 422k / 87k 点 | M3 实机生成的全局融合语义点云与纯树干点云 |
| `datasets/gt_poses/GT_pose_qnew/gt_1018_00_qnew.bag` | 184 KB | 官方 BotanicGarden Leica 测绘级真值轨迹 bag（`/gt_poses`，10 Hz，1,301 帧，`VLP16` 坐标系） |
| `datasets/gt_poses/gt_1018_00.tum` | 1,300 帧 | 清洗后的标准 TUM 真值轨迹（剔除第 620 行 1 条 `NaN` 四元数，供 `eval_m3_reloc.py` 与 M4 使用） |
| `datasets/1018_00_stereo_work/m3_reloc_eval/m3_reloc_results.json` | 完整指标 JSON | 官方 Leica GT 基线校验 + 实验 1/2 消融与 ICP 精配准原始统计字典 |
| `datasets/1018_00_stereo_work/m3_reloc_eval/m3_ablation_table.csv` | 12 行汇总表 | 4 项基准 × 3 种消融模式的论文制表 CSV |
| `datasets/1018_00_stereo_work/m3_reloc_eval/*.png` | 2 张高清图 | M3.4 评测脚本直接生成的原始图表（已归档至 `docs/assets/m3/`） |

---

## 三、复现与核查操作步骤

### 1. 复现 M3.1 + M3.2 全轨迹实时建图与 v2.0 地图导出
终端 1 启动 FAST-LIO2 + 语义建图与全局去重节点（可选择是否开启 RViz，并指定导出前缀）：
```bash
cd /home/fxq/bgi_slam_ws
source /opt/ros/noetic/setup.bash
source devel/setup.bash
roslaunch fast_lio mapping_botanic_semantic.launch rviz:=true save_map_prefix:=m3_semantic
```
终端 2 播放对齐后的全段 RGB-D rosbag（跳过前 15 s 无雷达段）：
```bash
cd /home/fxq/bgi_slam_ws
source /opt/ros/noetic/setup.bash
rosbag play datasets/1018_00_VLIO_rgbd.bag -s 15
```
播完后按 `Ctrl+C` 自动落盘，或在任意时刻新开终端手动保存：
```bash
source /opt/ros/noetic/setup.bash
rosservice call /semantic/save_map
```

### 2. 核查导出的 `m3_semantic_map.json` 质量与去重状态
```bash
cd /home/fxq/bgi_slam_ws
python3 -c "
import json
with open('src/FAST_LIO/PCD/semantic/m3_semantic_map.json') as f:
    d = json.load(f)
print('Summary:', json.dumps(d['summary'], indent=2))
print('Timing:', json.dumps(d['timing_summary_ms'], indent=2))
print('Merge events:', d['merge_events'])
print('ID remap:', d['id_remap'])
"
```

### 3. 复现 M3.3 + M3.4 语义重定位评测、官方 Leica GT 校验与三组消融（约 30 s，纯 CPU）
```bash
cd /home/fxq/bgi_slam_ws
python3 scripts/eval_m3_reloc.py \
  --map-json src/FAST_LIO/PCD/semantic/m3_semantic_map.json \
  --trunk-pcd src/FAST_LIO/PCD/semantic/m3_semantic_trunks_only.pcd \
  --gt-tum datasets/gt_poses/gt_1018_00.tum \
  --out-dir datasets/1018_00_stereo_work/m3_reloc_eval
```
> 注：脚本会自动使用官方 [calib_chain.yaml](../third_party/BotanicGarden/calib/extrinsics/calib_chain.yaml) 中的 $T_{\text{bmi088}}^{\text{vlp16}} = T_{\text{bmi088}}^{\text{livox}} \cdot (T_{\text{vlp16}}^{\text{livox}})^{-1}$ 将轨迹与重定位结果转换到官方真值所在的 `VLP16` 坐标系下计算 Umeyama ATE、20 m RPE 及外部 Leica GT 回环误差。

查看生成的定量消融 CSV 与诊断图：
```bash
column -s, -t datasets/1018_00_stereo_work/m3_reloc_eval/m3_ablation_table.csv
eog docs/assets/m3/m3_loop_revisit_reloc.png docs/assets/m3/m3_ablation_charts.png
```

### 4. 查看 M3.1 导出的全局语义点云（可选）
```bash
pcl_viewer src/FAST_LIO/PCD/semantic/m3_semantic_full_map.pcd
```

---

## 四、关键可调参数速查

### 1. M3.2 全局短程去重参数（`TrunkGeomConfig`，位于 `trunk_geometry.py`）
| 参数 | 默认值 | 含义与作用 |
| :--- | :---: | :--- |
| `dedup_max_travel_gap_m` | `25.0 m` | 同趟短程去重的最大行程差（超过此值视为潜在长程回环重访，禁止欧氏硬合并） |
| `dedup_max_time_gap_s` | `35.0 s` | 同趟短程去重的最大时间差护栏 |
| `dedup_max_xy_m` / `dedup_radius_scale` | `0.55 m` / `1.25` | 自适应水平合并门限 $\max(0.55,\ 1.25(r_1+r_2))$，兼顾细树与 500 mm+ 粗树 |
| `dedup_max_dz_m` | `0.35 m` | DBH 高差门限（与回环 Z 漂移 `1.3–1.9 m` 形成双重隔离） |
| `dedup_max_angle_deg` / `dedup_max_diam_rel_diff` | `30.0°` / `0.45` | PCA 轴与胸径语义兼容性校验 |

### 2. M3.3 语义三角重定位参数（`RelocConfig`，位于 `semantic_reloc.py`）
| 参数 | 默认值 | 含义与作用 |
| :--- | :---: | :--- |
| `min_edge_m` / `max_edge_m` | `1.0 m` / `22.0 m` | 建索引与查询的合法树间边长区间 |
| `min_triangle_alt_m` | `0.55 m` | 最小三角形垂高（过滤共线退化三树条带） |
| `edge_tol_abs_m` / `edge_tol_rel` | `0.32 m` / `0.04` | 边长检索容差 $\max(0.32,\ 0.04\,l)$ |
| `diam_tol_abs_mm` / `diam_tol_rel` | `65.0 mm` / `0.32` | 顶点胸径语义匹配容差 |
| `pca_pair_tol_deg` / `pca_edge_tol_deg` / `pca_rot_tol_deg` | `14°` / `14°` / `15°` | 三级 3D PCA 主轴不变性与有向旋转一致性容差 |
| `min_inliers` / `min_inliers_large_submap` | `3` / `4` | 极小子图（$\le 4$ 树）需 $\ge 3$ 内点，多树子图（$\ge 5$ 树）需 $\ge 4$ 一致性内点 |
| `max_query_tris` / `svd_pca_weight` | `45` / `0.8` | 优态三角形数量上限（保证 `< 10 ms` 实时性）与耦合 PCA-SVD 权重 |

---

## 五、后续计划（M4 阶段预告）

M3 已将语义地标地图持久化与 6-DoF 全局语义重定位彻底打通，并实测验证了 `1018_00_VLIO` 首尾存在 `3.60–4.36 m` 纯里程计漂移以及可 100% 精确检出的 6 棵闭环树干。下一阶段 **M4（在线语义闭环与位姿图优化）** 将重点推进：
1. **构建关键帧-回环位姿图（Pose Graph Optimization, PGO）**：以 `m3_semantic_map.json` 中的 869 帧里程计相对位姿为顺序边，以 M3.3 语义重定位（+ 可选局部点云 ICP）检出的 `SE(3)` 约束为闭环边，执行全局位姿图优化；
2. **闭环后全局一致性建图反哺**：按优化后的全局关键帧位姿重新融合语义点云地图与首尾 6 对重访树干地标，彻底消除起点区域的 **~3.93 m 水平/高程漂移、双层地面重影与重复树干**，并在 RViz / 诊断图中定量对比闭环前后的轨迹闭合误差与建图一致性。
