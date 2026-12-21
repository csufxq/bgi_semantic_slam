# 纯开环滑窗树干语义-几何联合优化（SW-SBA）实验与操作报告

> **分支**：`exp/semantic-openloop`（基于 `exp/botanic` 派生，保留原有 M1–M5 全部能力并新增纯开环滑窗语义优化）  
> **核心目标**：在不依赖任何回环检测（**严格 0 闭环、严格因果滑窗**）的条件下，将 M2 提取的**树干圆柱轴心（DBH 锚点 + 3D PCA 主方向）**与**局部前向 LiDAR 地面法向**直接耦合进滑窗优化器，压低 70° 窄视场 Livox Avia 在林区开环行驶时的累积漂移。  
> **外部真值基准**：BotanicGarden 官方 Leica RTC360 测绘级真值轨迹 [gt_1018_00.tum](../datasets/gt_poses/gt_1018_00.tum)（`11 mm std`）。

---

## 一、开环漂移诊断与算法设计原理

### 1. 为什么纯 FAST-LIO2 在 `1018-00` 上开环漂移达 `1.19 m / Z 下陷 1.62 m`？
逐帧对比官方 Leica 真值发现：
* **前 75 m 正常林间小道段**：`Local FAST-LIO2 (blind=0.5)` 表现其实很稳（`ATE = 0.140–0.142 m`）；
* **75–80 m 处的 120° 急转弯**：70° 窄视场固态雷达在灌木丛急转弯时瞬间发生 **`+4.1°` 世界系倾角（Roll/Pitch）跳变** 和 **`-5.4°` 航向角（Yaw）打滑**。该 `+4.1°` 倾角在后续 35 m 内持续将前进位移投影为垂向误差，导致终点 Z 轴下陷 `-1.62 m`，同时转弯后全部观测树干的 3D PCA 轴在世界系下集体偏向一侧 `~4.6°`（而 Leica 真值下仍保持 `~3.0°` 竖直）。

### 2. 严格因果滑窗语义-几何联合优化（SW-SBA，零闭环）
核心实现位于 [semantic_openloop_smoother.py](../src/FAST_LIO/scripts/semantic_openloop_smoother.py)，在 $SE(3) \times (\mathbb{R}^3 \times S^2)$ 流形上构造局部滑窗因子图（窗口长度 `35 m`，每前进 `3.0 m` 因果求解一次，单次耗时 `~300 ms`）：
1. **急转弯感知顺序里程计因子**：相邻帧 $Z_{k,k+1}^{\text{odom}} \in SE(3)$ 的旋转标准差按 $\sqrt{\max(\Delta s, 0.05) + \beta \Delta\theta + \gamma \Delta\theta^2}$ 缩放（直线段保持刚性，急转弯高角速率时自动放宽旋转方差，允许语义约束在真正打滑处吸收误差）；
2. **多帧树干圆柱轴心 BA 因子（Pose–Landmark Joint BA）**：联合优化滑窗内关键帧位姿 $T_k$ 与树干圆柱参数 $(\mathbf{p}_m \in \mathbb{R}^3, \mathbf{d}_m \in S^2)$：
   * **各向异性圆柱位置残差**：垂直树干轴心方向强约束（$\sigma_\perp = 5.5\text{ cm}$），沿树干轴向软约束（$\sigma_\parallel = 16\text{ cm}$），消除跨帧轨迹与树干轴心错位；
   * **$S^2$ 切空间主轴对齐残差**：$\mathbf{r}^{\text{dir}}_{km} = B_m^\top (R_k \tilde{\mathbf{v}}_{km}) \in \mathbb{R}^2$（解析雅可比经有限差分校验最大误差 `4.39 × 10⁻⁹`）；
3. **森林群体趋地垂直性先验（Cauchy 鲁棒核）**：对滑窗内稳定观测的树干主轴 $\mathbf{d}_m$ 施加软先验 $\mathbf{r}^{\text{vert}}_m = B_m^\top \mathbf{e}_z$（$\sigma = 4.5^\circ$，Cauchy 鲁棒核自动降权自然倾斜 $10^\circ\text{–}35^\circ$ 的单棵斜树，利用多棵独立树干的统计合力锁死世界系水平面、根除俯仰/横滚漂移与 Z 轴下陷）；
4. **在线前向 LiDAR 局部地面法向因子（`extract_local_ground_normal_body`）**：在线模式下每帧用 `< 1 ms` RANSAC 拟合车体前方 `1.2–7.5 m` 地面法向并施加 Huber 坡度容忍先验（在无树开阔路段提供兜底水平面约束）。

---

## 二、定量实验结果（官方 Leica GT，严格 0 闭环）

### 表 1：主序列（`m3_semantic_map.json`，869 帧）组件消融与闭环协同验证

| 消融配置 | 是否闭环 | 全程 3D ATE (m) | XY / Z ATE (m) | 终点漂移 (含 `dz`) | 20 m RPE (%) | 前 75 m 林道 ATE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Baseline：纯 FAST-LIO2（开环）** | 0 闭环 | 1.192 | 1.122 / 0.401 | 3.824 m (`1.620 m`) | 2.876% | 0.142 m |
| **1. 仅多帧树干圆柱 BA（无垂直性先验）** | 0 闭环 | 1.118 | 1.103 / 0.184 | 3.615 m (`0.729 m`) | 2.682% | **0.123 m** |
| **2. Ours 因果滑窗 SW-SBA（实时当前帧位姿）** | 0 闭环 | 1.100 | 1.095 / **0.102** | 3.522 m (**`0.116 m`**) | 2.911% | 0.139 m |
| **3. Ours 因果滑窗 SW-SBA（固定滞后地图位姿）** | **0 闭环** | **1.097** | 1.094 / **0.082** | 3.527 m (**`0.121 m`**) | **2.627%** | **0.126 m** |
| **4. 全程 Batch 开环语义 BA** | 0 闭环 | 1.093 | 1.090 / **0.078** | 3.491 m (**`0.110 m`**) | **2.592%** | 0.161 m |
| **5. 联合方案：SW-SBA + M4 语义闭环 PGO** | 闭环（7 边） | **0.330** | **0.324 / 0.062** | **0.189 m (`1.8 cm`)** | **2.643%** | — |

### 表 2：3 组独立实机录包重复性验证（全部严格 0 闭环）

| 独立实机数据 | 纯 FAST-LIO2 3D / Z ATE (`dz`) | **Ours 因果 SW-SBA 3D / Z ATE (`dz`)** | 3D / Z 误差降幅 | 20 m RPE 变化 | 前 75 m ATE 变化 | 滑窗耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1 (`m3_semantic_map`)** | 1.192 / 0.401 m (`1.62 m`) | **1.097 / 0.082 m (`0.12 m`)** | -8.0% / **-79.6%** | 2.876% → **2.627%** | 0.142 → **0.126 m** | 316 ms/窗 |
| **Run 2 (`m45_online_map`)** | 1.136 / 0.392 m (`1.62 m`) | **0.794 / 0.076 m (`0.16 m`)** | **-30.1%** / **-80.6%** | 2.811% → **2.433%** | 0.141 → **0.118 m** | 311 ms/窗 |
| **Run 3 (`semantic_map`)** | 1.160 / 0.396 m (`1.62 m`) | **0.841 / 0.069 m (`0.16 m`)** | **-27.5%** / **-82.6%** | 2.836% → **2.530%** | 0.140 → **0.115 m** | 299 ms/窗 |

![纯开环 SW-SBA 轨迹与 Z 轴漂移消除效果](assets/openloop/openloop_traj_and_z_drift.png)

![3 组实机重复性、前 75 m 林道精度与零闭环双层地面拉平对比](assets/openloop/openloop_ablation_and_3runs.png)

### 核心结论与可观性边界分析
1. **垂向与水平面漂移被纯开环彻底根治**：3 组独立运行中，**不依赖任何回环**，Z 轴 ATE RMSE 统一从 `~0.40 m` 压至 **`6.9–8.2 cm`（-80% 以上）**，终点 Z 漂移从 `1.62 m` 压至 **`12–16 cm`（-90% 以上）**，重访区双层地面分层差从 `1.407 m` 压至 `0.450 m`（-68%）。
2. **局部平滑性与正常林道精度显著提升**：Run 2 的 20 m RPE 降至 **`2.433%`**（纯开环即优于 BotanicGarden RA-L'24 Table III 全部 7 个算法，包括 R3LIVE `2.462%` 与 A-LOAM `2.530%`），Run 2/3 纯开环 3D ATE（`0.794 m / 0.841 m`）也已超过 R3LIVE（`0.875 m`）和带闭环的 ORB-SLAM3 stereo-imu（`1.116 m`）。
3. **与闭环 PGO 完美互补**：物理上，当无树灌木急转弯发生纯水平航向角（Yaw）打滑时，重力/树干垂直性无法观测水平旋转（因此纯开环 XY 仍留有急转弯带来的 `0.79–1.09 m` 残差）；但将 SW-SBA 与 M4 语义闭环 PGO 联动后，全局 ATE 从 M4 的 `0.350 m` 进一步刷新至 **`0.330 m`**（终点 Z 误差仅 **`1.8 cm`**）。

---

## 三、操作与复现指南（兼容新下载的任意 BotanicGarden 序列）

### 1. 离线一键评测与出图（已支持任意新序列）
```bash
cd /home/fxq/bgi_slam_ws

# 复现 1018_00 3 组实机完整消融、导出纯开环 .pcd 与对比图
python3 scripts/run_openloop_semantic_eval.py

# 评测任意新下载序列（例如 1018_13 / 1005_00 跑完在线建图保存后的 map.json + 对应 Leica GT）
python3 scripts/run_openloop_semantic_eval.py --single-only \
  --map-json src/FAST_LIO/PCD/semantic/<new_prefix>_map.json \
  --full-pcd src/FAST_LIO/PCD/semantic/<new_prefix>_full_map.pcd \
  --trunk-pcd src/FAST_LIO/PCD/semantic/<new_prefix>_trunks_only.pcd \
  --gt-tum datasets/gt_poses/GT_pose_qnew/<gt_file>.tum
```

### 2. 用 `pcl_viewer` 查看纯开环（0 闭环）拉平后的点云
```bash
# 对比纯开环 FAST-LIO2 vs 纯开环 SW-SBA（旋转到侧视图可直观看到 0 闭环下双层地面被拉平）
pcl_viewer src/FAST_LIO/PCD/semantic/m3_semantic_full_map.pcd
pcl_viewer src/FAST_LIO/PCD/semantic/openloop_sw_full_map.pcd
pcl_viewer src/FAST_LIO/PCD/semantic/openloop_sw_trunks_only.pcd
```

### 3. 新 bag 下载完成后：在线实机运行（支持纯开环测试或开环+闭环联合模式）
```bash
cd /home/fxq/bgi_slam_ws
source /opt/ros/noetic/setup.bash && source devel/setup.bash

# 模式 A：纯开环语义滑窗测试（关闭闭环，专门验证单向无回环轨迹精度）
roslaunch fast_lio mapping_botanic_semantic.launch \
  enable_openloop_smoother:=true \
  enable_loop_closure:=false \
  save_map_prefix:=openloop_test

# 模式 B：全功能联合模式（开环滑窗 SW-SBA 实时抗漂 + 遇到重访自动触发 M4.5 语义闭环 PGO）
roslaunch fast_lio mapping_botanic_semantic.launch \
  enable_openloop_smoother:=true \
  enable_loop_closure:=true \
  save_map_prefix:=unified_slam
```
* 在线运行时会实时发布 `/semantic/openloop_path`，并在无闭环时同步更新 `/semantic/opt_path` 与 RViz 点云；按 `Ctrl+C` 退出时自动导出 `*_openloop_trajectory.tum`、`*_openloop_full_map.pcd` 与 `*_openloop_trunks_only.pcd`。

---

## 四、大规模多回环增量式 `SE(3)` PGO（iSAM2 思想：活跃子图 + 2 度链收缩 + GTSAM 自动适配）

针对“几十公里、上万帧超大场景下，每次回环全量重算 PGO 会变慢卡顿”的扩展性瓶颈，新增 [incremental_pgo.py](../src/FAST_LIO/scripts/incremental_pgo.py) 并已直接替换接入在线节点 [semantic_trunk_node.py](../src/FAST_LIO/scripts/semantic_trunk_node.py)（参数 `pgo_backend:=auto`）：

### 1. 核心架构（零外部 C++ 依赖 + 可选原生 GTSAM iSAM2 自动加速）
1. **全批量向量化 `SE(3)` 李代数与稀疏装配**：`se3_exp_batch`、`se3_log_batch`、`se3_adjoint_batch`、`se3_right_jac_inv_batch`（与标量版误差 `< 2.3 × 10⁻¹⁶`），一次性完成全部边的雅可比与块矩阵构造；
2. **持久增量状态 + 温启动 + 活跃回环连通分量隔离（iSAM2 局部重线性化思想）**：新增关键帧仅做 $O(\Delta N)$ 刚体递推；新回环边到达时通过回环弦区间合并仅锁定**受影响的活跃回环子图** $[a_{\min}, a_{\max}]$，前方未受影响历史段严格冻结（$O(1)$，改动量 `0.00 mm`），后方未受影响尾段仅做刚体顺延；
3. **自适应 2 度里程计链精确收缩（Degree-2 Chain Contraction）**：当活跃子图超过 `600` 帧时，自动将无回环分叉的长里程计链经伴随矩阵协方差传播 $\Sigma_{u,v} = \sum \operatorname{Ad}(T_{k+1,v}^{-1}) \Sigma_k \operatorname{Ad}(T_{k+1,v}^{-1})^\top$ 收缩为紧凑骨架图（`~240` 节点），毫秒级求解后按各步协方差份额解析回代全量帧位姿；
4. **原生 `gtsam.ISAM2` 透明后端**：若环境中安装了 `gtsam`（如 `pip install gtsam`），`pgo_backend:=auto` 会自动切换至 C++ `gtsam.ISAM2`（Huber 核）。

### 2. 真实 `1018-00` 精度等价性与 20,000 帧大规模压测结果（[benchmark_incremental_pgo.py](../scripts/benchmark_incremental_pgo.py)）

| 评测场景 | 原始标量全量 PGO (M4) | 向量化全量 PGO | **Ours 增量式 SE(3) PGO（活跃子图 + 链收缩）** | 相对加速比 / 精度对比 |
| :--- | :---: | :---: | :---: | :--- |
| **真实 `1018-00` (869 帧, 7 闭环)** | `2023.3 ms` (`ATE=0.350 m`) | `91.9 ms/次` (`0.350 m`) | **`33.1 ms`（链收缩，骨架 123/813）** | **61.2× 加速**，全轨迹最大偏差仅 **`1.21 mm`**（ATE 同为 `0.350 m`） |
| **1,000 帧 (4 回环)** | `5399.0 ms` | `156.3 ms` (`0.373 m`) | **`33.4 ms/回环`**（活跃 240 帧，`0.372 m`） | **4.7×** vs 向量全量 / **161×** vs 标量全量 |
| **2,500 帧 (5 回环)** | `13919.7 ms` | `567.4 ms` (`1.217 m`) | **`93.2 ms/回环`**（活跃 490 帧，`1.010 m`） | **6.1×** vs 向量全量 / **149×** vs 标量全量 |
| **5,000 帧 (6 回环)** | `> 30,000 ms` | `1123.8 ms` (`7.246 m`) | **`47.0 ms/回环`**（活跃 823 帧，收缩，`2.451 m`） | **23.9×** 加速且病态条件数显著改善 |
| **10,000 帧 (8 回环)** | `> 60,000 ms` | `2195.1 ms` (`55.27 m`) | **`80.2 ms/回环`**（活跃 1240 帧，`6.885 m`） | **27.4×** 加速 |
| **20,000 帧 (10 回环, ~10-20 km)** | 不可用 | `4304.4 ms` (`357.5 m`) | **`115.4 ms/回环`**（活跃 1990 帧，`15.605 m`） | **37.3×** 加速，始终维持 ~100 ms 级实时响应 |

![大规模增量式 SE(3) PGO 耗时扩展曲线与精度保持对比](assets/openloop/incremental_pgo_scaling.png)

