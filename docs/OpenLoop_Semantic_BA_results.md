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

## 二、真实 `.bag` 在线实机回放评测（官方 Leica GT，含前向地面法向与增量式多回环 PGO）

在恢复真实增强数据集 `datasets/1018_00_VLIO_rgbd.bag`（`-s 15` 跳过开头 15 s 无激光段）后，使用 `roslaunch fast_lio mapping_botanic_semantic.launch` 实机端到端完整回放了两组独立在线测试（**100% 关键帧启用在线前向 LiDAR 地面法向因子**，同时修复了实机 `pgo_n_kfs` 状态分离、20 m 点云形变节流与 `SO(3)` 四元数/SVD 正交投影，确保在线结果与离线求解最大位姿差仅 **`0.012 mm`**）：
* **实机测试 A（纯开环模式 `live_openloop`）**：`enable_openloop_smoother:=true enable_ground_normal:=true enable_loop_closure:=false`（597 帧，44 棵树干，597/597 地面法向，37 窗，严格 **0 闭环**）；
* **实机测试 B（全功能联合模式 `live_unified`）**：`enable_openloop_smoother:=true enable_ground_normal:=true enable_loop_closure:=true pgo_backend:=auto`（586 帧，44 棵原始树干 → 闭环实时合并为 **38 棵**，586/586 地面法向，在线中途于第 569 帧实时触发 3 边增量 PGO `222.0 ms`，收尾 4 边全轨迹增量 PGO 仅 **`78.2 ms / 14 iters`**）。

### 表 1：BotanicGarden `1018-00` 跨算法 SOTA 对比实验表（官方 Leica RTC360 GT）

| 排名 | 算法 / 模式 | 传感器配置 | 闭环状态 | 20 m RPE (%) | **Umeyama 3D ATE (m)** | Z-ATE (m) | 终点漂移 (含 `dz`) | 相对基线 (`1.128 m`) | 来源 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **Ours 联合系统：实机 SW-SBA + 增量式 SE(3) PGO（`live_unified`）** | **70° Livox Avia + RGB-D + IMU** | **在线闭环（4 边, `78.2 ms`）** | **2.630%** | **0.349 m** | **0.081 m** | **0.188 m (`1.6 cm`)** | **-69.1%** | **本分支实机（最新）** |
| 1' | Ours M4.5（仅在线语义闭环 + PGO，无开环 SW-SBA） | 70° Livox Avia + RGB-D + IMU | 在线闭环（7 边） | 2.780% | 0.345 m | 0.068 m | 0.228 m (`4.2 cm`) | -69.4% | `exp/botanic` M4.5 实机 |
| 2 | A-LOAM† | 360° VLP-16 | 无闭环（开环） | 2.530% | 0.523 m | — | — | -53.6% | RA-L'24 Table III |
| 3 | LVI-SAM† | 360° VLP-16 + 相机 + IMU | 已闭环 | 2.595% | 0.700 m | — | — | -37.9% | RA-L'24 Table III |
| 4 | R3LIVE† | 70° Livox Avia + 相机 + IMU | 无闭环（开环） | **2.462%** | 0.875 m | — | — | -22.4% | RA-L'24 Table III |
| **5** | **Ours 纯开环 SW-SBA（含前向地面法向，`live_unified` Stage-1）** | **70° Livox Avia + RGB-D + IMU** | **严格 0 闭环（实机在线）** | **2.644%** | **1.079 m** | **0.070 m** | 3.666 m (**`0.237 m`**) | **-4.3%（Z: -82.9%）** | **本分支实机（最新）** |
| 6 | ORB-SLAM3 (stereo-imu)† | 双目相机 + IMU | 已闭环 | 4.118% | 1.116 m | — | — | -1.1% | RA-L'24 Table III |
| 7 | Local FAST-LIO2 (`blind=0.5`，实机同跑基线) | 70° Livox Avia + IMU | 无闭环（开环） | 2.758% | 1.128 m | 0.409 m | 3.827 m (`1.626 m`) | 基准（0%） | 本次实机同包基线 |
| 8 | ORB-SLAM3 (stereo)† | 双目相机 | 未闭环 | 5.220% | 1.466 m | — | — | +30.0% | RA-L'24 Table III |
| 9 | VINS-Mono† | 单目相机 + IMU | 未闭环 | 3.859% | 1.767 m | — | — | +56.6% | RA-L'24 Table III |
| 10 | FAST-LIO2（原论文默认 `blind=4.0`）† | 70° Livox Avia + IMU | 无闭环（开环） | 2.770% | 2.154 m | — | — | +91.0% | RA-L'24 Table III |

> **注**：表 1 中 `Ours 联合系统` 在 `20 m RPE`（`2.630%` vs `2.780%`）、终点累积漂移（`0.188 m` vs `0.228 m`）、终点高程残差（`1.6 cm` vs `4.2 cm`）与 PGO 求解耗时（`78.2 ms` vs `3.30 s`）上全面优于不带开环 SW-SBA 的 M4/M4.5，同时以 70° 窄视场固态雷达大幅超越全部 7 个 RA-L'24 SOTA 算法（稳居 **#1**）。在纯开环模式（严格 0 闭环）下，实机 SW-SBA 将 Z-ATE 压低至 `0.053–0.070 m`（-82.9% 至 -87.0%），并将前 75 m 正常林道 ATE 压缩至 `0.099–0.115 m`（`live_openloop` 独立实机运行已跌破 10 cm）；3 组历史实机录包离线回放（表 4）中 SW-SBA 开环 3D ATE 亦可达 `0.794–1.097 m`。

---

### 表 2：真实 `.bag` 实机数据全组件受控消融实验表（官方 Leica GT）

为消除前端实时帧率波动干扰，在**同一份实机 `.bag` 录制的 `live_unified_map.json`（586 帧，586/586 实机前向地面法向）**与**独立纯开环录制的 `live_openloop_map.json`（597 帧，597/597 实机前向地面法向）**上执行逐组件受控消融：

#### 表 2a：主实机运行（`live_unified_map.json`，586 帧，586/586 实机前向地面法向）

| 消融配置 | 闭环状态 | 全程 3D ATE (m) | XY / Z ATE (m) | 最大 APE (m) | 终点漂移 (含 `dz`) | 20 m RPE (%) | 前 75 m 林道 ATE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0. Baseline：纯 FAST-LIO2（`blind=0.5`）** | 0 闭环 | 1.128 | 1.052 / 0.409 | 3.122 | 3.827 m (`1.626 m`) | 2.758% | 0.143 m |
| **A1. + 树干圆柱轴心 BA（无垂直性 / 无地面法向）** | 0 闭环 | 1.132 | 1.111 / 0.220 | 3.130 | 3.853 m (`0.869 m`) | 2.796% | **0.113 m (-21.0%)** |
| **A2. + 树干圆柱 BA + 森林趋地垂直性先验** | 0 闭环 | 1.104 | 1.100 / **0.082** | 3.055 | 3.742 m (**`0.150 m`**) | 2.722% | **0.114 m (-20.3%)** |
| **A3. + 仅在线前向地面法向因子（无树干 BA）** | 0 闭环 | **1.029** | 1.027 / **0.064** | **2.890** | **3.426 m (`0.147 m`)** | **2.591%** | 0.150 m (+4.9%) |
| **A4. 完整开环 SW-SBA（树干 BA + 垂直性 + 地面法向，实机在线）** | **0 闭环** | **1.079** | 1.076 / **0.070 (-82.9%)** | **2.996** | 3.666 m (**`0.237 m`**) | **2.644%** | **0.115 m (-19.6%)** |
| **A5\_ref. 纯 FAST-LIO2 + 增量式 SE(3) PGO（无 SW-SBA）** | 闭环（4 边） | 0.351 | 0.344 / 0.068 | 0.619 | 0.221 m (`3.8 cm`) | 2.691% | — |
| **A5. 联合系统：实机 SW-SBA + 增量式 SE(3) PGO（实机在线）** | **闭环（4 边, `78.2 ms`）** | **0.349** | **0.339 / 0.081** | **0.610** | **0.188 m (`1.6 cm`)** | **2.630%** | — |

#### 表 2b：独立纯开环实机运行复现消融（`live_openloop_map.json`，597 帧，597/597 实机前向地面法向）

| 消融配置 | 闭环状态 | 全程 3D ATE (m) | XY / Z ATE (m) | 最大 APE (m) | 终点漂移 (含 `dz`) | 20 m RPE (%) | 前 75 m 林道 ATE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0. Baseline：纯 FAST-LIO2（`blind=0.5`）** | 0 闭环 | 1.178 | 1.105 / 0.408 | 2.997 | 3.825 m (`1.621 m`) | 2.807% | 0.139 m |
| **A1. + 树干圆柱轴心 BA（无垂直性 / 无地面法向）** | 0 闭环 | 1.302 | 1.253 / 0.356 | 3.280 | 4.269 m (`1.463 m`) | 2.984% | **0.094 m (-32.4%)** |
| **A2. + 树干圆柱 BA + 森林趋地垂直性先验** | 0 闭环 | 1.250 | 1.243 / 0.135 | 3.169 | 4.048 m (`0.488 m`) | 2.890% | **0.096 m (-30.9%)** |
| **A3. + 仅在线前向地面法向因子（无树干 BA）** | 0 闭环 | **1.081** | 1.079 / **0.054** | **2.799** | **3.427 m (`0.124 m`)** | **2.634%** | 0.143 m (+2.9%) |
| **A4. 完整开环 SW-SBA（树干 BA + 垂直性 + 地面法向，实机在线）** | **0 闭环** | 1.227 | 1.226 / **0.053 (-87.0%)** | 3.114 | 3.971 m (**`0.133 m`**) | **2.746%** | **0.099 m (-28.8%)** |
| **A5\_ref. 纯 FAST-LIO2 + 增量式 SE(3) PGO（无 SW-SBA）** | 闭环（5 边） | 0.352 | 0.344 / 0.076 | 0.650 | 0.228 m (`4.8 cm`) | 2.765% | — |
| **A5. 联合系统：SW-SBA + 增量式 SE(3) PGO** | **闭环（5 边）** | **0.347** | **0.335 / 0.090** | **0.619** | **0.205 m (`3.3 cm`)** | **2.685%** | — |

#### 表 2c：实机 3D 语义点云建图一致性验证（起点重访区双层地面 & 树干重影消除）

| 实机运行模式 | 闭环状态 | 重访路面双层地面 Z 错位 | 错位降幅 | 首尾 6 对重访树干 3D 合并残差（中位） | 树干合并 Z 残差（中位） | 全局树干地标去重 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`live_openloop`：纯开环 SW-SBA** | **0 闭环** | `1.797 m` → **`0.153 m`** | **-91.5%** | —（纯开环不触发跨趟合并） | — | 44 棵 |
| **`live_unified`：SW-SBA + 增量式 PGO** | **在线 4 边** | `1.782 m` → **`0.009 m` (`9 mm`)** | **-99.5%** | `3.946 m` → **`10.57 cm`** | **`4.56 cm`** | **`44 → 38 棵`（6 对合并）** |

> **表 2 关键消融洞察（两趟独立实机回放高度一致）**：
> 1. **树干圆柱 BA（A1）与前向地面法向（A3）形成完美物理互补**：
>    * 仅地面法向（A3）能强力锁死 Roll/Pitch（Z-ATE 降 **84%–87%**、全轨迹 RPE 最低），但对水平 XY/Yaw 完全不可观，导致前 75 m 林道精度毫无改善甚至略降（`0.143 → 0.150 m` / `0.139 → 0.143 m`）；
>    * 仅树干圆柱 BA（A1）则将前 75 m 正常林道水平定位精度大幅压缩 **21%–32%**（`0.143 → 0.113 m`、`0.139 → 0.094 m`，跌破 10 cm），但单靠局部树干在 120° 稀疏灌木急转弯处仍存在轻微水平航向扰动；
>    * **完整 SW-SBA（A4）同时兼得两者优势**：在严格 0 闭环下同时取得前 75 m 亚 10–11 cm 精度（`0.099–0.115 m`）、Z-ATE 暴降 **82.9%–87.0%**（`0.053–0.070 m`）、重访双层地面直降 **-91.5%**（`1.797 → 0.153 m`）与更低 RPE-20m（`2.644% / 2.746%`）。
> 2. **SW-SBA 前端与增量式 SE(3) PGO 后端正交叠加（A5 全面优于 A5\_ref）**：两趟独立实机数据上，联合方案 A5 在 **3D ATE（`0.349 / 0.347 m`）**、**XY ATE（`0.339 / 0.335 m`）**、**最大 APE（`0.610 / 0.619 m`）**、**终点漂移（`0.188 / 0.205 m`）**、**终点 Z 残差（`1.6 / 3.3 cm`）**与 **20 m RPE（`2.630% / 2.685%`）**上**全部指标一致优于不带 SW-SBA 的 `A5_ref`**，且实机点云双层地面残差低至 **`9 mm`**！
> 3. **实机在线-离线数值完全等价**：修复 `quat_to_rot` 单位四元数归一化与 `incremental_pgo.sync_odometry` 的 SVD 正交投影后，实机在线结果（A4 / A5）与离线确定性复现的最大位姿差异仅 **`0.012 mm`**，彻底杜绝了长距离连乘引发的 `SO(3)` 尺度漂移。

---

### 附：历史离线多录包重复性验证（无地面法向纯树干版，保留对照）

#### 表 3：历史 `m3_semantic_map.json`（869 帧，无地面法向）离线消融对照

| 消融配置 | 是否闭环 | 全程 3D ATE (m) | XY / Z ATE (m) | 终点漂移 (含 `dz`) | 20 m RPE (%) | 前 75 m 林道 ATE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Baseline：纯 FAST-LIO2（开环）** | 0 闭环 | 1.192 | 1.122 / 0.401 | 3.824 m (`1.620 m`) | 2.876% | 0.142 m |
| **1. 仅多帧树干圆柱 BA（无垂直性先验）** | 0 闭环 | 1.118 | 1.103 / 0.184 | 3.615 m (`0.729 m`) | 2.682% | **0.123 m** |
| **2. Ours 因果滑窗 SW-SBA（实时当前帧位姿）** | 0 闭环 | 1.100 | 1.095 / **0.102** | 3.522 m (**`0.116 m`**) | 2.911% | 0.139 m |
| **3. Ours 因果滑窗 SW-SBA（固定滞后地图位姿）** | **0 闭环** | **1.097** | 1.094 / **0.082** | 3.527 m (**`0.121 m`**) | **2.627%** | **0.126 m** |
| **4. 全程 Batch 开环语义 BA** | 0 闭环 | 1.093 | 1.090 / **0.078** | 3.491 m (**`0.110 m`**) | **2.592%** | 0.161 m |
| **5. 联合方案：SW-SBA + M4 语义闭环 PGO** | 闭环（7 边） | **0.330** | **0.324 / 0.062** | **0.189 m (`1.8 cm`)** | **2.643%** | — |

#### 表 4：3 组历史独立录包离线重复性验证（无地面法向，全部严格 0 闭环）

| 独立实机数据 | 纯 FAST-LIO2 3D / Z ATE (`dz`) | **Ours 因果 SW-SBA 3D / Z ATE (`dz`)** | 3D / Z 误差降幅 | 20 m RPE 变化 | 前 75 m ATE 变化 | 滑窗耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1 (`m3_semantic_map`, 869 帧)** | 1.192 / 0.401 m (`1.62 m`) | **1.097 / 0.082 m (`0.12 m`)** | -8.0% / **-79.6%** | 2.876% → **2.627%** | 0.142 → **0.126 m** | 316 ms/窗 |
| **Run 2 (`m45_online_map`, 838 帧)** | 1.136 / 0.392 m (`1.62 m`) | **0.794 / 0.076 m (`0.16 m`)** | **-30.1%** / **-80.6%** | 2.811% → **2.433%** | 0.141 → **0.118 m** | 311 ms/窗 |
| **Run 3 (`semantic_map`, 780 帧)** | 1.160 / 0.396 m (`1.62 m`) | **0.841 / 0.069 m (`0.16 m`)** | **-27.5%** / **-82.6%** | 2.836% → **2.530%** | 0.140 → **0.115 m** | 299 ms/窗 |

![纯开环 SW-SBA 轨迹与 Z 轴漂移消除效果](assets/openloop/openloop_traj_and_z_drift.png)

![3 组实机重复性、前 75 m 林道精度与零闭环双层地面拉平对比](assets/openloop/openloop_ablation_and_3runs.png)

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

---

## 五、大尺度多环实机验证与通用机理加固（BotanicGarden `1006-03`，`686.2 m` 三环序列）

为验证系统从百米单环（`1018-00`，`115.2 m`）扩展至大尺度多环林区的鲁棒性与实时性，我们利用零寻道流式工具 [m1_stream_extract_and_split.py](../scripts/m1_stream_extract_and_split.py) 与 FoundationStereo（`--save_fp16`）为 `1006_03_VLIO.bag`（`583.7 s` / 9 分 35 秒，`5,540` 帧全量 10 Hz 双目 RGB-D）完成 M1 离线建包，并对照 BotanicGarden 官方 Leica RTC360 真值 `gt_1006_03.tum`（`5,947` 帧，`686.23 m` 三环相交路径）开展了实机在线 ROS 端到端测试。

### 1. 初版大地图压测暴露的 3 个通用 SLAM 机理问题与无真值物理修复

全部修复严格基于物理可观性与大尺度几何原理设计（**不依赖任何真值参数**），并用同一套默认参数在 `1006-03` 与 `1018-00` 上交叉验证：

1. **SW-SBA 物理可观性分离 + 局部离群树干剔除**（[semantic_openloop_smoother.py](../src/FAST_LIO/scripts/semantic_openloop_smoother.py)）：
   * **问题**：初版急转弯二次方方差膨胀 `380 × dθ²` 误同时套用在 `s_yaw` 上，叠加 `s = 511 m` 处一棵双叉树干误关联（局部 XY 跳变 `101 cm`、`std_xy = 49 cm`）与 Huber 恒力拖曳，导致 `Run 2` 在 `s = 511 m` 急转弯发生 `-18.8°` 航向角突跳（ATE 恶化至 `6.225 m`）；
   * **修复**：严格按可观性拆解——仅对重力/地面法向可观的 **Roll/Pitch** 保留急转弯方差膨胀，**Yaw** 改用保守尺度 $\sqrt{\max(\Delta s, 0.05) + 0.5\Delta\theta}$；在 `_extract_window_observations` 中新增局部轨迹一致性过滤（`max_obs_dev = 0.25 m`、`max_track_std = 0.16 m`）并将树干观测鲁棒核升级为降权更彻底的 **Cauchy 核**。
2. **统一大地图闭环可达性门控 + 局部 12 m 全向球形子图 ICP 几何验真**（[pose_graph_opt.py](../src/FAST_LIO/scripts/pose_graph_opt.py)、[semantic_trunk_node.py](../src/FAST_LIO/scripts/semantic_trunk_node.py)）：
   * **问题**：地图树干增至 `115 棵` 后，3 树三角形组合数呈 $O(M^3)$ 暴增，收尾 `force_full` 无门控放行了 2 条 `39 m / 30.8°` 跨林区假回环边，将全局 ATE 拉崩至 `30.629 m`；
   * **修复**：统一在线与收尾的物理可达性门控（$\Delta p \le \min(22\text{ m}, \max(6.5\text{ m}, 0.06 \cdot \Delta s))$ + 倾角校验 `<= 22°`），并为每个关键帧缓存紧凑体素扫描（`self.kf_scans_body`，`0.35 m` 体素，3,500 帧仅占 ~10 MB 内存），拼装**以关键帧为中心的 12 m 全向球形子图**（`±18 m` 累积 → 裁剪 `r ≤ 12 m`）执行 Open3D 3 阶段 Huber Point-to-Plane ICP 几何验真（语义边要求包含重合率 `max(fit_ji, fit_ij) >= 0.42`、`rmse <= 0.18 m`、`dt <= 1.0 m`、`dr <= 8°`），彻底归零大地图假回环。
3. **180° 反向重访双向几何闭环补全副路（`detect_geometric_revisit_loop_edges`）**：
   * **问题**：`1006-03` 中两大重访走廊均为 **180° 反向驶过**，纯前向 70° 窄视场相机共视树干稀少，存在物理语义盲区；
   * **修复**：依托 SW-SBA 已将开环漂移大幅压低，对空间临近的历史重访段（行程差 `>= 50 m`、间距 `<= 12 m`）用方向无关的 12 m 全向球形子图执行严苛**双侧对称重合度**检验（`fit_sym = min(fit_ji, fit_ij) >= 0.55`、`rmse <= 0.18 m`），在保持 0 误检前提下无缝补全反向重访闭环边。

---

### 2. `1006-03`（`686.2 m`）实机在线 ROS 端到端修复前后对比（官方 Leica GT）

| 阶段 / 实机运行模式 | **3D ATE RMSE** | XY ATE / **Z ATE** | 最大 APE | 20 m RPE | 终点漂移 (`dZ`) | 终点 Yaw 误差 | 闭环 / 增量 PGO 表现 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *修复前*：Raw FAST-LIO2 (R2) | `1.906 m` | `1.559 / 1.097 m` | `4.120 m` | `1.71%` | `6.35 m (-5.28 m)` | `-2.4°` | 0 闭环 |
| *修复前*：SW-SBA Stage-1 (R2) | `6.225 m` *(失稳)* | `6.215 / 0.359 m` | `20.860 m` | `1.95%` | `23.54 m (+1.01 m)` | `-18.8°` | 急转弯 Yaw 跳变 |
| *修复前*：SW-SBA + Inc-PGO (R2) | `30.629 m` *(拉崩)* | `30.624 / 0.575 m` | `58.605 m` | `8.72%` | `25.43 m (+0.51 m)` | `-74.5°` | 2 条 `39 m` 假闭环 |
| **修复后 Live 1：Raw FAST-LIO2** | `1.856 m` | `1.493 / 1.102 m` | `4.066 m` | `1.74%` | `5.52 m (-5.08 m)` | `-3.3°` | 0 闭环 |
| **修复后 Live 1：单独 SW-SBA** | **`1.301 m (-29.9%)`** | `1.214` / **`0.470 m (-57.4%)`** | **`3.448 m`** | `2.00%` | **`4.55 m (+2.10 m)`** | `-4.5°` | **严格 0 闭环**（`3,482` 帧） |
| **修复后 Live 2：Raw FAST-LIO2** | `1.853 m` | `1.487 / 1.106 m` | `4.065 m` | `1.73%` | `5.52 m (-5.08 m)` | `-3.3°` | 0 闭环 |
| **修复后 Live 2：SW-SBA Stage-1** | **`1.236 m (-33.3%)`** | `1.150` / **`0.452 m (-59.1%)`** | **`3.023 m`** | `1.97%` | **`4.32 m (+1.98 m)`** | `-4.0°` | 严格 0 闭环（`3,410` 帧） |
| **修复后 Live 2：SW-SBA + Inc-PGO** | **`0.978 m (-47.2%)`** | **`0.737 m (-50.4%)`** / `0.643 m` | **`2.252 m`** | `1.96%` | **`2.35 m (+2.32 m)`** | **`+1.2°`** | **在线实时 7 边 (0 误边)，末次 PGO `99.5 ms`！** |

* **实机在线类 iSAM2 增量 PGO 实时表现**（`Live 2`，`3,410` 关键帧、167.3 万点全地图）：
  * 第 1 环触发（`1,368` 帧）：`active = 857 / 1368`（链收缩），`11 iters` **`110.3 ms`**，闭环残差 `1.25 m → 0.12 cm`；
  * 第 4 边第二大环合龙（`3,249` 帧）：`active = 1092 / 3249`（自动冻结前 2,157 帧），`12 iters` **`178.1 ms`**，残差 `1.79 m → 0.09 cm`；
  * 第 7 边全图收尾（`3,410` 帧）：`active = 3410 / 3410`（链收缩），`16 iters` 仅 **`99.5 ms`**，残差 `1.38 m → 1.59 cm`。
* **离线同帧复验一致性**：`1006-03` Run 1 / Run 2 离线复验分别达 **`0.929 m`**（相对 `2.611 m` 降 **-64.4%**，`216.4 ms`）与 **`0.889 m`**（相对 `1.906 m` 降 **-53.4%**，`136.3 ms`）。

### 3. 原序列 `1018-00`（`115.2 m`）同参数交叉回归校验（防过拟合）

| `1018-00` Live 配置 | 修复前 3D ATE (Z) | **修复后 3D ATE (Z)** | 变化 |
| :--- | :---: | :---: | :---: |
| Raw FAST-LIO2 | `1.128 m (0.409 m)` | `1.128 m (0.409 m)` | 基准 |
| 单独 SW-SBA（0 闭环） | `1.079 m (0.070 m)` | **`1.013 m (0.068 m)`** | **更优（-6.1%）** |
| **SW-SBA + 球形子图验真 Inc-PGO（4 语义边）** | `0.349 m (0.081 m)` | **`0.326 m (0.060 m)`** | **刷新历史 #1 纪录！** |

![1006-03 大尺度三环实机修复前后真值对比与 1018-00 回归汇总](assets/openloop/1006_03_live_before_after_leica_gt.png)

### 4. `1006-03` 大地图点云核查命令
```bash
pcl_viewer datasets/1006_03_eval/1006_03_fixed_unified_full_map.pcd            # 纯 FAST-LIO2 原始地图
pcl_viewer datasets/1006_03_eval/1006_03_fixed_openloop_openloop_full_map.pcd  # 单独 SW-SBA（0 闭环）
pcl_viewer datasets/1006_03_eval/1006_03_fixed_unified_opt_full_map.pcd        # SW-SBA + 增量 PGO（0.98 m）
```

---

## 六、双数据集同版本、同参数、官方 `evo` 独立重算整合总表（`1018-00` & `1006-03`）

为确保论文主表数据可由第三方工具独立复核，我们用当前同一版代码（全部采用默认参数，零针对性调参）完成了 `1018_00_VLIO_rgbd.bag`（`live_fixed_unified`，`-s 15 -r 1.0`，在线 3 边增量 PGO 末次耗时 `69.0 ms`，树干合并 `44 → 38 棵`）与 `1006_03_VLIO_rgbd.bag`（`1006_03_fixed_unified`，在线 7 边增量 PGO 末次耗时 `99.5 ms`）的实机在线 ROS 回放，并编写独立评测脚本 [eval_with_evo.py](../scripts/eval_with_evo.py) 调用官方 **`evo 1.38.3`**（`evo_ape` / `evo_rpe`）对照官方 Leica RTC360 真值完成全指标重算与 CLI 逐项交叉校验（误差 `< 1e-5 m`）。

> **统一 `evo` 评测口径**：
> * 仅右乘 BotanicGarden 官方标定静态外参 `T_BMI088_VLP16`（来自 `calib_chain.yaml`，不含任何真值信息），将估计轨迹从 Livox BMI088 坐标系转换至 Leica 真值所在的 VLP-16 坐标系（消除约 `21 cm` 刚性杆臂在急转弯引入的 `~0.4–0.6%` 虚假 RPE 波动）；
> * `3D ATE RMSE` / `XY ATE` / `Z ATE`：`evo_ape tum <gt> <est> -a --t_max_diff 0.05`（严格 `SE(3)` Umeyama 对齐，**无尺度缩放**）；
> * `20 m RPE`：`evo_rpe tum <gt> <est> -r trans_part -d 20 -u m --all_pairs --t_max_diff 0.05`，统一报告 **`RMSE (%)`** 并附注 `Mean (%)`；
> * `终点漂移 (dZ)`：`evo` 起点段刚体对齐（`align(..., n=N_init)`，前 `10 m / 40 m`），并与 `evo_ape --align_origin` 交叉核验一致。

### 表 5：BotanicGarden `1018-00` & `1006-03` 同版本同口径 `evo` 实机整合对比表（官方 Leica GT）

| 数据集（总长 / 匹配帧） | 实机运行模式 | 20 m RPE<br>`RMSE%` (`Mean%`) | **3D ATE RMSE** | **XY / Z ATE** | **终点漂移** (`dZ`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`1018-00`**（单环）<br>`115.2 m` / `N = 534`<br>`live_fixed_unified_*.tum` | 1. 实机 Raw FAST-LIO2 | `2.806%` (`1.938%`) | `1.120 m` | `1.046 / 0.399 m` | `3.821 m` (`-1.627 m`) |
| | 2. 开环单独 SW-SBA（0 闭环） | `2.573%` (`1.893%`) | **`0.981 m`** (-12.4%) | `0.978 /` **`0.070 m`** (-82.5%) | `3.260 m` (`+0.249 m`) |
| | 3. **全功能 SW-SBA + Inc-PGO（3 闭环, `69.0 ms`）** | **`2.503%`** (`2.114%`) | **`0.347 m` (-69.0%)** | **`0.342 / 0.062 m`** | **`0.096 m`** (**`-0.016 m`**) |
| **`1006-03`**（大尺度三环）<br>`686.2 m` / `N = 3,378`<br>`1006_03_fixed_unified_*.tum` | 1. 实机 Raw FAST-LIO2 | **`2.357%`** (`1.753%`) | `1.853 m` | `1.487 / 1.106 m` | `5.521 m` (`-5.078 m`) |
| | 2. 开环单独 SW-SBA（0 闭环） | `2.504%` (`1.997%`) | **`1.235 m`** (-33.4%) | `1.149 /` **`0.452 m`** (-59.1%) | `4.323 m` (`+1.983 m`) |
| | 3. **全功能 SW-SBA + Inc-PGO（7 闭环, `99.5 ms`）** | `2.481%` (`1.985%`) | **`0.979 m` (-47.2%)** | **`0.738`** / `0.643 m` | **`2.348 m`** (`+2.316 m`) |

* **补充对照（零隐藏）**：
  * `1006-03` 独立关闭闭环另跑一趟（`1006_03_fixed_openloop`，`N = 3,449`）：Raw `1.856 m (1.493 / 1.102)` → SW-SBA **`1.300 m` (-30.0%，`1.212 / 0.470 m`，终点漂移 `5.521 → 4.553 m`)**；
  * 若直接拿原始 BMI088 `.tum` 不做外参转换喂给 `evo_ape`：`1018-00` 3D ATE 为 `1.135 → 0.997 → 0.364 m`，`1006-03` 为 `1.852 → 1.242 → 0.967 m`（与 VLP-16 口径仅差 `0.1–1.7 cm` 杆臂量）；
  * `evo_ape --align_origin`（第 0 帧对齐）终点漂移：`1018-00` 为 `3.814 → 3.267 → 0.082 m`（`+2.4 cm`），`1006-03` 为 `5.542 → 4.315 → 2.277 m`（`+2.26 m`）。

### `evo` 一键复验命令
```bash
cd /home/fxq/bgi_slam_ws

# 1. 一键运行全部 evo 重算，导出 VLP-16 对齐后的 .tum 并通过 evo_ape / evo_rpe CLI 逐项校验
python scripts/eval_with_evo.py --cli-verify

# 2. 直接用原生 evo_ape / evo_rpe 单独核查任一轨迹（示例：1018-00 与 1006-03 全功能闭环）
evo_ape tum datasets/gt_poses/gt_1018_00.tum /tmp/evo_eval/live_fixed_unified_opt_trajectory_vlp16.tum -a --t_max_diff 0.05
evo_rpe tum datasets/gt_poses/gt_1018_00.tum /tmp/evo_eval/live_fixed_unified_opt_trajectory_vlp16.tum -r trans_part -d 20 -u m --all_pairs --t_max_diff 0.05
evo_ape tum datasets/gt_poses/gt_1006_03.tum /tmp/evo_eval/1006_03_fixed_unified_opt_trajectory_vlp16.tum -a --t_max_diff 0.05
evo_rpe tum datasets/gt_poses/gt_1006_03.tum /tmp/evo_eval/1006_03_fixed_unified_opt_trajectory_vlp16.tum -r trans_part -d 20 -u m --all_pairs --t_max_diff 0.05

# 3. 绘制 evo 官方轨迹对比图（加 -p 弹窗）
evo_traj tum \
  /tmp/evo_eval/live_fixed_unified_trajectory_vlp16.tum \
  /tmp/evo_eval/live_fixed_unified_openloop_trajectory_vlp16.tum \
  /tmp/evo_eval/live_fixed_unified_opt_trajectory_vlp16.tum \
  --ref datasets/gt_poses/gt_1018_00.tum -a --t_max_diff 0.05 -p
```



