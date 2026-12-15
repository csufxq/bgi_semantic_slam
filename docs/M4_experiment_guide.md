# M4 阶段实验操作与核查指南（语义闭环位姿图优化、官方真值 SOTA 对比与全局地图反哺）

> **分支**：`exp/botanic`  
> **依赖前置**：
> - M3 阶段实机产出的结构化语义地图 `src/FAST_LIO/PCD/semantic/m3_semantic_map.json` 及全局语义点云 `m3_semantic_{full_map,trunks_only}.pcd`（参见 [M3_experiment_guide.md](M3_experiment_guide.md)）；
> - BotanicGarden 官方 Leica RTC360 测绘级真值轨迹 `datasets/gt_poses/gt_1018_00.tum` 与官方外参链 `third_party/BotanicGarden/calib/extrinsics/calib_chain.yaml`。  
> **阶段目标（M4.1 – M4.4）**：将 M3 检出的 6-DoF 树干语义闭环约束接入稀疏 `SE(3)` 李代数位姿图优化后端（PGO），彻底消除 70° 窄视场 Livox Avia + 纯开环 FAST-LIO2 的 **3.82 m 累积漂移**，在官方 Leica 真值下完成与 BotanicGarden RA-L 2024 Table III 全部 7 个 SOTA 算法及 5 组系统级消融的严格定量对比，并把优化后的全局位姿反哺回树干地标与 3D 语义点云地图，消除双层地面与重影树干。

---

## 一、本阶段已完成的工作与核心技术方案

### 1. M4.1：无未来泄露的流式语义回环建边（`detect_semantic_loop_edges`）
* 位于 [pose_graph_opt.py](../src/FAST_LIO/scripts/pose_graph_opt.py)：按时间顺序遍历局部滑窗子图（`window_travel_m = 15.0 m`、`stride_kf = 5`），仅检索行程早于当前 `30 m` 以上的历史树干地标库（严格遵守在线 SLAM 因果协议）。
* 调用 M3.3 `SemanticTreeRelocalizer` 解算当前重访锚点帧相对历史先验地图的 6-DoF 位姿 $\hat{T}_{\text{map}}^{j}$，选取共同观测匹配树干最密集的历史关键帧 $i$，构造关键帧间 6-DoF 闭环相对位姿边：
  $$Z_{i,j}^{\text{loop}} = \left(T_W^i\right)^{-1} \cdot \hat{T}_{\text{map}}^j$$
* 沿重访轨迹执行非极大值抑制（最小间隔 `min_edge_spacing_kf = 15` 帧），避免高度重叠窗口压过里程计先验，在 `1018_00` 全轨迹上为 `Ours C (Pos + D + PCA)` 选出 **7 条 0 误报高置信闭环边**；同时支持 `pos_only`、`pos_diam` 以及“语义初值 + 树干云 Trimmed ICP”对照建边。

### 2. M4.2：纯 NumPy/SciPy 稀疏 `SE(3)` 李代数位姿图优化器（`optimize_pose_graph_se3`）
* 位于 [pose_graph_opt.py](../src/FAST_LIO/scripts/pose_graph_opt.py)（零外部 C++ 编译依赖，有限差分校验解析雅可比最大误差仅 **`2.58 × 10⁻⁸`**）：
  * **流形更新与精确解析雅可比**：实现完整 `SO(3)` / `SE(3)` 指数与对数映射、`6×6` 伴随矩阵 $\operatorname{Ad}(T)$ 及逆右雅可比 $\mathcal{J}_r^{-1}(\mathbf{e})$，对每条边 $(i, j)$ 构造残差 $\mathbf{e}_{ij} = \log(Z_{ij}^{-1} T_i^{-1} T_j)^\vee \in \mathbb{R}^6$；
  * **联合目标函数**（869 个关键帧节点、868 条顺序里程计边 + 7 条带 Huber 鲁棒核的语义闭环边，锚定首帧 $T_0$）：
    $$\min_{\{T_k\}} \sum_{k=0}^{N-2} \left\| \mathbf{e}_{k,k+1} \right\|_{\Omega_{\text{odom}}}^2 + \sum_{(i,j)\in\mathcal{L}} \rho_{\text{Huber}}\!\left(\left\| \mathbf{e}_{i,j}^{\text{loop}} \right\|_{\Omega_{\text{loop}}}^2\right)$$
  * **物理噪声建模**：相邻里程计边标准差按步长与转角 $\sqrt{\max(\Delta s, 0.05) + 0.5\Delta\theta}$ 自适应缩放（针对 70° 窄视场 Livox Avia 适度放宽 Z 轴与航向角方差）；闭环边方差按匹配内点树干数 $1/\sqrt{n_{\text{inl}}/4}$ 自适应加权；
  * **求解器**：`scipy.sparse.linalg.spsolve` 稀疏 Levenberg-Marquardt，15 轮迭代将目标代价从 `1188.39` 降至 `4.59`，闭环残差中位数从 `3.636 m / 8.01°` 收敛至 **`0.33 cm / 0.03°`**（全图 869 节点仅耗时 `~2.1–3.3 s`）。

### 3. M4.3：全局一致语义地标融合与时序感知点云地图反哺（Mapping Feedback）
* **地标闭环合并（`rebuild_global_landmarks_after_pgo`）**：利用优化后的全局关键帧位姿 $T_k^*$，将 `m3_semantic_map.json` 中 1,459 条机体系局部观测（`p0_dbh_imu`, `v_imu`）重新投回世界系，正式将首尾 6 对重访树干（`70→1, 71→2, 75→3, 74→4, 76→5, 77→6`）合二为一，从 48 棵精简为 **42 棵全局唯一物理树干地标**。
* **时序感知分段刚性点云形变（`deform_point_cloud_by_keyframes`）**：
  * 对树干点云（及紧邻树干的点）：按 3D 空间匹配最近的原始地标（起点与终点重访树在优化前空间相距 `~3.9 m`，可 100% 无混淆分离），施加对应地标观测关键帧的刚体校正增量 $\Delta T_{k} = T_k^*(T_k^{\text{raw}})^{-1}$；
  * 对背景地面与植被点云：按传感器高程加权距离（`z_scale = 5.5`）关联观测关键帧，确保重访区纵深 8–12 m 前向观测到的下层地面不会误归到早期关键帧；
  * 同步导出闭环后全局语义点云 `m4_optimized_full_map.pcd` 与纯树干点云 `m4_optimized_trunks_only.pcd`。

### 4. M4.4：官方 Leica 真值全套 SOTA 跨算法与系统消融评测
* 在 [run_m4_pgo_and_eval.py](../scripts/run_m4_pgo_and_eval.py) 中统一经由官方外参 $T_{\text{bmi088}}^{\text{vlp16}}$ 将所有轨迹对齐到 Leica GT 所在的 `VLP16` 坐标系，计算 Umeyama 3D/XY/Z ATE RMSE、起点对齐终点漂移与官方 20 m 段长 RPE (%)：
  * 对比 **5 组系统级消融**：纯 FAST-LIO2、Pos-Only + L2 PGO、Pos-Only + Huber PGO、Pos+D + Huber PGO、**Ours M4 (`Pos+D+PCA` + Huber PGO)** 以及 Ours M4 + 树干云 ICP 边；
  * 同表对比 **BotanicGarden IEEE RA-L 2024 Table III（序列 `1018-00`）全部 7 个 SOTA 算法**；
  * 自动输出 JSON/CSV 数据表与 3 张论文级高清对比图。

---

## 二、产物清单与存储位置

### 1. 纳入 Git 管理的核心代码、文档与素材（`exp/botanic` 分支）

| 文件路径 | 作用说明 |
| :--- | :--- |
| `src/FAST_LIO/scripts/pose_graph_opt.py` | **M4 核心库**：`SE(3)` 李代数群工具、稀疏 LM+Huber 位姿图优化器、流式语义闭环建边、地标闭环合并与时序感知点云形变 |
| `src/FAST_LIO/scripts/semantic_trunk_node.py` | **M4.5 在线升级**：接入独立后台闭环/PGO 线程、`/semantic/raw_path` & `/semantic/opt_path` & `/semantic/loop_markers` 实时刷新、`/semantic/optimize_map` 服务及退出自动保存优化地图 |
| `src/FAST_LIO/launch/mapping_botanic_semantic.launch` | **M4.5 启动参数**：新增 `enable_loop_closure:=true`、`loop_check_interval_m:=2.5`、`loop_min_travel_gap_m:=30.0` |
| `src/FAST_LIO/rviz_cfg/botanic_semantic.rviz` | **M4.5 可视化预配置**：新增红/绿双轨迹对比与青色闭环连线/横幅显示图层 |
| `scripts/run_m4_pgo_and_eval.py` | **M4 离线评测脚本**：5 组系统级消融、官方 Leica GT 与 RA-L'24 Table III 对比、地图反哺重建及 3 张高清图生成 |
| `docs/M4_experiment_guide.md` | 本文档（M4 实验操作、复现命令、点云查看与后续拓展指南） |
| `docs/M4_experiment_results.md` | M4 实验结果展示与全项目总结报告（含官方真值 SOTA 排名表、消融表、建图反哺量化表与 3 张高清图） |
| `docs/assets/m4/m4_trajectory_vs_leica_gt.png` | BEV 俯视轨迹 + Z 轴高程漂移对比官方 Leica GT（229 KB） |
| `docs/assets/m4/m4_ape_and_sota_comparison.png` | 全轨迹逐帧 APE 误差曲线 + BotanicGarden Table III 跨算法柱状图（230 KB） |
| `docs/assets/m4/m4_map_feedback_before_after.png` | 起点重访区四联建图反哺对比：俯视重影树合二为一 + 侧视双层地面拉平（770 KB） |

### 2. 本地优化地图与评测产物（已由 `.gitignore` 忽略，不入 Git）

| 路径 | 内容说明 |
| :--- | :--- |
| `src/FAST_LIO/PCD/semantic/m4_optimized_trajectory.tum` | M4 PGO 优化后的 869 帧标准 TUM 轨迹（`camera_init` 系） |
| `src/FAST_LIO/PCD/semantic/m4_optimized_landmarks.{json,csv}` | 闭环合并后的 **42 棵全局唯一物理树干地标**（含 6 对合并审计与闭环前后残差） |
| `src/FAST_LIO/PCD/semantic/m4_optimized_full_map.pcd` | 消除双层地面与重影后的 422k 点全局融合语义点云 |
| `src/FAST_LIO/PCD/semantic/m4_optimized_trunks_only.pcd` | 6 棵重访重影树干合二为一后的 87k 点纯树干语义点云 |
| `datasets/1018_00_stereo_work/m4_pgo_eval/m4_pgo_results.json` | 全部 5 组消融、PGO 收敛指标、选定闭环边及建图一致性原始 JSON |
| `datasets/1018_00_stereo_work/m4_pgo_eval/m4_sota_comparison.csv` | 可直接导入论文制表的 `1018-00` 跨算法 SOTA 对比 CSV |

---

## 三、复现与核查操作步骤

### 1. 一键复现 M4 语义闭环 PGO、官方 Leica 真值评测与地图反哺（纯 CPU，约 80 s）
```bash
cd /home/fxq/bgi_slam_ws
python3 scripts/run_m4_pgo_and_eval.py \
  --map-json src/FAST_LIO/PCD/semantic/m3_semantic_map.json \
  --full-pcd src/FAST_LIO/PCD/semantic/m3_semantic_full_map.pcd \
  --trunk-pcd src/FAST_LIO/PCD/semantic/m3_semantic_trunks_only.pcd \
  --gt-tum datasets/gt_poses/gt_1018_00.tum \
  --save-pcd-dir src/FAST_LIO/PCD/semantic \
  --out-dir datasets/1018_00_stereo_work/m4_pgo_eval
```

### 2. 查看优化前后的 3D 语义点云对比（直观观察重影树干与双层地面消除）
对比闭环前（M3）与闭环后（M4）的全局语义地图或纯树干点云：
```bash
# 闭环前（起点存在双层地面与 6 棵重影树）
pcl_viewer src/FAST_LIO/PCD/semantic/m3_semantic_full_map.pcd

# 闭环后（双层地面拉平、重影树干合二为一）
pcl_viewer src/FAST_LIO/PCD/semantic/m4_optimized_full_map.pcd
pcl_viewer src/FAST_LIO/PCD/semantic/m4_optimized_trunks_only.pcd
```

### 3. 查看生成的论文级对比表与 3 张诊断图
```bash
column -s, -t datasets/1018_00_stereo_work/m4_pgo_eval/m4_sota_comparison.csv
eog docs/assets/m4/m4_trajectory_vs_leica_gt.png \
    docs/assets/m4/m4_ape_and_sota_comparison.png \
    docs/assets/m4/m4_map_feedback_before_after.png
```

### 4. 校验 `SE(3)` 李代数与解析雅可比单元测试（可选）
```bash
cd /home/fxq/bgi_slam_ws
python3 -c "
import sys, numpy as np
sys.path.insert(0, 'src/FAST_LIO/scripts')
from pose_graph_opt import se3_exp, se3_log, se3_inv, se3_adjoint, se3_right_jac_inv
rng = np.random.default_rng(7)
Ti, Tj = se3_exp(rng.uniform(-0.5,0.5,6)), se3_exp(rng.uniform(-0.5,0.5,6))
Zij = se3_inv(Ti) @ Tj @ se3_exp(rng.uniform(-0.05,0.05,6))
e0 = se3_log(se3_inv(Zij) @ se3_inv(Ti) @ Tj)
Jr = se3_right_jac_inv(e0)
Ji, Jj = -Jr @ se3_adjoint(se3_inv(se3_inv(Ti) @ Tj)), Jr
eps = 1e-7
Ji_n = np.column_stack([(se3_log(se3_inv(Zij) @ se3_inv(Ti @ se3_exp(np.eye(6)[k]*eps)) @ Tj) - e0)/eps for k in range(6)])
Jj_n = np.column_stack([(se3_log(se3_inv(Zij) @ se3_inv(Ti) @ (Tj @ se3_exp(np.eye(6)[k]*eps))) - e0)/eps for k in range(6)])
print('Max Jacobian diff:', np.max(np.abs(Ji - Ji_n)), np.max(np.abs(Jj - Jj_n)))
"
```

---

## 四、核心可调参数速查（`PGOConfig`，位于 `pose_graph_opt.py`）

| 参数 | 默认值 | 含义与调优说明 |
| :--- | :---: | :--- |
| `odom_sigma_xy_m` / `odom_sigma_z_m` | `0.025 m` / `0.038 m` | 单位行程平方根下的里程计水平/高程标准差（Z 轴略宽以匹配 70° Livox Avia 垂向漂移特性） |
| `odom_sigma_rp_deg` / `odom_sigma_yaw_deg` | `0.28°` / `0.45°` | 单位步长里程计姿态角标准差 |
| `loop_sigma_xy_m` / `loop_sigma_z_m` / `loop_sigma_rot_deg` | `0.075 m` / `0.075 m` / `0.85°` | 4 内点树干基准下的语义闭环边标准差（随 $\sqrt{n_{\text{inl}}/4}$ 自动收紧） |
| `use_huber` / `huber_delta` | `True` / `3.0` | 闭环边 Huber 鲁棒核开关与马氏距离门限 |
| `min_edge_spacing_kf` | `15` 帧 | 闭环边沿轨迹的 NMS 最小间距（防止密集重复边过度压制里程计平滑性） |

---

## 五、M4.5 在线实时语义闭环与 RViz 实机操作（已集成）

M4.5 已将 `semantic_reloc.py` + `pose_graph_opt.py` 直接集成至实时 ROS1 节点 [semantic_trunk_node.py](../src/FAST_LIO/scripts/semantic_trunk_node.py)，实现**“一键运行、边建图边自动语义闭环与无重影刷新”**：

### 1. 在线后台闭环机制（零阻塞前端）
* **独立低优先级线程 `loop_closure_loop`**：每累计行驶 `2.5 m`（且总行程 `> 35 m`）从最近 `22 m` 尾部关键帧构建完整 `15 m` 局部子图，以 `Ours C (Pos + D + PCA)` 检索早于当前 `30 m` 以上的历史树干库；
* **零误触发双重护栏**：要求自动在线触发至少命中 **$\ge 4$ 棵共视树干内点**，且隐含漂移不超过物理里程计合理上界 $\max(6.5\text{ m},\ 0.12\Delta s)$（全轨迹流式回放 0 次中段误触发）；
* **即时 RViz 刷新与平滑衔接**：闭环 PGO 收敛后立刻刷新 `/semantic/opt_path`（绿线）、`/semantic/loop_markers`（青色连线与节点球）、`/semantic/bg_map` & `/semantic/matched_map`（消除双层地面后的无重影点云）与 `/semantic/trunk_markers`（闭环合并树干自动高亮为青绿色 `[LC]`），后续新到达的帧自动叠加尾端刚体校正 $T_{\text{tail}} = T_{\text{opt},N-1}(T_{\text{raw},N-1})^{-1}$ 保持流畅。

### 2. 一键启动在线实时语义闭环 SLAM + RViz 演示
```bash
# 终端 1：一键拉起 FAST-LIO2 + 在线树干分割/几何/自动语义闭环 PGO + RViz
cd /home/fxq/bgi_slam_ws
source /opt/ros/noetic/setup.bash && source devel/setup.bash
roslaunch fast_lio mapping_botanic_semantic.launch

# 终端 2：播放全段 RGB-D bag（绕回起点时可在 RViz 实时观察红/绿轨迹拉合、青色闭环线与点云/树干重影瞬间消除）
cd /home/fxq/bgi_slam_ws
source /opt/ros/noetic/setup.bash
rosbag play datasets/1018_00_VLIO_rgbd.bag -s 15
```
* **手动触发全图优化 / 保存**：运行中可随时调用 `rosservice call /semantic/optimize_map` 或 `rosservice call /semantic/save_map`；按 `Ctrl+C` 退出时自动同步保存原始 M3 文件与优化后的 `*_opt_trajectory.tum`、`*_opt_landmarks.json`、`*_opt_full_map.pcd`、`*_opt_trunks_only.pcd`。
