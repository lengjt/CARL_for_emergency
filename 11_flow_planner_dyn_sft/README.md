# Stage 11: 动力学条件化 Flow Planner 与物理候选筛选闭环 (`11_flow_planner_dyn_sft`)

本阶段在不修改官方上游源码（`01_flow_planner/upstream`）和冻结专家数据（`07_expert_data_collection`）的前提下，实现了单通路分段 Zero-Init AdaLN 动力学条件化网络（`DynamicsFlowPlanner`）与轻量物理/几何候选筛选器（`PhysicsCandidateSelector`），并在跨附着零泄漏的 **96 物理组划分（Physical-Group Split）** 上完成了 `3 模型 × 2 推理模式` 受控对比。

## 模型与实验设置

| 模型 | `conditioning_mode` | 输入动力学通道 | `K=8` 筛选器是否读取 `peak_scale` |
|---|---|---|---|
| `m0_nodyn` | `none` | 无（全 0） | 否（严格防火墙隔离） |
| `m1_ego` | `ego` | 4 维实测自车状态 `[vx, vy, yaw_rate, steer]` | 否（严格防火墙隔离） |
| `m2_fulldyn` | `full_dyn` | 5 维 `[vx, vy, yaw_rate, steer, mf52_peak_scale]` | 是（按 $9.81 \times \text{scale} \times 0.90$ 检验合加速度包络） |

- **架构边界**：`dyn_action`（末层线性权重零初始化）仅注入 `FlowPlannerDecoder` 的自车轨迹分段分支（`ego_traj_conds` 与 `FinalLayer`），不污染 `routes_cond` 场景几何分支，保持官方 114 个 Token 与 338 个预训练权重完整严格加载。
- **上游多查询批处理修正说明**：官方 `NuPlanDataSample.repeat(2)` 使用 `repeat_interleave` 而 `VelocityModel.forward` 使用 `repeat`（上游 Issue #19）。在默认 `cfg_weight = 1.0` 下无条件分支权重恒为 `0`，推理采用数学等价的 `use_cfg=False`（单样本误差 `< 3e-5 m`），既避免了多查询离线批处理错位，也将单次 ODE 网络前向耗时减半。

## 复现命令

从仓库根目录运行：

```bash
PY=01_flow_planner/.venv/bin/python

# 1. 生成失控残片过滤清单、96 物理组无泄漏划分与 12 工况验证闭环清单
$PY 11_flow_planner_dyn_sft/scripts/prepare_data.py

# 2. 运行单元测试与 CUDA 冒烟检查
$PY -m pytest -q 11_flow_planner_dyn_sft/tests/test_stage11.py
$PY 11_flow_planner_dyn_sft/scripts/smoke_cuda.py

# 3. 正式训练 M0 / M1 / M2 (各 20 epochs) 并运行验证集与测试集离线评估
$PY 11_flow_planner_dyn_sft/scripts/train_all.py

# 4. 运行 {M0, M1, M2} x {K=1, K=8} 全过程 14.8s LQR + OCD 闭环对照评测
$PY 11_flow_planner_dyn_sft/scripts/run_cohort.py --workers 3

# 5. 生成训练曲线、闭环对比图表并校验仓库完整性哈希
$PY 11_flow_planner_dyn_sft/scripts/generate_plots_and_verify.py
```

## 关键输出索引

- 划分与过滤审计：`manifests/group_split_seed3402.json`、`manifests/spinout_filter_report.json`
- 离线评测结果：`reports/training_summaries.json`、`reports/offline_evaluation.json`
- 闭环评测结果：`reports/closed_loop_results.json`、`reports/closed_loop_table.csv`
- 图表与完整性校验：`reports/training_curves.png`、`reports/closed_loop_summary.png`、`reports/val_case_*_seed0.png`、`reports/integrity.json`
- 正式实验报告：[REPORT.md](REPORT.md)
