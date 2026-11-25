# SFT-NoDyn 全过程闭环评价与诊断

本阶段固定 official 与 SFT-NoDyn epoch 20 EMA，在 validation split 上完成 40 次配对模型 rollout。没有重训、条件注入或 LQR/OCD 调参。结论见 [REPORT.md](REPORT.md)，逐工况结果见 `reports/cohort_results.json` 与 `reports/rollout_table.csv`。

## 固定输入与预算

`config/case_manifest.json` 保存 12 个预选 episode、选择理由、专家合格解状态、场景/权重哈希和种子。case 00/01/02 是原三个代表工况；case 00/01/02/07 使用 seeds 0/1/2，其余只用 seed 0。总计 `12×2 + 4×2×2 = 40` 个模型 rollout。先完成两个 pilot，批量入口复用其原始结果，总数仍是 40。

`config/protocol.json` 固定几何、停车/绕行判据、候选规则和诊断标记。每次规划只抽一个候选，使用官方 `output[0,0]`，无重排；ODE midpoint 4 步、CFG weight=1。离线 16 候选探测是独立诊断，不参与本批次闭环选择。

## 全过程评价

- 车体采用 nuPlan Pacifica footprint（rear-axle 参考、长 5.176 m、宽 2.297 m、rear-to-center 1.461 m），与官方几何逐点验证。
- 地图可行驶区域直接读取官方 `is_in_layer(DRIVABLE_AREA)` 使用的矢量组合：road segments、intersections、generic drivable areas、car parks。此层没有公开 map-object 接口，所以使用冻结 nuPlan 的只读矢量层方法，并与公共点查询做 399 点交叉验证。
- 另行评价实验约定的三车道 corridor：三条初始车道及其后继 lane/connector，加上相连的完整 intersection。它可能排除同一 roadblock 中未选入的其他可行驶车道，因此不能把 corridor departure 与地图道路越界混称。
- 查询半径 500 m，所有实际与参考点均检查覆盖范围；本次未知覆盖样本为零。道路边界容差 `1e-6 m`，与原专家口径一致。
- 对实际相邻 0.1 s 状态做 0.02 s 位置/最短航向插值，报告首次事件；同时保留控制采样点判定。本批次没有仅由插值新增的碰撞或越界案例。首次事件时间是离散/插值估计，不是 1 ms OCD 真值。
- “安全停车”：全程无碰撞、无地图/指定 corridor 越界、数值正常且覆盖已知；最低速度 <0.1 m/s，最后 1 s 所有速度 <0.2 m/s，并停在障碍前。“完成绕行”：同样满足全程条件，终点 rear axle 超过障碍中心加双方半车长及 5 m buffer。其余为未完成。停车阈值和通过 buffer 沿用专家定义，1 s 稳定窗口在批量前固定。
- 参考轨迹独立评价，绝不将参考几何安全等同于动力学可行或实际执行成功。诊断中 `v²κ`、机动分类及跳变标记仅是描述性量。
- 运行不在几何碰撞/越界时提前结束，统一由 nuPlan 场景时间控制器终止。OCD 不模拟与该障碍物的碰撞冲击，首次碰撞之后的状态只用于算法日志诊断，不解释为真实事故动力学。
- LQR request 的时间戳为命令发出时刻；OCD response 为下一控制周期状态。比较在同一绝对时间插值，航向误差包角，重规划差异比较共同的未来 3 s 时间窗口。

旧 summary、原始轨迹和旧通过前指标保持原样。修正前交叉口几何审计保留在 `reports/geometry_audit_pre_junction.json`；初始 pilot 评价保留在对应 `full_metrics_prior.json`。专家原 admission corridor 在车道末端前 15 m 开始并入整条 route roadblock，与新 corridor 政策不同；专门对照见 `reports/expert_corridor_policy.json`。

## 复现命令

从仓库根目录执行；CUDA 与多进程 IPC 需要主机执行权限，受限沙箱会隐藏 GPU。

```bash
export PYTHONPATH=09_sft_closed_loop_audit
PY=01_flow_planner/.venv/bin/python

$PY -m audit.prepare
$PY -m pytest -q 09_sft_closed_loop_audit/tests 08_flow_planner_sft/tests
$PY -m audit.geometry_audit
$PY -m audit.cohort --workers 2
$PY -m audit.collect
$PY -m audit.expert_reference
$PY -m audit.diagnose
$PY -m audit.condition_audit
$PY -m audit.speed_alias
$PY -m audit.input_response
$PY -m audit.distribution
$PY -m audit.observability
$PY -m audit.candidate_probe
$PY -m audit.expert_corridor_audit
$PY -m audit.plots
$PY -m audit.integrity
```

默认输出 `09_sft_closed_loop_audit/runs/cohort_v1/`，每个 job 独立子进程、配置、execution.log、status、模型原始输出、条件张量哈希、LQR profile、执行器日志与完整指标。已完成任务会校验权重及场景后复用；失败任务保留且不会静默覆盖。若要执行全新批次而保留原始结果，可在上述命令前设置：

```bash
export SFT_AUDIT_RUN_ROOT=/home/ljt23/research_ca/09_sft_closed_loop_audit/runs/reproduction_01
```

`runs/` 与缓存不入 Git；固定配置、结构化摘要、针对性测试及必要图表受版本管理。大体积专家输出、所有基线权重、官方 upstream 和共享执行链路源码均未修改。

## 证据索引

- `cohort_results.json` / `rollout_table.csv`：40 次结果、分母、成本、异常与旧指标。
- `failure_event_windows.json`：两个代表失败的实际/参考/LQR/执行器时间对齐窗口。
- `expert_references.json`：21 份严格匹配 episode 的既有专家执行重评，未新增专家数据。
- `ego_observability.json` / `speed_input_aliasing.json`：现有 ego 通道的实际有效性与真实数据速度别名。
- `condition_identifiability.json`：匹配缩放工况、训练/验证几何重合及 accepted 选择偏差。正式轨迹比较仅使用 train/validation；test 仅做元数据审计。
- `input_response.json` / `state_distribution.json`：闭环响应可见性、状态超出训练查询范围的时刻。
- `candidate_probe.json`：固定初始输入的离线 16 候选诊断，未改变 rollout 选择规则。
- `baseline_reproduction.json` / `integrity.json`：原六次代表 rollout 参考逐元素完全一致、权重和冻结数据哈希检查。
