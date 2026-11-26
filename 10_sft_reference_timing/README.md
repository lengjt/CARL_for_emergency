# SFT-NoDyn 参考时间参数的单因素闭环干预

从 `5962001` 继续，固定 epoch 20 EMA、一个候选、CFG=1、midpoint 4 步、官方 LQR、OCD 及 stage 09 全过程评价。本目录不训练、不改变模型输入/输出结构、不访问专家答案或真实峰值缩放、不筛选候选、不锁定机动。实验解释见 [REPORT.md](REPORT.md)。大型原始日志在被忽略的 `runs/v1/`，没有复制或改写旧结果。

## 转换链与干预位置

1. 官方 `FlowPlanner.outputs_to_trajectory` 取 `outputs[0,0]`，把 80 个 `(x,y,cosθ,sinθ)` 变成当前 rear-axle 局部 `(x,y,heading)`。每个未来点对应 0.1 s，模型已经通过位置/时间隐含了速度。
2. 本模块在**局部位姿 → 官方 nuPlan conversion** 边界可选修正时间进度。随后仍调用原 `transform_predictions_to_states`：SE(2) 局部转世界坐标，固定未来时间戳，历史与规划位置一起近似求导，生成未来速度/加速度，并在最前插入原始实测 EgoState。
3. 原 LQR 不依赖这些未来速度字段；它把位姿重采样到 0.1 s，通过带 jerk/curvature-rate penalty 的最小二乘拟合速度和曲率，取 1 s lookahead 目标，再请求加速度/转角率。原 LQR/OCD 接口没有改变。

存档位置和请求复算、关闭模块完整 rollout 复现均用于排除局部/世界坐标、时间单位、当前点/未来点移位的实现错误。单改未来速度字段无法干预 LQR，测试用 0/100 m/s 两套字段验证这一点。官方求导是平滑估计，因此“首段位移/0.1 s”“首个未来 EgoState 的存储速度”“LQR 1 s 目标速度”应分别报告，不能要求它们数值相同。官方 `_project_from_global_to_ego_centric_ds` 的横向投影符号与通常左正坐标相反；本阶段保留原实现，该未来横向速度字段未被 LQR 位姿拟合使用，不能解释已存在于 raw 位置中的纵向失配。

## 固定算法 v1

设原 81 个位姿含当前 `(0,0,0)`，相邻 XY 弦长为 `d_i`，`v_i=d_i/0.1`。将实测 `(vx,vy)` 投影到第一个非零空间线段，取非负进度速度 `v_measured`。修正区间速度为：

```
weight_i = (1 + cos(pi * clip((t_mid_i - .05) / (2.0 - .05), 0, 1))) / 2
v_new_i = max(0, v_i + (v_measured - v_1) * weight_i)
s_new_i = min(cumsum(v_new_i * .1), original_total_arc_length)
```

第一段修正的弧长速度精确衔接投影速度；弯道上弦长速度可略低。2 s 是原 LQR 1 s lookahead 的两倍，用于平滑而非物理标定。2 s 后修正的**区间进度速度**恢复原时间索引的速度序列，但保留已经积累的相位偏差，不能声称原时刻/位置完全恢复。逐段在原空间折线上按 `s_new` 插值 XY，并在同一弧长上插值解缠后的模型航向。每次重规划都做此操作，因此实验检验的是一个反复使用实测速度的固定参考接口，不仅是 t=0 的一次脉冲。

输出仍为 80 个未来点、8 s、相同时间戳。不存在依据场景成败选择的速度/加速度限值，也不提供动力学可行性保证。算法和参数先写入 `config/protocol.json`，运行前通过 `config/manifest.json` 冻结源码 SHA256；本轮没有参数版本调整。

边界策略全部可计数：

- 零距离重复点不增加弧长；忽略同一 XY 处的纯航向中间节点，沿有长度的线段插值；起点和耗尽后的终点航向保持对应端点。
- 原路径完全静止则原样旁路；静止车辆面对有长度路径可从零进度启动；小于零的修正区间速度裁到零，之后可能再次启动。
- 原始停车路径的终点不外推，长度不足时提前到达后保持终点。它可能引入尾端速度突降；没有凭空补充制动距离。逐次记录 endpoint hold 和路径末端损失。
- `vx < -0.1 m/s`、侧滑角绝对值大于 30°、首个有效路径切向偏离车头大于 60°，原样旁路；微小负 vx 投影裁到零。这是方法适用域保护，不能理解为稳定性判据或安全回退。
- 非有限数值/错误维度直接报错，不伪造轨迹。所有旁路次数在报告中保留。

重采样点位于原始折线上，弧长单调，不另选绕行侧。但固定 0.1 s 输出点之间重新连线可能切掉小折角，8 s 内覆盖的路径长度也会变化。因此同时报告点到原折线距离、插值输出折线到原路径距离、对称 Hausdorff 距离、相同时间位置偏移、终点未覆盖距离。Hausdorff 包含时间截断造成的尾段缺失，不能全称横向几何偏移。

## 随机流与对照身份

先在原模型初始化后捕获 CUDA RNG 状态；用独立 generator 按官方唯一 `torch.randn` 的真实形状预计算 149 个 ordinal 状态。每次推理用 `fork_rng` 恢复对应序号的状态，并断言只消耗一次官方形状 Gaussian draw、CPU RNG 不变。噪声 hash 按序号存档，外部代码的随机消耗不会改变推理序列。

关闭模块的一次完整 case 00 / seed 0 验证原始 149 次输出、参考、输入、控制和执行状态完全一致。12 个实验的首个输入和 raw 参考与各自对照完全一致，同 seed 各工况的逐序号噪声 hash 一致。闭环分叉后输入自然不同，后续 raw 参考没有被强制替换成对照，也不能宣称仍相同。

旧 case 00 / seed 0 的不可变 pilot status 保存了较早的协议文本 hash；stage 09 ledger 记录了最终协议下重分析。本轮重新计算其 schema-3 actual/events/actuators/reference 并逐字段相等，保留两份 hash；其余 11 份原始 status 与最终协议 hash 一致。完整源文件、配置、EMA、旧日志 hash 见 `config/manifest.json`。

## 复现

在仓库根目录，使用既有 Python 环境：

```bash
export PYTHONPATH=10_sft_reference_timing
PY=01_flow_planner/.venv/bin/python
$PY -m timing.prepare
$PY -m pytest -q 10_sft_reference_timing/tests 09_sft_closed_loop_audit/tests 08_flow_planner_sft/tests
$PY -m timing.offline
# 以下 GPU 命令需运行在能连接宿主机 CUDA 的环境。
$PY -m timing.run_case --case case_00 --seed 0 --disabled
$PY -m timing.reproduction
$PY -m timing.cohort --workers 2
$PY -m timing.analyze
$PY -m timing.events
$PY -m timing.reference_sweep
$PY -m timing.plots
$PY -m timing.integrity
```

已有 run 不会被直接重跑覆盖；cohort 会核验后复用完成结果，保留失败任务。要重新运行整批，开始前为**整个流程**设置新的绝对路径，例如 `export SFT_TIMING_RUN_ROOT=/home/ljt23/research_ca/10_sft_reference_timing/runs/reproduction_01`。模型日志会进入新目录，报告由新一轮重算；先保留本轮受版本管理的报告。

固定工况为已有 validation 的 case 00/01/02/07 × seeds 0/1/2，12 份旧 SFT 对照 + 12 次新实验 + 1 次关闭模块复现。预算 1800 s、两进程。官方权重不再重复跑，不使用测试集。

全过程成功规则、车体碰撞、地图道路/指定 corridor 区分、0.02 s 事件插值全部原样复用 stage 09。前缀机制按固定 1/2 s 及配对双方更早的首次几何危险事件之前统计，另报各自首次碰撞前及通过后的恢复窗口。位置误差归属于下一状态的响应时刻；力裁剪归于发出命令时刻。首次几何碰撞后的动态不用于归因，因为 OCD 不模拟障碍冲击。

主要文件：`reports/paired_results.json`（逐对完整结果/机制/进展/降级）、`paired_table.csv`、`intervention_full_metrics.json`（原评价结构）、`offline.json`、`disabled_reproduction.json`、各工况 mechanisms 图、`paired_paths.png` 和 `paired_progress.png`。
