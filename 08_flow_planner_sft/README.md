# Flow Planner SFT-NoDyn

本目录实现冻结专家数据到官方 Flow Planner 的监督微调管线。`NoDyn` 仅表示不新增车辆动力学条件；官方已有的地图、路线、障碍物、交通参与者和 CFG 行为全部保留。代码不修改被忽略的 upstream，也不写入冻结的 `07_expert_data_collection/outputs/`。

正式训练、全量离线与代表闭环结果见 [REPORT.md](REPORT.md)。第一版 EMA 权重位于 `runs/sft_nodyn_v1/checkpoints/ema.pth`。

## 当前结论

- 三个数据 manifest 和默认选择文件的 SHA256 均与 `DATASET_BASELINE.json` 一致。
- 只索引 `accepted_solution_ids`：`1905 + 6722 + 7620 = 16247` 条标签。
- 默认选择的 528 个 episode 以固定种子 3402 分为 train/validation/test = `370/79/79`；同一 episode 和 planning sample 无跨集合泄漏。31 个没有 accepted 标签的 episode 仍保留 split 身份用于审计，但不会伪造训练样本。
- 真实数据适配、官方权重严格加载、CPU 前向、one-batch 过拟合、反传、梯度裁剪、EMA、checkpoint 保存/恢复和 80 点推理已通过。
- 已在 RTX 4090 上完成 20 epoch 正式训练；GPU 需通过沙箱外的主机执行访问。最优 EMA 为第 20 轮，验证 Flow Matching loss 为 `0.0190544`。详见 `reports/environment.json` 及正式报告。

## 数据流

1. `build_data.py` 验证冻结 SHA256，并从每个 shard 的 `accepted_solution_ids` 建立索引。
2. `ExpertFlowDataset` 读取 `planning_inputs.jsonl` 的 22 帧 ego/agent 历史、时间戳和交通灯，读取 episode 的地图名与 route roadblock。
3. JSON 历史被还原为 nuPlan 对象，再交给官方 `DataProcessor.observation_adapter`。因此形状、零填充、局部 rear-axle 坐标、航向表示、地图/路线抽取和单位与官方推理相同。
4. 标签读取 `reference_local[1:, 1:4]`：删除当前点后恰好得到未来 80 个 `(x,y,heading)`。官方模型预处理再转换为 `(x,y,cosθ,sinθ)` 并使用发布统计量归一化。
5. acceleration、steering、yaw rate 和原始 dynamics condition 仅由 `adapt()` 的 audit 数据返回，不进入模型输入或输出。
6. 同一 `planning_sample_id` 下的停车、左绕、右绕解保持独立样本，不平均。

张量契约为：ego past `(21,14)`、ego current `(16,)`、agents `(32,21,11)`、lanes `(70,20,12)`、routes `(25,20,12)`、static objects `(5,10)`、future `(80,3)`。

## 训练目标与权重

模型直接实例化 `01_flow_planner/checkpoints/model_config.yaml`：编码器、解码器、trajectory token、20 点 action chunk、10 点 overlap、80 点输出、`x_start` 和 CondOT 路径均不变。训练损失调用官方 `FlowPlanner.forward_train`，总损失为：

```text
trajectory MSE + 0.5 * overlap consistency loss
```

预训练加载优先选择 checkpoint 的 `ema_state_dict`，其次 `model`，最后才接受官方发布的 flat state dict；无论哪种格式都报告 missing/unexpected keys，并在非空时直接失败。优化器重新初始化，encoder 默认 `3e-6`、decoder 默认 `1e-5`，保留 EMA=0.999 和 global grad clip=5。checkpoint 同时保存普通权重、EMA、优化器、scheduler、配置与指标；正式选模必须结合闭环结果。

训练 sampler 的每条权重包含 episode 反频率和 `(maneuver, peak-scale)` 分层反频率，避免重规划较多的 rollout 支配训练，同时不会生成不存在的方案。

## 运行命令

从仓库根目录执行，使用已安装依赖的官方虚拟环境：

```bash
export PYTHONPATH=08_flow_planner_sft
PY=01_flow_planner/.venv/bin/python

$PY 08_flow_planner_sft/scripts/build_data.py
$PY 08_flow_planner_sft/scripts/normalization_report.py
$PY -m pytest -q 08_flow_planner_sft/tests
$PY 08_flow_planner_sft/scripts/materialize_cache.py --split train
$PY 08_flow_planner_sft/scripts/smoke_test.py --device cpu --steps 20
$PY 08_flow_planner_sft/scripts/train.py --device cuda
```

本次正式运行使用 `--output-dir 08_flow_planner_sft/runs/sft_nodyn_v1`。训练输出包含冻结 split 副本、配置、预训练文件哈希、GPU/PyTorch 信息、逐轮指标、普通权重、EMA 和优化器状态。验证时使用固定 FM 随机种子，并恢复训练随机状态；按样本数加权汇总末批次损失。

本阶段直接使用专家标签，不启用官方训练器中的状态扰动增强；官方模型自身的训练模式与 CFG dropout 保持原设置。

默认正式配置是 `config/sft_nodyn.yaml`（20 epoch，early stopping patience 5，batch 16）。batch size 是保守起点，应根据实际显存调整，不沿用官方 2048。

离线评测会报告固定随机种子下的 Flow Matching loss、multi-candidate minADE/minFDE、多样性、碰撞/route 几何初筛，以及速度、峰值缩放、初始车道、方案类型分组：

```bash
$PY 08_flow_planner_sft/scripts/evaluate.py \
  --checkpoint 08_flow_planner_sft/runs/sft_nodyn/checkpoints/best.pth \
  --device cuda --candidates 8
```

几何碰撞和 route 中心线检查只用于离线初筛，不替代闭环。闭环脚本复用现有 `run_three_lane_flow_ocd.py`，分别替换 official 与 SFT checkpoint（SFT 自动导出 EMA 作为推理 `model`），其余 LQR/OCD 链路和场景配置相同：

```bash
$PY 08_flow_planner_sft/scripts/closed_loop_compare.py \
  --sft-checkpoint 08_flow_planner_sft/runs/sft_nodyn/checkpoints/best.pth \
  --scenario-config 04_nuplan_static_obstacle/config_three_lane_flow_ocd.yaml
```

复现本次三个固定验证工况时先运行 `scripts/prepare_closed_loop.py`，再将生成的三个 YAML 通过重复 `--scenario-config` 参数传入。包装入口恢复 episode 的初始车道位置及速度，随后复用现有 LQR/OCD 执行链路。

可重复传入 `--scenario-config` 覆盖不同速度、车道、障碍位置和 MF52 peak scale。汇总包含碰撞、越界、通过/停车完成、最小安全间距、速度、跟踪位置/航向 RMSE，以及实际横向速度、横摆角速度、转角。

## 已生成证据

- `manifests/build_report.json`：哈希、计数和泄漏检查。
- `manifests/split_seed3402.json`：固定 episode split。
- `reports/normalization_range.json`：1299760 个未来点在官方统计量下的范围；未重估统计量。
- `reports/smoke_cpu.json`：20 步 one-batch loss 从 0.2456 降至 0.00575，下降 97.7%。
- `reports/training_smoke_cpu.json`：实际 trainer 的 2 个 train batch + 1 个 validation batch smoke，包含 EMA 与 checkpoint。
- `reports/offline_eval_smoke_official.json`：仅 2 个样本的入口 smoke，不是模型质量结论。
- `reports/sft_nodyn_v1.json`：20 epoch 正式训练、全量 validation/test 离线评测及第 10/20 轮代表闭环比较。
- `reports/smoke_cuda.json`：CUDA one-batch 与保存恢复验证。

大型 tensor cache、checkpoint、训练日志和闭环原始结果由 `.gitignore` 排除。

## 已知限制与下一阶段接口

- 本阶段没有动力学 token、条件分支或输出结构变化。
- `dynamics_condition` 与 acceleration/steering/yaw-rate audit arrays 已在 adapter 边界保留；下一阶段可在独立 conditioning module 中消费它们，但必须保持当前 `NuPlanDataSample`、80×4 输出和本基线 checkpoint 可直接复现。
- 模型选择结合验证损失和闭环安全/完成度；低附着下仍存在失败工况，第一版 checkpoint 用于研究基线。
