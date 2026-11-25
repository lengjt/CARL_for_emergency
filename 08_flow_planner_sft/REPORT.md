# SFT-NoDyn v1 — 正式训练与评测

日期：2026-11-25。分支：`codex/flow-planner-sft`，固定专家数据基线：`b84503b3dc2b2c6e5d86e7220d9a2228e48c8bfd`。

## 训练

RTX 4090（24564 MiB），驱动 595.99.02，PyTorch 2.3.0+cu121。沙箱隐藏 NVIDIA 设备节点，正式训练在获准的主机环境中运行。

完成 20 epoch，训练墙钟时间约 1191 s。batch 16，encoder/decoder 起始学习率分别为 `3e-6/1e-5`，余弦衰减；AdamW、EMA=0.999、梯度裁剪=5。未改变模型结构、80 点输出、CondOT、`x_start` 或一致性损失权重 0.5。数据没有新增动力学条件，已有地图、路线、障碍物和交通参与者条件保留。

官方预训练 338 个张量完整加载，missing/unexpected keys 均为空。优化器重新初始化。最终训练 loss 为 `0.0181004`；最优 EMA 出现在第 20 轮，验证 loss 为 `0.0190544`。所有轮次梯度有限，未触发 patience=5 的提前停止。

CUDA one-batch 20 步 loss 从 `0.824114` 降到 `0.016384`，下降 98.0%；反传、EMA、checkpoint 保存恢复及 80 点推理通过。自动化测试 7 项通过。

## 冻结数据与划分

三个 manifest 的 SHA256 在运行前后均匹配冻结基线。仅使用 16247 个 accepted solution；训练/验证/测试的 episode 数为 `370/79/79`，标签数为 `11459/2381/2407`，独立规划输入数为 `11155/2323/2348`。所有 episode 与 planning sample 均无跨集合泄漏。

## 全量离线评测

每个独立规划输入生成 8 个候选，使用相同固定种子、官方 4 步 midpoint 采样和 CFG weight=1。minADE/minFDE 为候选与同一输入 accepted 参考之间的最小位置误差；多模态标签保持独立。

| 集合 / 模型 | FM loss | minADE (m) | minFDE (m) | 候选对平均 ADE 多样性 (m) |
|---|---:|---:|---:|---:|
| validation / official | 0.526594 | 18.6066 | 34.3213 | 3.2014 |
| validation / SFT-NoDyn | 0.019054 | 0.9997 | 1.5445 | 2.5146 |
| test / official | 0.574305 | 19.1267 | 35.7516 | 3.0770 |
| test / SFT-NoDyn | 0.019139 | 0.9243 | 1.3445 | 2.4706 |

验证集候选碰撞初筛比例从 51.22% 降至 29.76%，route 中心线距离初筛比例从 48.60% 降至 26.73%；测试集分别从 52.56% 降至 28.96%、46.72% 降至 29.02%。这些采用保守包围圆和 route 距离阈值，仅是候选几何初筛，不是实际碰撞/道路越界率。

各速度、MF52 峰值缩放、初始车道和方案类型的完整分组结果见 `reports/sft_nodyn_v1.json`。原始逐输入结果保存在忽略的 `runs/sft_nodyn_v1/offline_*.json`。

## 相同 LQR + OCD 链路

从固定 validation split 预先选择三个 episode；还原其初始位置、车道、速度、障碍物和 MF52 峰值缩放。每次重建相同随机种子、官方 LQR 与 OCD double-track MF5.2，物理积分步长 0.001 s，控制周期 0.1 s，每个 rollout 149 帧。MF52 峰值缩放不是经标定的物理附着系数。

| 工况 | official | SFT-NoDyn EMA epoch 20 | 最小间距 official / SFT (m) |
|---|---|---|---:|
| center, 8 m/s, scale 0.3 | 越界 | 越界，未完成通过或停车 | 3.708 / 11.784 |
| left, 15 m/s, scale 0.7 | 碰撞 | 无碰撞、无越界、安全停车 | 0 / 6.693 |
| right, 10 m/s, scale 1.0 | 碰撞 | 无碰撞、无越界、完成绕行 | 0 / 2.103 |

SFT 三个工况的位置跟踪 RMSE 分别为 `0.753/0.480/0.205 m`，official 为 `0.793/0.360/0.272 m`；跟踪误差并非每项都改善。低附着失败工况的最大实际横向速度仍约 `11.39 m/s`、最大横摆角速度约 `1.47 rad/s`，属于明显动态失稳，不能由离线 loss 掩盖。道路检查沿用现有三车道 corridor 的通过障碍前检查；完整动态状态及原始日志保留在对应运行目录。

第 10 轮候选也检查了相同三个工况，安全完成的两个工况相同。第 20 轮验证损失更低，右侧绕行间距从约 1.897 m 增至 2.103 m，停车间距从约 7.099 m 降至 6.693 m；两者均保留低附着越界失败。综合这些结果，选第 20 轮作为研究基线，尚不具备全面安全验证结论。三个单种子工况不能作为整体闭环成功率估计。

## 交付与复现

- 综合指标、分组结果、checkpoint SHA256、逐轮历史、两个候选的闭环指标：`reports/sft_nodyn_v1.json`。
- 训练曲线：`reports/sft_nodyn_v1_loss.png`。
- 可恢复 checkpoint：`runs/sft_nodyn_v1/checkpoints/best.pth`，同时含普通权重、EMA、优化器和 scheduler。
- 单独推理权重：`runs/sft_nodyn_v1/checkpoints/model.pth` 与 `ema.pth`。
- 配置、split 副本、provenance、指标日志：`runs/sft_nodyn_v1/`。
- 三个场景配置：`runs/representative_configs/`，由 `scripts/prepare_closed_loop.py` 确定性重建。

运行命令见 README。大型 checkpoint、tensor cache、逐输入评测与闭环日志均由 Git 忽略；冻结专家数据与 upstream 未修改。本次运行还修正了固定验证随机性、末批次加权及并行缓存原子发布，并添加验证随机状态恢复测试。
