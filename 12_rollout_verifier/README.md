# Stage 12: 批处理非线性动力学推演验证器与缓存地图实时加速 (`12_rollout_verifier`)

本阶段在不重新训练神经网络、不重新采集专家数据、且完全不触碰前序阶段（`01`–`11`）的前提下，直接复用 Stage 11 已训练完成的三个冻结权重（`m0_nodyn`、`m1_ego`、`m2_fulldyn`），针对 Stage 11 暴露出的两个核心瓶颈完成了工程闭环升级：

1. **批处理 LQR + 非线性单轨动力学闭环推演验证器（`RolloutCandidateSelector` + `_rollout_kernel.c`）**
   - 替代 Stage 11 对拼接轨迹直接做 `0.1 s` 有限差分的静态代数包络筛查。
   - 先复刻官方 nuPlan 带加加速度/曲率变化率正则（`jerk_penalty=1e-4`、`curvature_rate_penalty=1e-2`）的最小二乘平滑速度与曲率拟合（`fit_reference_profiles_batch`），消除重叠分段拼接折点产生的虚假高频加速度尖峰。
   - 再通过 C99 编译加速核对 `K=8` 条候选轨迹并行执行完整 `8.0 s` 闭环 `LQR + 40 ms 延迟 + 转向/纵向力一阶滞后 + 轴荷转移 + 纵横向摩擦椭圆饱和非线性单轨模型` 前向推演（单步 `K=8` 物理推演仅耗时 **`~2.8 ms`**），并结合 `0.22 m` 走廊内缩安全裕度、场景锚定过障推进奖励与拓扑模态滞回代价（防止冰面制动中途因剩余制动距离缩短而误切回绕行模态）。
2. **严格 `peak_scale` 防火墙隔离**
   - `m0_nodyn` 与 `m1_ego` 在网络前向与 `K=8` 推演验证器中均严格禁止传入 `mf52_peak_scale`（`allow_peak_scale=False`，推演模型固定按标称干地 `effective_scale=1.0` 检验），仅 `m2_fulldyn` 允许使用路面附着信息。
3. **单进程实时在线规划加速（`CachedMapObservationAdapter` + 单次场景编码复用）**
   - 预提取并预插值 `400 m` 局部地图走廊折线，消除每步重复 GPKG 查询与 ~210 次 Shapely 线插值；结合 `torch.inference_mode()` 与 `B=1` 场景编码向 `K=8` 解码器扩展，将单进程 `K=8` 端到端规划步耗时从 Stage 11 的 `~220–400 ms` 压缩至 **`P50 = 78.2 ms`、`P95 = 93.8 ms`**（`99.3%` 帧满足 `100 ms` / `10 Hz` 实时节拍）。

## 复现命令

从仓库根目录运行：

```bash
PY=01_flow_planner/.venv/bin/python

# 1. 运行 Stage 12 单元测试（含缓存地图等价性、LQR 拟合等价性、防火墙与干/冰反事实测试）
$PY -m pytest -q 12_rollout_verifier/tests/test_stage12.py

# 2. 运行单进程 10 Hz 实时延迟与干地绕行恢复基准
$PY 12_rollout_verifier/scripts/benchmark_latency.py

# 3. 运行 {m0_nodyn, m1_ego, m2_fulldyn} x K=8 Rollout-Verified 全量 60 场 LQR+OCD 闭环评测
$PY 12_rollout_verifier/scripts/run_cohort_v2.py --workers 4

# 4. 生成 Stage 11 vs Stage 12 对比汇总图表与前序文件完整性哈希校验
$PY 12_rollout_verifier/scripts/generate_plots_and_verify.py
```

## 关键输出索引

- 单进程实时延迟报告：`reports/realtime_latency_single_process.json`
- 闭环评测汇总与明细表：`reports/closed_loop_v2_results.json`、`reports/closed_loop_v2_table.csv`
- Stage 11 vs Stage 12 直接对比：`reports/stage11_vs_stage12_comparison.json`、`reports/figures/`
- 前序阶段未改动哈希校验：`reports/integrity.json`
- 正式实验报告：[REPORT.md](REPORT.md)
