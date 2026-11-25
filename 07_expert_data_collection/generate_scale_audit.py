#!/usr/bin/env python3
"""Generate a full scale-collection audit and representative trajectory plots."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np

from plot_dataset_solutions import obstacle_polygon, to_initial_frame


HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE / "outputs/scale_v1/dataset"


RIGHT_CASE_SPECS = [
    {
        "name": "baseline_safe_stop",
        "label": "Baseline: safe stop",
        "description": "基准工况下的安全停车有效解。",
        "criteria": {"maneuver_type": "safe_stop", "speed": 12, "scale": 1.0,
                     "longitudinal": 0, "lateral": 0, "admitted": True},
    },
    {
        "name": "baseline_pass_right",
        "label": "Baseline: pass right",
        "description": "与停车案例相同工况下的右绕有效解，用于展示同一条件的多解。",
        "criteria": {"maneuver_type": "pass_right", "speed": 12, "scale": 1.0,
                     "longitudinal": 0, "lateral": 0, "admitted": True},
    },
    {
        "name": "stress_pass_right",
        "label": "Stress: high speed / low scale",
        "description": "14 m/s、0.7 峰值缩放、障碍提前 8 m 时仍通过闭环筛选的右绕解。",
        "criteria": {"maneuver_type": "pass_right", "speed": 14, "scale": 0.7,
                     "longitudinal": -8, "lateral": 0.75, "admitted": True},
    },
    {
        "name": "rejected_road_departure",
        "label": "Rejected: road departure",
        "description": "优化器产生参考轨迹，但经 LQR+OCD 执行后越界，展示模型失配边界。",
        "criteria": {"maneuver_type": "pass_right", "speed": 14, "scale": 0.7,
                     "longitudinal": 0, "lateral": 0, "admitted": False,
                     "reason": "road_departure"},
    },
]

LEFT_CASE_SPECS = [
    {
        "name": "baseline_safe_stop",
        "label": "Baseline: safe stop",
        "description": "障碍右移 4 m 的基准工况安全停车有效解。",
        "criteria": {"maneuver_type": "safe_stop", "speed": 12, "scale": 1.0,
                     "longitudinal": 0, "lateral": -4, "admitted": True},
    },
    {
        "name": "baseline_pass_left",
        "label": "Baseline: pass left",
        "description": "与停车案例相同工况下的左绕有效解，用于展示同一条件的多解。",
        "criteria": {"maneuver_type": "pass_left", "speed": 12, "scale": 1.0,
                     "longitudinal": 0, "lateral": -4, "admitted": True},
    },
    {
        "name": "stress_pass_left",
        "label": "Stress: high speed / low scale",
        "description": "14 m/s、0.7 峰值缩放、障碍提前 8 m 时通过闭环筛选的左绕解。",
        "criteria": {"maneuver_type": "pass_left", "speed": 14, "scale": 0.7,
                     "longitudinal": -8, "lateral": -4, "admitted": True},
    },
    {
        "name": "rejected_left_boundary",
        "label": "Rejected: left-space boundary",
        "description": "障碍仅右移 3 m 时，参考解未能形成有效闭环通过，展示左侧空间边界。",
        "criteria": {"maneuver_type": "pass_left", "speed": 12, "scale": 1.0,
                     "longitudinal": 0, "lateral": -3, "admitted": False,
                     "reason": "did_not_pass_obstacle"},
    },
]


def episode_grid(episode: dict) -> dict:
    grid = episode["grid"]
    return {
        "speed": grid["initial_speeds_mps"],
        "scale": grid["ocd_internal_mf52_peak_scales"],
        "longitudinal": grid["obstacle_longitudinal_offsets_m"],
        "lateral": grid["obstacle_lateral_offsets_m"],
    }


def choose_cases(rollouts: list[dict], episodes: dict[str, dict], specs: list[dict]) -> list[dict]:
    selected = []
    for spec in specs:
        criteria = spec["criteria"]
        matches = []
        for rollout in rollouts:
            values = episode_grid(episodes[rollout["episode_id"]])
            values.update({
                "maneuver_type": rollout["maneuver_type"],
                "admitted": rollout["admitted_as_training_label"],
            })
            if all(values.get(key) == value for key, value in criteria.items() if key != "reason"):
                if "reason" not in criteria or criteria["reason"] in rollout["rejection_reasons"]:
                    matches.append(rollout)
        if not matches:
            raise RuntimeError(f"No rollout matches representative case {spec['name']}")
        # Prefer a case with more retained references when more than one matches.
        rollout = max(matches, key=lambda item: item["solution_count"])
        selected.append({**spec, "rollout": rollout, "episode": episodes[rollout["episode_id"]]})
    return selected


def validate(root: Path, manifest: dict) -> dict:
    errors = []
    accepted = set(manifest["accepted_solution_ids"])
    observed_accepted = set()
    observed_solution_ids = []
    planning_ids = []
    for episode_id in manifest["episode_ids"]:
        if not (root / "episodes" / episode_id / "episode.json").is_file():
            errors.append(f"missing episode: {episode_id}")
    for rollout in manifest["rollouts"]:
        rollout_id = rollout["rollout_id"]
        directory = root / "rollouts" / rollout_id
        required = ["rollout.json"]
        if rollout.get("solution_ids"):
            required += ["reference_solutions.npz", "planning_inputs.jsonl",
                         "solution_metadata.jsonl", "executed_trajectory.npz"]
        for name in required:
            if not (directory / name).is_file():
                errors.append(f"{rollout_id}: missing {name}")
        if not (directory / "reference_solutions.npz").is_file():
            continue
        arrays = np.load(directory / "reference_solutions.npz")
        count = rollout["solution_count"]
        expected = {
            "reference_local": (count, 81, 8),
            "reference_global": (count, 81, 8),
            "query_state_global": (count, 7),
            "dynamics_condition": (count, 5),
        }
        for key, shape in expected.items():
            if arrays[key].shape != shape:
                errors.append(f"{rollout_id}: {key} shape {arrays[key].shape} != {shape}")
        if count:
            if not np.isfinite(arrays["reference_local"]).all():
                errors.append(f"{rollout_id}: non-finite local reference")
            if not np.isfinite(arrays["dynamics_condition"]).all():
                errors.append(f"{rollout_id}: non-finite dynamics condition")
            if not np.allclose(arrays["reference_local"][:, :, 0], np.arange(81) * 0.1,
                               atol=1e-6):
                errors.append(f"{rollout_id}: invalid relative-time grid")
            if np.max(np.abs(arrays["reference_local"][:, 0, 1:4])) >= 1e-5:
                errors.append(f"{rollout_id}: local reference does not start at query")
        solution_ids = [str(item) for item in arrays["solution_ids"]]
        current_planning_ids = [str(item) for item in arrays["planning_sample_ids"]]
        if solution_ids != rollout["solution_ids"]:
            errors.append(f"{rollout_id}: solution IDs are not aligned")
        if current_planning_ids != rollout["planning_sample_ids"]:
            errors.append(f"{rollout_id}: planning IDs are not aligned")
        input_count = len((directory / "planning_inputs.jsonl").read_text().splitlines())
        if input_count != count:
            errors.append(f"{rollout_id}: {input_count} inputs != {count} labels")
        observed_solution_ids.extend(solution_ids)
        planning_ids.extend(current_planning_ids)
        if rollout["admitted_as_training_label"]:
            observed_accepted.update(solution_ids)
            metrics = rollout["closed_loop_metrics"]
            if metrics["collision"] or metrics["road_departure"] or rollout["rejection_reasons"]:
                errors.append(f"{rollout_id}: unsafe rollout admitted")
    if len(observed_solution_ids) != len(set(observed_solution_ids)):
        errors.append("duplicate solution IDs")
    if accepted != observed_accepted:
        errors.append("accepted solution IDs do not match admitted rollouts")
    counts = Counter(planning_ids)
    return {
        "passed": not errors,
        "errors": errors,
        "solutions_total": len(observed_solution_ids),
        "unique_planning_samples": len(counts),
        "multi_solution_planning_samples": sum(count > 1 for count in counts.values()),
    }


def aggregate(rollouts: list[dict], episodes: dict[str, dict], key: str) -> list[dict]:
    buckets = defaultdict(list)
    for rollout in rollouts:
        buckets[episode_grid(episodes[rollout["episode_id"]])[key]].append(rollout)
    return [{
        key: value,
        "rollouts": len(items),
        "admitted_rollouts": sum(item["admitted_as_training_label"] for item in items),
        "accepted_solutions": sum(item["solution_count"] for item in items
                                  if item["admitted_as_training_label"]),
    } for value, items in sorted(buckets.items())]


def plot_cases(root: Path, cases: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=180, sharex=True, sharey=True)
    for ax, case in zip(axes.flat, cases):
        rollout, episode = case["rollout"], case["episode"]
        directory = root / "rollouts" / rollout["rollout_id"]
        references = np.load(directory / "reference_solutions.npz")["reference_global"]
        executed_file = np.load(directory / "executed_trajectory.npz")
        columns = [str(item) for item in executed_file["columns"]]
        executed = executed_file["trajectory"]
        actual = to_initial_frame(
            executed[:, [columns.index("rear_axle_x_m"), columns.index("rear_axle_y_m")]],
            episode["initial_ego_state"],
        )
        for index, reference in enumerate(references):
            local = to_initial_frame(reference[:, 1:3], episode["initial_ego_state"])
            ax.plot(local[:, 0], local[:, 1], color="#06b6d4", linewidth=1.0,
                    alpha=0.14 if index else 0.9, zorder=2)
        actual_color = "#16a34a" if rollout["admitted_as_training_label"] else "#dc2626"
        ax.plot(actual[:, 0], actual[:, 1], color=actual_color, linewidth=2.7, zorder=4)
        ax.scatter(actual[0, 0], actual[0, 1], color="#111827", s=28, zorder=5)
        obstacle = obstacle_polygon(episode["obstacles"][0], episode["initial_ego_state"])
        ax.add_patch(Polygon(obstacle, closed=True, facecolor="#f97316", edgecolor="#9a3412",
                             alpha=0.75, linewidth=1.2, zorder=3))
        grid = episode_grid(episode)
        result = "ADMITTED" if rollout["admitted_as_training_label"] else "REJECTED"
        ax.set_title(
            f"{case['label']} | {result}\n"
            f"v={grid['speed']:g} m/s, scale={grid['scale']:g}, "
            f"obs=({grid['longitudinal']:+g}, {grid['lateral']:+g}) m",
            fontsize=10,
        )
        reason = ", ".join(rollout["rejection_reasons"])
        ax.text(0.015, 0.025,
                f"references={rollout['solution_count']}  clearance="
                f"{rollout['closed_loop_metrics']['minimum_obstacle_clearance_m']:.2f} m"
                + (f"\nreason: {reason}" if reason else ""),
                transform=ax.transAxes, fontsize=8, va="bottom",
                bbox=dict(facecolor="white", alpha=0.82, edgecolor="none"))
        ax.axhline(0, color="#64748b", linewidth=0.7, alpha=0.35)
        ax.grid(alpha=0.18)
        ax.set_xlim(-3, 100); ax.set_ylim(-6, 5)
    for ax in axes[-1]:
        ax.set_xlabel("Forward from initial rear axle (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Lateral, left positive (m)")
    fig.legend(handles=[
        Line2D([], [], color="#06b6d4", label="Individual expert future references"),
        Line2D([], [], color="#16a34a", linewidth=2.7, label="Admitted LQR + OCD execution"),
        Line2D([], [], color="#dc2626", linewidth=2.7, label="Rejected LQR + OCD execution"),
    ], loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Representative expert references and closed-loop executions", fontsize=15)
    fig.tight_layout(rect=(0, 0.045, 1, 0.965))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def markdown_table(rows: list[dict], key: str) -> list[str]:
    lines = [f"| {key} | Rollouts | Admitted | Accepted solutions |",
             "|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row[key]} | {row['rollouts']} | {row['admitted_rollouts']} | "
                     f"{row['accepted_solutions']} |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--profile", choices=["right", "left"], default="right")
    args = parser.parse_args()
    root = args.dataset.resolve()
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    episodes = {episode_id: json.loads(
        (root / "episodes" / episode_id / "episode.json").read_text())
        for episode_id in manifest["episode_ids"]}
    rollouts = manifest["rollouts"]
    validation = validate(root, manifest)
    specs = LEFT_CASE_SPECS if args.profile == "left" else RIGHT_CASE_SPECS
    cases = choose_cases(rollouts, episodes, specs)
    plot_cases(root, cases, root / "typical_rollouts.png")

    by_maneuver = []
    for maneuver in sorted({item["maneuver_type"] for item in rollouts}):
        items = [item for item in rollouts if item["maneuver_type"] == maneuver]
        by_maneuver.append({
            "maneuver": maneuver,
            "rollouts": len(items),
            "admitted_rollouts": sum(item["admitted_as_training_label"] for item in items),
            "accepted_solutions": sum(item["solution_count"] for item in items
                                      if item["admitted_as_training_label"]),
        })
    episode_maneuvers = defaultdict(set)
    for rollout in rollouts:
        if rollout["admitted_as_training_label"]:
            episode_maneuvers[rollout["episode_id"]].add(rollout["maneuver_type"])
    coverage = Counter(tuple(sorted(episode_maneuvers[episode_id])) for episode_id in episodes)
    rejection_reasons = Counter(reason for item in rollouts if not item["admitted_as_training_label"]
                                for reason in item["rejection_reasons"])
    summary = {
        "contract_version": manifest["contract_version"],
        "episodes": len(episodes),
        "rollouts": len(rollouts),
        "admitted_rollouts": sum(item["admitted_as_training_label"] for item in rollouts),
        "rejected_rollouts": len(manifest["rejected_rollout_ids"]),
        "accepted_solutions": len(manifest["accepted_solution_ids"]),
        "duplicates": len(manifest["duplicate_solutions"]),
        "validation": validation,
        "by_maneuver": by_maneuver,
        "by_speed": aggregate(rollouts, episodes, "speed"),
        "by_scale": aggregate(rollouts, episodes, "scale"),
        "by_longitudinal_offset": aggregate(rollouts, episodes, "longitudinal"),
        "by_lateral_offset": aggregate(rollouts, episodes, "lateral"),
        "episode_coverage": [{"maneuvers": list(key), "episodes": value}
                             for key, value in sorted(coverage.items())],
        "rejection_reasons": dict(rejection_reasons),
        "representative_cases": [{
            "name": case["name"], "description": case["description"],
            "rollout_id": case["rollout"]["rollout_id"],
            "episode_id": case["rollout"]["episode_id"],
            "maneuver": case["rollout"]["maneuver_type"],
            "admitted": case["rollout"]["admitted_as_training_label"],
            "grid": episode_grid(case["episode"]),
            "rejection_reasons": case["rollout"]["rejection_reasons"],
        } for case in cases],
    }
    (root / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    lines = [
        "# Scale v1 expert-data audit", "",
        "## 结论", "",
        f"规模化网格已完成 {summary['episodes']}/{manifest['grid_episode_count']} 个 episode，"
        f"共 {summary['rollouts']} 个 rollout；{summary['admitted_rollouts']} 个通过闭环准入，"
        f"保留 {summary['accepted_solutions']} 条训练标签。完整结构与语义检查："
        f"**{'通过' if validation['passed'] else '失败'}**。", "",
        f"- 全部候选标签：{validation['solutions_total']}；有效标签：{summary['accepted_solutions']}。",
        f"- 唯一 planning sample：{validation['unique_planning_samples']}；存在多解的 planning sample："
        f"{validation['multi_solution_planning_samples']}。",
        f"- 拒绝 rollout：{summary['rejected_rollouts']}；轨迹去重：{summary['duplicates']}。", "",
        "## 方案分布", "",
        "| Maneuver | Rollouts | Admitted | Accepted solutions |",
        "|---|---:|---:|---:|",
    ]
    for row in by_maneuver:
        lines.append(f"| {row['maneuver']} | {row['rollouts']} | {row['admitted_rollouts']} | "
                     f"{row['accepted_solutions']} |")
    lines.extend(["", "## 关键条件覆盖", "", "### Initial speed (m/s)", ""])
    lines.extend(markdown_table(summary["by_speed"], "speed"))
    lines.extend(["", "### OCD internal MF5.2 peak scale", ""])
    lines.extend(markdown_table(summary["by_scale"], "scale"))
    lines.extend(["", "## Episode 有效方案覆盖", ""])
    for key, count in sorted(coverage.items()):
        lines.append(f"- `{', '.join(key) if key else 'no admitted maneuver'}`: {count} episodes")
    lines.extend(["", "## 拒绝原因", ""])
    for reason, count in rejection_reasons.most_common():
        lines.append(f"- `{reason}`: {count}")
    lines.extend(["", "## 典型工况", "",
                  "![Representative rollouts](typical_rollouts.png)", ""])
    for case in summary["representative_cases"]:
        grid = case["grid"]
        lines.append(
            f"- **{case['name']}** (`{case['rollout_id']}`): {case['maneuver']}, "
            f"v={grid['speed']} m/s, scale={grid['scale']}, obstacle offsets="
            f"({grid['longitudinal']}, {grid['lateral']}) m, "
            f"{'admitted' if case['admitted'] else 'rejected: ' + ', '.join(case['rejection_reasons'])}."
        )
    animation_names = [case["name"] for case in cases]
    lines.extend(["", "动画展示每个仿真时刻最近一次有效的未来参考轨迹，不会将不同重规划周期的"
                  "参考点拼接成一条固定轨迹：", "",
                  *[f"- [{name}](typical_{name}.gif)" for name in animation_names], "",
                  "## 限制与后续", "",
                  f"- 当前分片用于补充 `pass_{args.profile}`，正式训练前需要与其他方案按 episode、"
                  "方案与条件平衡采样。",
                  f"- 当前 {summary['episodes']} 个 episode 均来自同一个原始 nuPlan 场景，只能验证"
                  "采集链路和条件响应，"
                  "不能用于估计跨场景泛化。",
                  "- 后续数据划分应按原始 scenario/log 分组，而不只按 episode 分组。", ""])
    (root / "AUDIT_REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"report": str((root / 'AUDIT_REPORT.md').resolve()),
                      "plot": str((root / 'typical_rollouts.png').resolve()),
                      "validation_passed": validation["passed"],
                      "representative_rollouts": [case["rollout"]["rollout_id"] for case in cases]},
                     indent=2))


if __name__ == "__main__":
    main()
