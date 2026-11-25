#!/usr/bin/env python3
"""Audit the completed traffic-free three-lane expert scan."""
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
DEFAULT_DATASET = HERE / "outputs/three_lane_scale_v1/dataset"
MANEUVERS = ("safe_stop", "pass_left", "pass_right")
COLORS = {"safe_stop": "#2563eb", "pass_left": "#16a34a", "pass_right": "#ea580c"}


def load_dataset(root: Path) -> tuple[dict, dict[str, dict]]:
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    episodes = {
        episode_id: json.loads((root / "episodes" / episode_id / "episode.json").read_text())
        for episode_id in manifest["episode_ids"]
    }
    return manifest, episodes


def group_rollouts(manifest: dict, episodes: dict[str, dict], key: str) -> list[dict]:
    buckets: dict[object, list[dict]] = defaultdict(list)
    for rollout in manifest["rollouts"]:
        buckets[episodes[rollout["episode_id"]]["grid"][key]].append(rollout)
    rows = []
    def sort_key(item):
        value = item[0]
        return (0, float(value)) if isinstance(value, (int, float)) else (1, str(value))

    for value, rollouts in sorted(buckets.items(), key=sort_key):
        rows.append({
            "value": value,
            "rollouts": len(rollouts),
            "admitted_rollouts": sum(item["admitted_as_training_label"] for item in rollouts),
            "accepted_solutions": sum(
                item.get("solution_count", 0) for item in rollouts
                if item["admitted_as_training_label"]
            ),
        })
    return rows


def build_summary(manifest: dict, episodes: dict[str, dict]) -> dict:
    rollouts = manifest["rollouts"]
    by_maneuver = {}
    for maneuver in MANEUVERS:
        items = [item for item in rollouts if item["maneuver_type"] == maneuver]
        by_maneuver[maneuver] = {
            "rollouts": len(items),
            "admitted_rollouts": sum(item["admitted_as_training_label"] for item in items),
            "accepted_solutions": sum(
                item.get("solution_count", 0) for item in items
                if item["admitted_as_training_label"]
            ),
        }
    reasons = Counter(
        reason for item in rollouts for reason in item.get("rejection_reasons", [])
    )
    solver_attempts = sum(item.get("solver", {}).get("attempts", 0) for item in rollouts)
    solver_failures = sum(item.get("solver", {}).get("failures", 0) for item in rollouts)
    return {
        "dataset_name": manifest.get("dataset_name"),
        "episodes": len(episodes),
        "rollouts": len(rollouts),
        "admitted_rollouts": sum(item["admitted_as_training_label"] for item in rollouts),
        "rejected_rollouts": sum(not item["admitted_as_training_label"] for item in rollouts),
        "accepted_solutions": len(manifest["accepted_solution_ids"]),
        "duplicate_solutions": len(manifest.get("duplicate_solutions", [])),
        "by_maneuver": by_maneuver,
        "rejection_reasons": dict(sorted(reasons.items())),
        "solver": {
            "attempts": solver_attempts,
            "failures": solver_failures,
            "failure_rate": solver_failures / solver_attempts if solver_attempts else None,
        },
        "coverage": {
            key: group_rollouts(manifest, episodes, key)
            for key in (
                "phase", "initial_lane_role", "initial_speed_mps",
                "ocd_internal_mf52_peak_scale", "obstacle_distance_m",
                "obstacle_lateral_offset_m",
            )
        },
    }


def plot_coverage(summary: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=180)
    dimensions = [
        ("initial_lane_role", "Initial lane"),
        ("initial_speed_mps", "Initial speed (m/s)"),
        ("ocd_internal_mf52_peak_scale", "MF52 peak scale"),
    ]
    for ax, (key, title) in zip(axes, dimensions):
        rows = summary["coverage"][key]
        labels = [str(row["value"]) for row in rows]
        x = np.arange(len(labels))
        width = 0.23
        for offset, maneuver in enumerate(MANEUVERS):
            values = []
            for row in rows:
                # Every bucket is balanced by maneuver in this scan.
                total = row["rollouts"] / len(MANEUVERS)
                admitted = summary["_admitted_by_dimension"][key][str(row["value"])].get(maneuver, 0)
                values.append(admitted / total if total else 0.0)
            ax.bar(x + (offset - 1) * width, values, width, color=COLORS[maneuver], label=maneuver)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.set_ylabel("Admitted rollout rate")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, loc="lower center")
    fig.suptitle("Three-lane expert scan: closed-loop admission coverage")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def choose_representatives(manifest: dict, episodes: dict[str, dict]) -> list[dict]:
    desired = [("left", "pass_right"), ("center", "pass_left"), ("center", "pass_right"),
               ("right", "pass_left")]
    chosen = []
    for lane, maneuver in desired:
        matches = [item for item in manifest["rollouts"] if item["maneuver_type"] == maneuver
                   and item["admitted_as_training_label"]
                   and episodes[item["episode_id"]]["grid"]["initial_lane_role"] == lane]
        if not matches:
            continue
        matches.sort(key=lambda item: (
            abs(episodes[item["episode_id"]]["grid"]["initial_speed_mps"] - 12.5),
            abs(episodes[item["episode_id"]]["grid"]["obstacle_distance_m"] - 50.0),
            -item.get("solution_count", 0),
        ))
        chosen.append(matches[0])
    return chosen


def plot_representatives(root: Path, manifest: dict, episodes: dict[str, dict], output: Path) -> None:
    selected = choose_representatives(manifest, episodes)
    if not selected:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=180, sharex=True, sharey=True)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, rollout in zip(axes.flat, selected):
        ax.set_visible(True)
        episode = episodes[rollout["episode_id"]]
        directory = root / "rollouts" / rollout["rollout_id"]
        references = np.load(directory / "reference_solutions.npz")["reference_global"]
        executed = np.load(directory / "executed_trajectory.npz")
        columns = [str(item) for item in executed["columns"]]
        actual = to_initial_frame(
            executed["trajectory"][:, [columns.index("rear_axle_x_m"), columns.index("rear_axle_y_m")]],
            episode["initial_ego_state"],
        )
        for reference in references:
            local = to_initial_frame(reference[:, 1:3], episode["initial_ego_state"])
            ax.plot(local[:, 0], local[:, 1], color="#38bdf8", alpha=0.18, linewidth=1)
        ax.plot(actual[:, 0], actual[:, 1], color="#111827", linewidth=2.5)
        polygon = obstacle_polygon(episode["obstacles"][0], episode["initial_ego_state"])
        ax.add_patch(Polygon(polygon, closed=True, facecolor="#f97316", edgecolor="#9a3412", alpha=0.8))
        grid = episode["grid"]
        ax.set_title(
            f"{grid['initial_lane_role']} lane / {rollout['maneuver_type']}\n"
            f"v={grid['initial_speed_mps']:g}, scale={grid['ocd_internal_mf52_peak_scale']:g}, "
            f"d={grid['obstacle_distance_m']:g}, lat={grid['obstacle_lateral_offset_m']:+g}"
        )
        ax.grid(alpha=0.2)
        ax.set_xlim(-3, 90)
        ax.set_ylim(-8, 8)
    for ax in axes[-1]:
        ax.set_xlabel("Forward from initial rear axle (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Lateral, left positive (m)")
    fig.legend(handles=[
        Line2D([], [], color="#38bdf8", label="Replanned expert references"),
        Line2D([], [], color="#111827", linewidth=2.5, label="LQR + OCD execution"),
    ], loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Representative admitted expert trajectories")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    root = args.dataset.resolve()
    manifest, episodes = load_dataset(root)
    summary = build_summary(manifest, episodes)
    admitted_by_dimension = {}
    for key in ("initial_lane_role", "initial_speed_mps", "ocd_internal_mf52_peak_scale"):
        admitted_by_dimension[key] = defaultdict(lambda: Counter())
        for rollout in manifest["rollouts"]:
            if rollout["admitted_as_training_label"]:
                value = str(episodes[rollout["episode_id"]]["grid"][key])
                admitted_by_dimension[key][value][rollout["maneuver_type"]] += 1
    summary["_admitted_by_dimension"] = {
        key: {value: dict(counts) for value, counts in buckets.items()}
        for key, buckets in admitted_by_dimension.items()
    }
    audit = root.parent / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    plot_coverage(summary, audit / "coverage_summary.png")
    plot_representatives(root, manifest, episodes, audit / "representative_trajectories.png")
    summary.pop("_admitted_by_dimension")
    (audit / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# Three-lane scale collection audit", "",
        f"- Episodes: {summary['episodes']}",
        f"- Rollouts: {summary['rollouts']}",
        f"- Admitted rollouts: {summary['admitted_rollouts']}",
        f"- Accepted reference solutions: {summary['accepted_solutions']}",
        f"- Duplicate reference solutions removed: {summary['duplicate_solutions']}",
        f"- Solver failures / attempts: {summary['solver']['failures']} / {summary['solver']['attempts']}",
        "", "## Maneuvers", "", "| Maneuver | Rollouts | Admitted | Accepted references |",
        "|---|---:|---:|---:|",
    ]
    for maneuver, row in summary["by_maneuver"].items():
        lines.append(f"| {maneuver} | {row['rollouts']} | {row['admitted_rollouts']} | {row['accepted_solutions']} |")
    lines += ["", "## Rejection reasons", ""]
    lines.extend(f"- {reason}: {count}" for reason, count in summary["rejection_reasons"].items())
    (audit / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({key: summary[key] for key in (
        "episodes", "rollouts", "admitted_rollouts", "accepted_solutions",
        "duplicate_solutions", "rejection_reasons", "solver",
    )}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
