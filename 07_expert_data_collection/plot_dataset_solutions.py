#!/usr/bin/env python3
"""Plot every admitted expert reference in one initial-episode coordinate frame."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np


HERE = Path(__file__).resolve().parent


def to_initial_frame(points, initial):
    delta = np.asarray(points, dtype=float) - np.asarray([
        initial["rear_axle_x_m"], initial["rear_axle_y_m"]])
    c, s = math.cos(initial["heading_rad"]), math.sin(initial["heading_rad"])
    return np.column_stack((c * delta[:, 0] + s * delta[:, 1],
                            -s * delta[:, 0] + c * delta[:, 1]))


def obstacle_polygon(obstacle, initial):
    half_l, half_w = obstacle["length_m"] / 2, obstacle["width_m"] / 2
    corners = np.asarray([[half_l, half_w], [half_l, -half_w],
                          [-half_l, -half_w], [-half_l, half_w]])
    heading = obstacle["heading_rad"]
    c, s = math.cos(heading), math.sin(heading)
    world = corners @ np.asarray([[c, s], [-s, c]]) + np.asarray([
        obstacle["center_x_m"], obstacle["center_y_m"]])
    return to_initial_frame(world, initial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "outputs/scale_v1/dataset")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.dataset.resolve()
    output = args.output or root / "all_admitted_solutions.png"
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    accepted = set(manifest["accepted_solution_ids"])
    episodes = {
        episode_id: json.loads((root / "episodes" / episode_id / "episode.json").read_text())
        for episode_id in manifest["episode_ids"]
    }
    def obstacle_lateral(episode):
        return episode.get("grid", {}).get("obstacle_lateral_offsets_m", 0.0)

    ordered = sorted(episodes, key=lambda item: obstacle_lateral(episodes[item]))
    colors = dict(zip(ordered, ["#2563eb", "#16a34a", "#ea580c", "#7c3aed"]))
    line_styles = {"safe_stop": "--", "pass_right": "-", "pass_left": ":"}
    counts, handles = {}, []
    fig, ax = plt.subplots(figsize=(13, 6.4), dpi=180)
    for rollout in manifest["rollouts"]:
        directory = root / "rollouts" / rollout["rollout_id"]
        labels_path = directory / "reference_solutions.npz"
        if not labels_path.is_file():
            continue
        arrays = np.load(labels_path)
        episode_id, maneuver = rollout["episode_id"], rollout["maneuver_type"]
        episode, color = episodes[episode_id], colors[episode_id]
        key = (episode_id, maneuver)
        for solution_id, reference in zip(arrays["solution_ids"], arrays["reference_global"]):
            if str(solution_id) not in accepted:
                continue
            local = to_initial_frame(reference[:, 1:3], episode["initial_ego_state"])
            ax.plot(local[:, 0], local[:, 1], color=color, linestyle=line_styles[maneuver],
                    linewidth=1.15, alpha=0.34 if maneuver.startswith("pass") else 0.68)
            ax.scatter(local[0, 0], local[0, 1], color=color, s=5, alpha=0.45, zorder=3)
            counts[key] = counts.get(key, 0) + 1
    for episode_id in ordered:
        episode, color = episodes[episode_id], colors[episode_id]
        polygon = obstacle_polygon(episode["obstacles"][0], episode["initial_ego_state"])
        ax.add_patch(Polygon(polygon, closed=True, facecolor=color, edgecolor=color,
                             alpha=0.16, linewidth=1.5, hatch="//"))
        lateral = obstacle_lateral(episode)
        for maneuver in ("safe_stop", "pass_left", "pass_right"):
            count = counts.get((episode_id, maneuver), 0)
            if count:
                scene = episode.get("scene_variant", {}).get("name")
                prefix = scene if scene else f"obstacle lateral {lateral:+.2f} m"
                handles.append(Line2D([], [], color=color, linestyle=line_styles[maneuver], linewidth=2,
                                      label=f"{prefix} | {maneuver} ({count})"))
    ax.axhline(0, color="#64748b", linewidth=0.8, alpha=0.35)
    ax.set(xlabel="Forward from episode initial rear axle (m)",
           ylabel="Lateral, left positive (m)",
           title=f"All admitted expert references | {len(accepted)} solutions across {len(episodes)} episodes")
    ax.grid(alpha=0.18)
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8)
    ax.set_xlim(-3, 112)
    ax.set_ylim(-7, 7)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    print(json.dumps({"output": str(output.resolve()), "solutions": len(accepted),
                      "episodes": len(episodes), "counts": {f"{a}:{b}": n for (a, b), n in counts.items()}},
                     indent=2))


if __name__ == "__main__":
    main()
