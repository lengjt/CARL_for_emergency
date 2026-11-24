#!/usr/bin/env python3
"""Render one expert rollout with its current future reference and OCD execution."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon as PolygonPatch
import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / name) for name in (
    "04_nuplan_static_obstacle", "05_nuplan_ocd_comparison", "06_optimal_control_expert",
)]

from run_official_interplan import build_scenario, stopped_vehicle_poses  # noqa: E402
from run_comparison import apply_initial_speed_override  # noqa: E402
from expert_optimizer import SceneGeometry  # noqa: E402
from nuplan.common.actor_state.car_footprint import CarFootprint  # noqa: E402
from nuplan.common.actor_state.oriented_box import OrientedBox  # noqa: E402
from nuplan.common.actor_state.state_representation import StateSE2  # noqa: E402


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "outputs/scale_v1/dataset")
    parser.add_argument("--raw-root", type=Path, default=HERE / "outputs/scale_v1/raw_runs")
    parser.add_argument("--rollout-id", default="rollout_db64303a07729193")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset, raw = args.dataset.resolve(), args.raw_root.resolve() / args.rollout_id
    rollout = json.loads((dataset / "rollouts" / args.rollout_id / "rollout.json").read_text())
    episode = json.loads((dataset / "episodes" / rollout["episode_id"] / "episode.json").read_text())
    override = episode["grid"]["stopped_vehicle_override"]
    scenario, _ = build_scenario(episode["scenario"]["modified_token"], override)
    apply_initial_speed_override(scenario, episode["grid"]["initial_speeds_mps"])
    geometry = SceneGeometry(scenario, stopped_vehicle_poses(scenario)[0])
    rows, calls = read_csv(raw / "ego_states.csv"), read_csv(raw / "planner_call_log.csv")
    references = np.load(raw / "reference_trajectories_detailed_global.npz")["trajectories"]
    actual = geometry.world_to_local(np.asarray([
        [float(row["rear_axle_x_m"]), float(row["rear_axle_y_m"])] for row in rows]))

    obstacle = episode["obstacles"][0]
    obstacle_box = OrientedBox(
        StateSE2(obstacle["center_x_m"], obstacle["center_y_m"], obstacle["heading_rad"]),
        obstacle["length_m"], obstacle["width_m"], 1.5)
    obstacle_polygon = geometry.world_to_local(np.asarray(obstacle_box.geometry.exterior.coords))
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=110)
    boundary = geometry.route_polygon_local.boundary
    lines = list(boundary.geoms) if hasattr(boundary, "geoms") else [boundary]
    for line in lines:
        coordinates = np.asarray(line.coords)
        ax.plot(coordinates[:, 0], coordinates[:, 1], color="#94a3b8", linewidth=0.9)
    ax.add_patch(PolygonPatch(obstacle_polygon, facecolor="#dc2626", edgecolor="#7f1d1d",
                              alpha=0.9, zorder=5))
    driven, = ax.plot([], [], color="#16a34a", linewidth=2.8, label="Executed by LQR + OCD")
    planned, = ax.plot([], [], color="#06b6d4", linewidth=2.2, label="Current future reference")
    ego_patch = PolygonPatch(np.zeros((5, 2)), facecolor="#22c55e", edgecolor="#052e16", zorder=7)
    ax.add_patch(ego_patch)
    status = ax.text(0.015, 0.97, "", transform=ax.transAxes, va="top", fontsize=10,
                     bbox=dict(facecolor="white", alpha=0.9, edgecolor="none"), zorder=9)
    grid = episode["grid"]
    verdict = "admitted" if rollout["admitted_as_training_label"] else "rejected"
    ax.set(
        xlabel="Forward from initial rear axle (m)",
        ylabel="Lateral, left positive (m)",
        title=(
            f"{grid['initial_speeds_mps']:g} m/s | peak scale "
            f"{grid['ocd_internal_mf52_peak_scales']:g} | obstacle "
            f"(long {grid['obstacle_longitudinal_offsets_m']:+g} m, "
            f"lat {grid['obstacle_lateral_offsets_m']:+g} m)\n"
            f"expert {rollout['maneuver_type']} → LQR → OCD | {verdict}"
        ),
    )
    ax.grid(alpha=0.18); ax.legend(loc="lower right", frameon=False)

    def update(index):
        row = rows[index]
        driven.set_data(actual[:index + 1, 0], actual[:index + 1, 1])
        future = geometry.world_to_local(references[index, :, 1:3])
        planned.set_data(future[:, 0], future[:, 1])
        footprint = CarFootprint.build_from_rear_axle(
            StateSE2(float(row["rear_axle_x_m"]), float(row["rear_axle_y_m"]), float(row["heading_rad"])),
            scenario.ego_vehicle_parameters)
        ego_patch.set_xy(geometry.world_to_local(np.asarray(footprint.geometry.exterior.coords)))
        center = actual[index]
        ax.set_xlim(center[0] - 16, center[0] + 55); ax.set_ylim(-7, 6)
        status.set_text(
            f"t = {float(row['time_s']):4.1f} s   speed = {float(row['speed_mps']):4.2f} m/s\n"
            f"new solve: {calls[index]['replanned']}   reference age = {float(calls[index]['reference_age_s']):.2f} s\n"
            f"collision: {'YES' if int(row['obstacle_collision']) else 'no'}   off-road: "
            f"{'YES' if int(row['off_route_road']) else 'no'}")
        return driven, planned, ego_patch, status

    frames = list(range(0, len(rows), 2))
    animation = FuncAnimation(fig, update, frames=frames, interval=200, blit=False)
    output = args.output or dataset / "obstacle_lateral_0_pass_right.gif"
    output.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output, writer=PillowWriter(fps=5))
    plt.close(fig)
    print(json.dumps({"output": str(output.resolve()), "frames": len(frames), "fps": 5}, indent=2))


if __name__ == "__main__":
    main()
