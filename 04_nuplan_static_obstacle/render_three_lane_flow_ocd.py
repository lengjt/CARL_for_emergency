#!/usr/bin/env python3
"""Render the traffic-free three-lane Flow Planner/LQR/OCD experiment."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
import numpy as np

from run_experiment import build_scenario, load_config, make_obstacle
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.maps.maps_datatypes import SemanticMapLayer

CONFIG = HERE / "config_three_lane_flow_ocd.yaml"
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def read_rows(path: Path) -> list[dict]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main(config_path: Path = CONFIG) -> None:
    config = load_config(config_path.resolve())
    out = Path(config["project"]["results_dir"])
    result = out / "obstacle"
    rows = read_rows(result / "ego_states.csv")
    summary = json.loads((result / "summary.json").read_text())
    references = np.load(result / "reference_trajectories_global.npz")["trajectories"]
    scenario, _ = build_scenario(config)

    x = np.asarray([float(row["rear_axle_x_m"]) for row in rows])
    y = np.asarray([float(row["rear_axle_y_m"]) for row in rows])
    heading = np.asarray([float(row["heading_rad"]) for row in rows])
    speed = np.asarray([float(row["speed_mps"]) for row in rows])
    times = np.asarray([float(row["time_s"]) for row in rows])
    collision = np.maximum.accumulate([int(row["obstacle_collision"]) for row in rows]).astype(bool)
    margin = np.asarray([float(row["three_lane_margin_m"]) for row in rows])
    initial_xy = np.asarray([x[0], y[0]])
    initial_heading = heading[0]
    rotation = np.asarray([
        [math.cos(initial_heading), -math.sin(initial_heading)],
        [math.sin(initial_heading), math.cos(initial_heading)],
    ])

    def local(points):
        return (np.asarray(points, dtype=float) - initial_xy) @ rotation

    actual = local(np.column_stack([x, y]))
    world_min = np.column_stack([x, y]).min(axis=0)
    world_max = np.column_stack([x, y]).max(axis=0)
    center = (world_min + world_max) / 2
    radius = max(120.0, float(np.linalg.norm(world_max - world_min) / 2 + 80))
    layers = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
    nearby = scenario.map_api.get_proximal_map_objects(Point2D(*center), radius, layers)
    lane_polygons, lane_centers = [], []
    for layer in layers:
        for lane in nearby[layer]:
            lane_polygons.append(local(lane.polygon.exterior.coords))
            lane_centers.append(local([[point.x, point.y] for point in lane.baseline_path.discrete_path]))
    configured = [
        local(scenario.map_api.get_map_object(lane_id, SemanticMapLayer.LANE).polygon.exterior.coords)
        for lane_id in config["road"]["same_direction_lane_ids"]
    ]
    obstacle = make_obstacle(scenario.initial_ego_state, config["obstacle"], scenario.start_time.time_us)
    obstacle_polygon = local(obstacle.box.geometry.exterior.coords)

    fig, ax = plt.subplots(figsize=(12, 5.6), dpi=120)
    fig.subplots_adjust(left=.07, right=.98, bottom=.18, top=.86)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#e8ecef")
    ax.add_collection(PolyCollection(lane_polygons, facecolors="#fcfcfc", edgecolors="#c5cbd1", linewidths=.55))
    ax.add_collection(LineCollection(lane_centers, colors="#c3cbd2", linewidths=.5, linestyles="dashed"))
    ax.add_collection(PolyCollection(configured, facecolors="#dbeafe", edgecolors="#60a5fa", linewidths=1.4, alpha=.52))
    ax.add_collection(PolyCollection([obstacle_polygon], facecolors="#dc2626", edgecolors="#7f1d1d", linewidths=1.5, zorder=8))
    ego_patch = PolyCollection([], facecolors="#2563eb", edgecolors="#173b78", linewidths=1.2, zorder=9)
    ax.add_collection(ego_patch)
    driven, = ax.plot([], [], color="#2563eb", lw=2.6, zorder=6)
    planned, = ax.plot([], [], color="#00a6ad", lw=2.3, zorder=7)
    status = ax.text(
        .018, .97, "", transform=ax.transAxes, va="top", fontsize=10.2,
        bbox=dict(facecolor="white", alpha=.94, edgecolor="#cbd5e1"), zorder=10,
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("沿初始航向距离 (m)")
    ax.set_ylabel("横向距离 (m)")
    fig.suptitle(
        "真实 nuPlan 三车道场景：官方 Flow Planner → 官方 LQR → OCD\n"
        "移除全部背景交通，仅保留一个静止车辆障碍",
        fontsize=13,
    )
    fig.legend(
        handles=[
            Line2D([], [], color="#00a6ad", lw=3, label="当前周期未来参考轨迹"),
            Line2D([], [], color="#2563eb", lw=3, label="OCD 实际轨迹"),
            Line2D([], [], color="#60a5fa", lw=7, alpha=.55, label="筛选出的三条同向车道"),
            Line2D([], [], color="#dc2626", lw=8, label="静止车辆障碍"),
        ],
        loc="lower center", bbox_to_anchor=(.5, .035), ncol=4, frameon=False, fontsize=9,
    )
    vehicle = scenario.ego_vehicle_parameters

    def update(index):
        footprint = CarFootprint.build_from_rear_axle(
            StateSE2(x[index], y[index], heading[index]), vehicle
        )
        ego_patch.set_verts([local(footprint.geometry.exterior.coords)])
        driven.set_data(actual[:index + 1, 0], actual[:index + 1, 1])
        future = local(references[index, :, 1:3])
        planned.set_data(future[:, 0], future[:, 1])
        cx, cy = actual[index]
        ax.set_xlim(cx - 18, cx + 70)
        ax.set_ylim(cy - 15, cy + 15)
        status.set_text(
            f"t = {times[index]:4.1f} s    实际速度 = {speed[index]:4.1f} m/s\n"
            f"碰撞: {'是' if collision[index] else '否'}    "
            f"三车道边界余量 = {margin[index]:.2f} m\n"
            f"模型输入中的障碍: {'已确认' if summary['obstacle_seen_in_all_model_input_calls'] else '异常'}"
        )
        status.set_color("#b91c1c" if collision[index] else "#111827")
        return ego_patch, driven, planned, status

    indices = list(range(0, len(rows), 2))
    animation = FuncAnimation(fig, update, frames=indices, interval=200, blit=False)
    mp4 = None
    if shutil.which("ffmpeg"):
        mp4 = out / "three_lane_flow_lqr_ocd.mp4"
        animation.save(mp4, writer=FFMpegWriter(fps=5, bitrate=2500))
    gif = out / "three_lane_flow_lqr_ocd.gif"
    animation.save(gif, writer=PillowWriter(fps=5))
    update(min(range(len(rows)), key=lambda i: abs(times[i] - 4.0)))
    preview = out / "three_lane_flow_lqr_ocd_preview.png"
    fig.savefig(preview, dpi=150)
    plt.close(fig)
    print(json.dumps({"mp4": str(mp4) if mp4 else None, "gif": str(gif), "preview": str(preview)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    main(args.config)
