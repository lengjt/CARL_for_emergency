#!/usr/bin/env python3
"""Run official-vs-SFT checkpoints through the existing identical LQR + OCD chain."""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from shapely.affinity import rotate, translate
from shapely.geometry import box
from flow_sft.index import sha256


def inference_checkpoint(checkpoint: Path, output_root: Path, prefer_ema: bool) -> Path:
    if not prefer_ema:
        return checkpoint
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "ema_state_dict" not in payload:
        raise RuntimeError(f"SFT checkpoint has no ema_state_dict: {checkpoint}")
    exported = output_root / "sft_nodyn_ema_inference.pth"
    # The existing audited closed-loop adapter loads the `model` field with
    # enable_ema=False. Export EMA there without touching upstream.
    torch.save({"model": payload["ema_state_dict"]}, exported)
    return exported


def run_variant(
    base: dict, checkpoint: Path, name: str, output_root: Path, runner: Path, prefer_ema: bool = False
) -> dict:
    config = json.loads(json.dumps(base))
    result_dir = output_root / name
    selected_checkpoint = inference_checkpoint(checkpoint, output_root, prefer_ema)
    config["project"]["checkpoint"] = str(selected_checkpoint.resolve())
    config["project"]["results_dir"] = str(result_dir.resolve())
    config_path = output_root / f"{name}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    subprocess.run([str(Path("01_flow_planner/.venv/bin/python")), str(runner), "--config", str(config_path)], check=True)
    run_dir = result_dir / "obstacle"
    summary = json.loads((run_dir / "summary.json").read_text())
    summary["comparison_metrics"] = summarize_run(run_dir, base)
    return summary


def _oriented_box(center_x: float, center_y: float, heading: float, length: float, width: float):
    polygon = box(-length / 2, -width / 2, length / 2, width / 2)
    return translate(rotate(polygon, heading, origin=(0, 0), use_radians=True), center_x, center_y)


def summarize_run(run_dir: Path, config: dict) -> dict:
    with (run_dir / "ego_states.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    obstacle = json.loads((run_dir / "obstacle_geometry.json").read_text())
    obstacle_shape = _oriented_box(
        obstacle["center_x_m"], obstacle["center_y_m"], obstacle["heading_rad"],
        obstacle["length_m"], obstacle["width_m"],
    )
    vehicle = {"length": 5.176, "width": 2.297, "rear_to_center": 1.461}
    clearances = []
    for row in rows:
        heading = float(row["heading_rad"])
        center_x = float(row["rear_axle_x_m"]) + vehicle["rear_to_center"] * math.cos(heading)
        center_y = float(row["rear_axle_y_m"]) + vehicle["rear_to_center"] * math.sin(heading)
        footprint = _oriented_box(center_x, center_y, heading, vehicle["length"], vehicle["width"])
        clearances.append(footprint.distance(obstacle_shape))
    reference = np.load(run_dir / "reference_trajectories_global.npz")["trajectories"]
    actual_xy = np.asarray([[float(row["rear_axle_x_m"]), float(row["rear_axle_y_m"])] for row in rows])
    actual_heading = np.asarray([float(row["heading_rad"]) for row in rows])
    count = min(len(rows) - 1, len(reference))
    # Saved interpolated trajectories include the query state at index 0; index 1 is the 0.1 s target.
    target_xy = reference[:count, 1, 1:3]
    target_heading = reference[:count, 1, 3]
    tracking_position = np.linalg.norm(actual_xy[1 : count + 1] - target_xy, axis=-1)
    tracking_heading = np.abs(
        np.arctan2(np.sin(actual_heading[1 : count + 1] - target_heading),
                   np.cos(actual_heading[1 : count + 1] - target_heading))
    )
    initial = rows[0]
    c0, s0 = math.cos(float(initial["heading_rad"])), math.sin(float(initial["heading_rad"]))
    obstacle_progress = c0 * (obstacle["center_x_m"] - float(initial["rear_axle_x_m"])) + s0 * (
        obstacle["center_y_m"] - float(initial["rear_axle_y_m"])
    )
    final_progress = c0 * (float(rows[-1]["rear_axle_x_m"]) - float(initial["rear_axle_x_m"])) + s0 * (
        float(rows[-1]["rear_axle_y_m"]) - float(initial["rear_axle_y_m"])
    )
    speeds = np.asarray([float(row["speed_mps"]) for row in rows])
    return {
        "collision": any(int(row["obstacle_collision"]) for row in rows),
        "road_departure_before_pass": any(
            int(row["three_lane_check_active"]) and float(row["three_lane_margin_m"]) < 0 for row in rows
        ),
        "passed_obstacle": bool(final_progress > obstacle_progress + 0.5 * (vehicle["length"] + obstacle["length_m"])),
        "safe_stop_completed": bool(speeds[-1] < 0.2 and speeds.min() < 0.1),
        "minimum_safety_clearance_m": float(min(clearances)),
        "minimum_speed_mps": float(speeds.min()),
        "maximum_speed_mps": float(speeds.max()),
        "final_speed_mps": float(speeds[-1]),
        "tracking_position_rmse_m": float(np.sqrt(np.mean(tracking_position**2))),
        "tracking_heading_rmse_rad": float(np.sqrt(np.mean(tracking_heading**2))),
        "actual_dynamics": {
            "max_abs_lateral_velocity_mps": max(abs(float(row["rear_axle_vy_mps"])) for row in rows),
            "max_abs_yaw_rate_radps": max(abs(float(row["yaw_rate_radps"])) for row in rows),
            "max_abs_tire_steering_angle_rad": max(abs(float(row["tire_steering_angle_rad"])) for row in rows),
        },
        "ocd_internal_peak_scale": float(config["simulation"]["ocd_internal_peak_scale"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-checkpoint", type=Path, required=True)
    parser.add_argument("--official-checkpoint", type=Path, default=Path("01_flow_planner/checkpoints/model.pth"))
    parser.add_argument("--scenario-config", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("08_flow_planner_sft/runs/closed_loop"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; representative LQR + OCD comparison was not run")
    configs = args.scenario_config or [Path("04_nuplan_static_obstacle/config_three_lane_flow_ocd.yaml")]
    runner = Path("08_flow_planner_sft/scripts/run_closed_loop_case.py").resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparisons = []
    for case_index, config_path in enumerate(configs):
        base = yaml.safe_load(config_path.read_text())
        official = run_variant(base, args.official_checkpoint, f"case_{case_index}_official", args.output_dir, runner)
        sft = run_variant(
            base, args.sft_checkpoint, f"case_{case_index}_sft_nodyn", args.output_dir, runner, prefer_ema=True
        )
        comparisons.append(
            {"case": str(config_path), "official": official["comparison_metrics"],
             "sft_nodyn": sft["comparison_metrics"],
             "official_checkpoint_sha256": official["checkpoint_sha256"],
             "sft_ema_inference_checkpoint_sha256": sft["checkpoint_sha256"]}
        )
    report = {"chain": "Flow Planner -> unchanged nuPlan LQR -> OCD double-track MF5.2", "comparisons": comparisons,
              "sft_training_checkpoint": str(args.sft_checkpoint),
              "sft_training_checkpoint_sha256": sha256(args.sft_checkpoint)}
    (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
