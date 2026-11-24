#!/usr/bin/env python3
"""Expert dataset v2: episode, planning input, trajectory solution, and validation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2


CONTRACT_VERSION = "expert_dataset_v2"
QUERY_STATE_COLUMNS = [
    "rear_axle_x_m", "rear_axle_y_m", "heading_rad", "rear_axle_vx_mps",
    "rear_axle_vy_mps", "yaw_rate_radps", "tire_steering_angle_rad",
]
DYNAMICS_CONDITION_COLUMNS = [
    "longitudinal_velocity_mps", "lateral_velocity_mps", "yaw_rate_radps",
    "tire_steering_angle_rad", "ocd_internal_mf52_peak_scale",
]
REFERENCE_COLUMNS_LOCAL = [
    "relative_time_s", "rear_axle_x_m", "rear_axle_y_m", "heading_rad", "speed_mps",
    "acceleration_mps2", "tire_steering_angle_rad", "yaw_rate_radps",
]
REFERENCE_COLUMNS_GLOBAL = [
    "timestamp_us", "rear_axle_x_m", "rear_axle_y_m", "heading_rad", "speed_mps",
    "acceleration_mps2", "tire_steering_angle_rad", "yaw_rate_radps",
]
EXECUTED_COLUMNS = [
    "relative_time_s", "timestamp_us", "rear_axle_x_m", "rear_axle_y_m", "heading_rad",
    "speed_mps", "rear_axle_vx_mps", "rear_axle_vy_mps", "yaw_rate_radps",
    "tire_steering_angle_rad", "road_margin_m", "obstacle_collision", "off_route_road",
]


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def stable_id(prefix: str, payload: Any, length: int = 16) -> str:
    canonical = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"{prefix}_{hashlib.sha256(canonical.encode()).hexdigest()[:length]}"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_episode(scenario: Any, geometry: Any, config: dict[str, Any]) -> dict[str, Any]:
    ego = scenario.initial_ego_state
    vehicle = scenario.ego_vehicle_parameters
    obstacle_world = geometry.local_to_world(np.asarray([[geometry.obstacle_x, geometry.obstacle_y]]))[0]
    return {
        "contract_version": CONTRACT_VERSION,
        "scenario": {
            "modified_token": config["scenario_token"], "base_token": scenario.token,
            "scenario_type": scenario.scenario_type, "map_name": scenario.map_api.map_name,
            "route_roadblock_ids": list(scenario.get_route_roadblock_ids()),
        },
        "initial_ego_state": {
            "timestamp_us": ego.time_point.time_us,
            "rear_axle_x_m": ego.rear_axle.x, "rear_axle_y_m": ego.rear_axle.y,
            "heading_rad": ego.rear_axle.heading,
            "longitudinal_velocity_mps": ego.dynamic_car_state.rear_axle_velocity_2d.x,
            "lateral_velocity_mps": ego.dynamic_car_state.rear_axle_velocity_2d.y,
            "yaw_rate_radps": ego.dynamic_car_state.angular_velocity,
            "tire_steering_angle_rad": ego.tire_steering_angle,
        },
        "obstacles": [{
            "kind": "injected_stopped_vehicle", "center_x_m": obstacle_world[0],
            "center_y_m": obstacle_world[1], "heading_rad": geometry.heading + geometry.obstacle_heading,
            "length_m": geometry.obstacle_length, "width_m": geometry.obstacle_width,
        }],
        "vehicle": {
            "length_m": vehicle.length, "width_m": vehicle.width, "wheelbase_m": vehicle.wheel_base,
            "rear_axle_to_center_m": vehicle.rear_axle_to_center,
        },
        "environment": {
            "ocd_internal_mf52_peak_scale": config["ocd_internal_mf52_peak_scale"],
            "interpretation": "relative MF52 peak scaling parameter; not a calibrated friction coefficient",
        },
        "execution": {
            "expert_replan_period_s": config["expert_replan_period_s"],
            "lqr_ocd_period_s": config["lqr_ocd_period_s"], "tracker": "official nuPlan LQR, unchanged",
            "motion_model": "Open Car Dynamics double-track MF5.2",
            "reference_interface": "timestamped nuPlan InterpolatedTrajectory",
            "direct_expert_control_to_ocd": False,
        },
    }


def _reference_in_query_frame(reference: np.ndarray, query: np.ndarray, timestamp_us: int) -> np.ndarray:
    dx, dy = reference[:, 1] - query[0], reference[:, 2] - query[1]
    c, s = math.cos(query[2]), math.sin(query[2])
    result = reference.copy().astype(np.float64)
    result[:, 0] = (reference[:, 0] - timestamp_us) * 1e-6
    result[:, 1] = c * dx + s * dy
    result[:, 2] = -s * dx + c * dy
    result[:, 3] = np.arctan2(np.sin(reference[:, 3] - query[2]), np.cos(reference[:, 3] - query[2]))
    return result


def _trajectory_fingerprint(reference_local: np.ndarray) -> str:
    scales = np.asarray([100, 100, 100, 1000, 50, 50, 1000, 1000], dtype=np.float64)
    quantized = np.rint(reference_local * scales).astype(np.int64)
    return hashlib.sha256(quantized.tobytes()).hexdigest()[:20]


def _select_successful_indices(rows, calls, successful_timestamps: set[int], interval_s: float) -> list[int]:
    candidates = [i for i, call in enumerate(calls) if int(call["timestamp_us"]) in successful_timestamps]
    if not candidates:
        return []
    selected, minimum_delta_us = [candidates[0]], int(round(interval_s * 1e6))
    for index in candidates[1:-1]:
        if int(rows[index]["timestamp_us"]) - int(rows[selected[-1]]["timestamp_us"]) >= minimum_delta_us:
            selected.append(index)
    if candidates[-1] != selected[-1]:
        selected.append(candidates[-1])
    return selected


def _closed_loop_metrics(rows, scenario: Any, geometry: Any, maneuver_type: str):
    obstacle = geometry.local_to_world(np.asarray([[geometry.obstacle_x, geometry.obstacle_y]]))[0]
    obstacle_box = OrientedBox(StateSE2(obstacle[0], obstacle[1], geometry.heading + geometry.obstacle_heading),
                               geometry.obstacle_length, geometry.obstacle_width, 1.5)
    clearances, recalculated_offroad = [], []
    for row in rows:
        footprint = CarFootprint.build_from_rear_axle(
            StateSE2(float(row["rear_axle_x_m"]), float(row["rear_axle_y_m"]), float(row["heading_rad"])),
            scenario.ego_vehicle_parameters)
        clearances.append(footprint.geometry.distance(obstacle_box.geometry))
        polygon = Polygon(geometry.world_to_local(np.asarray(footprint.geometry.exterior.coords)))
        recalculated_offroad.append(not geometry.route_polygon_local.buffer(1e-6).covers(polygon))
    world = np.asarray([[float(row["rear_axle_x_m"]), float(row["rear_axle_y_m"])] for row in rows])
    local = geometry.world_to_local(world)
    heading = np.asarray([float(row["heading_rad"]) - geometry.heading for row in rows])
    center_x = local[:, 0] + scenario.ego_vehicle_parameters.rear_axle_to_center * np.cos(heading)
    center_y = local[:, 1] + scenario.ego_vehicle_parameters.rear_axle_to_center * np.sin(heading)
    speeds = np.asarray([float(row["speed_mps"]) for row in rows])
    collisions = np.asarray([bool(int(row["obstacle_collision"])) for row in rows])
    offroad = np.asarray(recalculated_offroad) | np.asarray([bool(int(row["off_route_road"])) for row in rows])
    pass_threshold = geometry.obstacle_x + 0.5 * (5.176 + geometry.obstacle_length) + 5.0
    passed, stopped = bool(np.max(local[:, 0]) >= pass_threshold), bool(np.min(speeds) < 0.1 and speeds[-1] < 0.2)
    closest = int(np.argmin(np.abs(center_x - geometry.obstacle_x)))
    offset = float(center_y[closest] - geometry.obstacle_y)
    detected = "left" if offset > 0 else "right"
    requested = maneuver_type.removeprefix("pass_") if maneuver_type.startswith("pass_") else None
    reasons = []
    if collisions.any(): reasons.append("collision")
    if offroad.any(): reasons.append("road_departure")
    if maneuver_type == "safe_stop" and not stopped: reasons.append("did_not_reach_safe_stop")
    if requested and not passed: reasons.append("did_not_pass_obstacle")
    if requested and passed and requested != detected: reasons.append("maneuver_side_mismatch")
    return {
        "collision": bool(collisions.any()), "road_departure": bool(offroad.any()),
        "minimum_obstacle_clearance_m": float(np.min(clearances)), "minimum_speed_mps": float(np.min(speeds)),
        "final_speed_mps": float(speeds[-1]), "maximum_forward_progress_m": float(np.max(local[:, 0])),
        "passed_obstacle": passed, "reached_safe_stop": stopped, "requested_pass_side": requested,
        "detected_pass_side": detected if passed else None,
        "pass_lateral_offset_at_obstacle_m": offset if passed else None,
    }, reasons


def package_rollout(raw_directory: Path, rollout_directory: Path, episode_id: str,
                    episode: dict[str, Any], maneuver_type: str, scenario: Any, geometry: Any,
                    sample_interval_s: float = 0.5) -> dict[str, Any]:
    summary = json.loads((raw_directory / "summary.json").read_text())
    rows, calls = read_csv(raw_directory / "ego_states.csv"), read_csv(raw_directory / "planner_call_log.csv")
    solves = read_csv(raw_directory / "expert_solve_log.csv")
    references = np.load(raw_directory / "reference_trajectories_detailed_global.npz")["trajectories"]
    contexts = {int(item["timestamp_us"]): item for item in read_jsonl(raw_directory / "successful_planning_contexts.jsonl")}
    if not (len(rows) == len(calls) == len(references)):
        raise ValueError(f"Unaligned rollout records in {raw_directory}")
    successful = {int(row["timestamp_us"]): row for row in solves if row["success"] == "True"}
    selected = _select_successful_indices(rows, calls, set(successful), sample_interval_s)
    rollout_id = stable_id("rollout", {"episode_id": episode_id, "maneuver_type": maneuver_type})
    peak_scale = float(episode["environment"]["ocd_internal_mf52_peak_scale"])
    planning_ids, solution_ids, queries, conditions, local_refs, global_refs = [], [], [], [], [], []
    input_records, solver_records = [], []
    for index in selected:
        row, reference = rows[index], np.asarray(references[index], dtype=np.float64)
        timestamp_us = int(row["timestamp_us"])
        query = np.asarray([float(row[column]) for column in QUERY_STATE_COLUMNS])
        context = contexts[timestamp_us]
        planning_id = stable_id("planning", {"episode_id": episode_id, "context": context})
        local = _reference_in_query_frame(reference, query, timestamp_us)
        fingerprint = _trajectory_fingerprint(local)
        solution_id = stable_id("solution", {"planning_sample_id": planning_id,
                                              "maneuver_type": maneuver_type,
                                              "trajectory_fingerprint": fingerprint})
        planning_ids.append(planning_id); solution_ids.append(solution_id); queries.append(query)
        conditions.append([query[3], query[4], query[5], query[6], peak_scale])
        local_refs.append(local); global_refs.append(reference)
        input_records.append({"planning_sample_id": planning_id, "episode_id": episode_id,
                              "timestamp_us": timestamp_us, "context": context})
        solve = successful[timestamp_us]
        solver_records.append({"solution_id": solution_id, "planning_sample_id": planning_id,
                               "maneuver_type": maneuver_type, "trajectory_fingerprint": fingerprint,
                               "solve_time_s": float(solve["solve_time_s"]),
                               "iterations": int(solve["iterations"]), "status": solve["status"]})
    rollout_directory.mkdir(parents=True, exist_ok=True)
    count, shape = len(selected), references.shape[1:]
    np.savez_compressed(
        rollout_directory / "reference_solutions.npz",
        planning_sample_ids=np.asarray(planning_ids, dtype="U40"), solution_ids=np.asarray(solution_ids, dtype="U40"),
        query_timestamp_us=np.asarray([int(rows[i]["timestamp_us"]) for i in selected], dtype=np.int64),
        query_state_global=np.asarray(queries).reshape(count, len(QUERY_STATE_COLUMNS)),
        dynamics_condition=np.asarray(conditions).reshape(count, len(DYNAMICS_CONDITION_COLUMNS)),
        reference_local=np.asarray(local_refs).reshape(count, *shape),
        reference_global=np.asarray(global_refs).reshape(count, *shape),
        query_state_columns=np.asarray(QUERY_STATE_COLUMNS),
        dynamics_condition_columns=np.asarray(DYNAMICS_CONDITION_COLUMNS),
        reference_local_columns=np.asarray(REFERENCE_COLUMNS_LOCAL),
        reference_global_columns=np.asarray(REFERENCE_COLUMNS_GLOBAL))
    for name, records in (("planning_inputs.jsonl", input_records), ("solution_metadata.jsonl", solver_records)):
        with (rollout_directory / name).open("w") as stream:
            for record in records: stream.write(json.dumps(record, sort_keys=True) + "\n")
    executed = np.asarray([[float(row["time_s"]), int(row["timestamp_us"])]
                           + [float(row[column]) for column in EXECUTED_COLUMNS[2:11]]
                           + [int(row["obstacle_collision"]), int(row["off_route_road"])] for row in rows])
    np.savez_compressed(rollout_directory / "executed_trajectory.npz", trajectory=executed,
                        columns=np.asarray(EXECUTED_COLUMNS))
    metrics, reasons = _closed_loop_metrics(rows, scenario, geometry, maneuver_type)
    if not selected: reasons.append("no_successful_expert_solution")
    manifest = {
        "contract_version": CONTRACT_VERSION, "episode_id": episode_id, "rollout_id": rollout_id,
        "maneuver_type": maneuver_type, "admitted_as_training_label": not reasons,
        "rejection_reasons": reasons, "solution_count": count,
        "planning_sample_ids": planning_ids, "solution_ids": solution_ids,
        "sampling": {"successful_replans": len(successful), "retained_interval_s": sample_interval_s,
                     "retained_solutions": count, "always_keep_first_and_last": True},
        "closed_loop_metrics": metrics,
        "solver": {"attempts": summary["solve_attempts"], "successes": summary["solve_successes"],
                   "failures": summary["solve_failures"], "mean_solve_time_s": summary["solve_time_mean_s"],
                   "p95_solve_time_s": summary["solve_time_p95_s"], "maximum_solve_time_s": summary["solve_time_max_s"]},
        "expert_configuration": summary["expert"],
        "ipopt_max_iterations": summary.get("ipopt_max_iterations"),
        "interfaces": {"reference": summary["reference_interface"], "execution_chain": summary["execution_chain"],
                       "direct_control_to_ocd": summary["direct_control_to_ocd"]},
        "raw_run_directory": str(raw_directory.resolve()),
    }
    write_json(rollout_directory / "rollout.json", manifest)
    return manifest
