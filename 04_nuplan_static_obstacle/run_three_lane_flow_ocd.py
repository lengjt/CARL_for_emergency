#!/usr/bin/env python3
"""Run official Flow Planner -> official LQR -> OCD with only one stopped vehicle."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Point
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(HERE), str(RESEARCH / "05_nuplan_ocd_comparison")]

from run_experiment import (  # noqa: E402
    AuditedFlowPlanner,
    InjectedTracksObservation,
    LoggingTwoStageController,
    Simulation,
    SimulationSetup,
    StepSimulationTimeController,
    StateVector2D,
    TrackedObjects,
    DetectionsTracks,
    build_controller,
    build_planner,
    build_scenario,
    file_sha256,
    load_config,
    make_obstacle,
    trajectory_array,
)
from ocd_motion_model import OCDMotionModel  # noqa: E402
from nuplan.common.maps.maps_datatypes import SemanticMapLayer  # noqa: E402

CONFIG_PATH = HERE / "config_three_lane_flow_ocd.yaml"


class ObstacleOnlyObservation(InjectedTracksObservation):
    """Remove every log-replayed actor and expose exactly one stopped vehicle."""

    def __init__(self, scenario, spec):
        super().__init__(scenario, spec, enabled=True)

    def get_observation(self):
        timestamp = self.scenario.get_time_point(self.current_iteration).time_us
        obstacle = make_obstacle(self._initial, self._spec, timestamp)
        return DetectionsTracks(TrackedObjects([obstacle]))


class TrafficFreeHistorySimulation(Simulation):
    """Also remove replayed traffic from the two-second planner history."""

    def __init__(self, *args, obstacle_spec, **kwargs):
        super().__init__(*args, **kwargs)
        self._obstacle_spec = obstacle_spec

    def initialize(self):
        initialization = super().initialize()
        observations = []
        for ego in self._history_buffer.ego_states:
            obstacle = make_obstacle(self._scenario.initial_ego_state, self._obstacle_spec, ego.time_point.time_us)
            observations.append(DetectionsTracks(TrackedObjects([obstacle])))
        self._history_buffer._observations_buffer = deque(
            observations, maxlen=self._history_buffer._observations_buffer.maxlen
        )
        return initialization


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def signed_margin(footprint, corridor) -> float:
    if corridor.buffer(1e-6).covers(footprint):
        return float(footprint.distance(corridor.boundary))
    return -float(max(corridor.distance(Point(point)) for point in footprint.exterior.coords))


def run(config_path: Path = CONFIG_PATH) -> Path:
    config = load_config(config_path.resolve())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run this script in the GPU-enabled host environment.")
    seed = int(config["planner"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)

    scenario, upstream = build_scenario(config)
    observation = ObstacleOnlyObservation(scenario, config["obstacle"])
    original_controller = build_controller(scenario, upstream)
    motion_model = OCDMotionModel(
        scenario.ego_vehicle_parameters,
        physics_dt=float(config["simulation"]["ocd_physics_step_seconds"]),
        base_scale=float(config["simulation"]["ocd_internal_peak_scale"]),
    )
    controller = LoggingTwoStageController(scenario, original_controller._tracker, motion_model)
    setup = SimulationSetup(
        time_controller=StepSimulationTimeController(scenario),
        observations=observation,
        ego_controller=controller,
        scenario=scenario,
    )
    simulation = TrafficFreeHistorySimulation(
        setup,
        simulation_history_buffer_duration=float(config["scenario"]["simulation_history_seconds"]),
        obstacle_spec=config["obstacle"],
    )
    planner: AuditedFlowPlanner = build_planner(config, obstacle_enabled=True)
    planner.initialize(simulation.initialize())

    references, planning_seconds = [], []
    started = time.perf_counter()
    while simulation.is_simulation_running():
        planner_input = simulation.get_planner_input()
        call_started = time.perf_counter()
        trajectory = planner.compute_trajectory(planner_input)
        planning_seconds.append(time.perf_counter() - call_started)
        references.append(trajectory_array(trajectory))
        simulation.propagate(trajectory)
    wall_seconds = time.perf_counter() - started

    out = Path(config["project"]["results_dir"]) / "obstacle"
    out.mkdir(parents=True, exist_ok=True)
    samples = simulation.history.data
    t0 = samples[0].iteration.time_point.time_us
    obstacle = make_obstacle(scenario.initial_ego_state, config["obstacle"], t0)
    lanes = [
        scenario.map_api.get_map_object(lane_id, SemanticMapLayer.LANE)
        for lane_id in config["road"]["same_direction_lane_ids"]
    ]
    if any(lane is None for lane in lanes):
        raise RuntimeError("A configured three-lane corridor object is missing")
    corridor = unary_union([lane.polygon for lane in lanes])
    initial = scenario.initial_ego_state.rear_axle
    c0, s0 = math.cos(initial.heading), math.sin(initial.heading)
    obstacle_progress = c0 * (obstacle.center.x - initial.x) + s0 * (obstacle.center.y - initial.y)
    check_until_progress = obstacle_progress + float(config["road"]["pass_margin_after_obstacle_m"])

    rows, collision_times, corridor_departures_before_pass = [], [], []
    for sample in samples:
        ego = sample.ego_state
        time_s = (sample.iteration.time_point.time_us - t0) * 1e-6
        collision = ego.car_footprint.geometry.intersects(obstacle.box.geometry)
        progress = c0 * (ego.rear_axle.x - initial.x) + s0 * (ego.rear_axle.y - initial.y)
        margin = signed_margin(ego.car_footprint.geometry, corridor)
        before_pass = progress <= check_until_progress
        if collision:
            collision_times.append(time_s)
        if before_pass and margin < 0:
            corridor_departures_before_pass.append(time_s)
        rows.append({
            "iteration": sample.iteration.index,
            "timestamp_us": sample.iteration.time_point.time_us,
            "time_s": time_s,
            "rear_axle_x_m": ego.rear_axle.x,
            "rear_axle_y_m": ego.rear_axle.y,
            "heading_rad": ego.rear_axle.heading,
            "speed_mps": ego.dynamic_car_state.speed,
            "rear_axle_vx_mps": ego.dynamic_car_state.rear_axle_velocity_2d.x,
            "rear_axle_vy_mps": ego.dynamic_car_state.rear_axle_velocity_2d.y,
            "yaw_rate_radps": ego.dynamic_car_state.angular_velocity,
            "tire_steering_angle_rad": ego.tire_steering_angle,
            "three_lane_margin_m": margin,
            "three_lane_check_active": int(before_pass),
            "obstacle_collision": int(collision),
            "observation_object_count": len(sample.observation.tracked_objects.tracked_objects),
        })

    save_csv(out / "ego_states.csv", rows)
    save_csv(out / "lqr_controls.csv", controller.control_log)
    save_csv(out / "ocd_states_controls.csv", motion_model.log)
    reference_stack = np.stack(references)
    np.savez_compressed(
        out / "reference_trajectories_global.npz",
        trajectories=reference_stack,
        columns=np.asarray(["timestamp_us", "rear_axle_x_m", "rear_axle_y_m", "heading_rad", "speed_mps"]),
        planning_iteration=np.arange(len(references), dtype=np.int32),
    )
    obstacle_record = {
        "category": config["obstacle"]["category"],
        "representation": config["obstacle"]["representation"],
        "token": config["obstacle"]["token"],
        "center_x_m": obstacle.center.x,
        "center_y_m": obstacle.center.y,
        "heading_rad": obstacle.center.heading,
        "length_m": obstacle.box.length,
        "width_m": obstacle.box.width,
        "height_m": obstacle.box.height,
        "speed_mps": 0.0,
    }
    (out / "obstacle_geometry.json").write_text(json.dumps(obstacle_record, indent=2) + "\n")
    (out / "model_input_audit.json").write_text(json.dumps(planner.input_audit) + "\n")
    seen = [item["obstacle_agent_slot"] is not None for item in planner.input_audit]
    object_counts = [row["observation_object_count"] for row in rows]
    summary = {
        "completed": True,
        "experiment": "official Flow Planner -> official nuPlan LQR -> OCD",
        "direct_planner_control_to_ocd": False,
        "scenario_token": scenario.token,
        "scenario_type": scenario.scenario_type,
        "map_name": scenario.map_api.map_name,
        "initial_speed_mps": scenario.initial_ego_state.dynamic_car_state.speed,
        "traffic_mode": "all non-ego log traffic removed; one injected stopped vehicle only",
        "observation_object_count_min": min(object_counts),
        "observation_object_count_max": max(object_counts),
        "simulation_frames": len(rows),
        "duration_seconds": rows[-1]["time_s"],
        "planner_calls": len(references),
        "mean_planner_seconds": float(np.mean(planning_seconds)),
        "p95_planner_seconds": float(np.percentile(planning_seconds, 95)),
        "max_planner_seconds": float(np.max(planning_seconds)),
        "wall_seconds": wall_seconds,
        "checkpoint_sha256": file_sha256(Path(config["project"]["checkpoint"])),
        "obstacle": obstacle_record,
        "obstacle_seen_in_model_input_calls": int(sum(seen)),
        "obstacle_seen_in_all_model_input_calls": bool(all(seen)),
        "first_obstacle_collision_time_s": min(collision_times) if collision_times else None,
        "first_three_lane_departure_before_pass_time_s": (
            min(corridor_departures_before_pass) if corridor_departures_before_pass else None
        ),
        "minimum_three_lane_margin_before_pass_m": min(
            row["three_lane_margin_m"] for row in rows if row["three_lane_check_active"]
        ),
        "minimum_speed_mps": min(row["speed_mps"] for row in rows),
        "final_speed_mps": rows[-1]["speed_mps"],
        "lqr_control_count": len(controller.control_log),
        "ocd_step_log_count": len(motion_model.log),
        "ocd_internal_peak_scale": config["simulation"]["ocd_internal_peak_scale"],
        "three_lane_ids": config["road"]["same_direction_lane_ids"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    run(args.config)
