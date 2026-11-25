#!/usr/bin/env python3
"""Sharded full scan for the traffic-free three-lane expert dataset."""
from __future__ import annotations

import argparse
import copy
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

import yaml

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / name) for name in (
    "04_nuplan_static_obstacle", "05_nuplan_ocd_comparison", "06_optimal_control_expert",
)] + [str(HERE)]

from collect_pilot import _deduplicate
from data_contract import CONTRACT_VERSION, build_episode, package_rollout, stable_id, write_json
from expert_optimizer import SceneGeometry
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from run_comparison import apply_initial_speed_override
from run_experiment import build_scenario, load_config
from run_expert_closed_loop import run as run_expert

DEFAULT_CONFIG = HERE / "config/three_lane_scale_v1.json"
DEFAULT_OUTPUT = HERE / "outputs/three_lane_scale_v1"


def expand_grid(config: dict) -> list[dict]:
    speeds = config["initial_speeds_mps"]
    scales = config["ocd_internal_mf52_peak_scales"]
    lanes = config["initial_lanes"]
    core = [{
        "phase": "core",
        "initial_lane_role": lane["role"],
        "initial_lane_id": lane["lane_id"],
        "initial_speed_mps": speed,
        "ocd_internal_mf52_peak_scale": scale,
        "obstacle_distance_m": distance,
        "obstacle_lateral_offset_m": 0.0,
    } for lane, speed, scale, distance in itertools.product(
        lanes, speeds, scales, config["core_obstacle_distances_m"]
    )]
    expansion_lane = next(
        lane for lane in lanes if lane["role"] == config["lateral_expansion_lane_role"]
    )
    lateral = [{
        "phase": "lateral_expansion",
        "initial_lane_role": expansion_lane["role"],
        "initial_lane_id": expansion_lane["lane_id"],
        "initial_speed_mps": speed,
        "ocd_internal_mf52_peak_scale": scale,
        "obstacle_distance_m": config["lateral_expansion_distance_m"],
        "obstacle_lateral_offset_m": lateral_offset,
    } for speed, scale, lateral_offset in itertools.product(
        speeds, scales, config["lateral_expansion_offsets_m"]
    )]
    result = core + lateral
    if len({json.dumps(item, sort_keys=True) for item in result}) != len(result):
        raise RuntimeError("The scan grid contains duplicate episodes")
    return result


def lane_start_pose(scenario, lane_id: str) -> StateSE2:
    initial = scenario.initial_ego_state.rear_axle
    lane = scenario.map_api.get_map_object(lane_id, SemanticMapLayer.LANE)
    if lane is None:
        raise RuntimeError(f"Missing initial lane {lane_id}")
    return lane.baseline_path.get_nearest_pose_from_position(Point2D(initial.x, initial.y))


def make_scene_config(base: dict, lane_pose: StateSE2, item: dict, result_dir: Path) -> dict:
    configured = copy.deepcopy(base)
    distance = float(item["obstacle_distance_m"])
    lateral = float(item["obstacle_lateral_offset_m"])
    c, s = math.cos(lane_pose.heading), math.sin(lane_pose.heading)
    obstacle = configured["obstacle"]
    obstacle.update({
        "center_x_m": lane_pose.x + distance * c - lateral * s,
        "center_y_m": lane_pose.y + distance * s + lateral * c,
        "heading_rad": lane_pose.heading,
        "token": f"three-lane-scale-{item['initial_lane_role']}-{distance:g}-{lateral:+g}",
    })
    configured["simulation"]["ocd_internal_peak_scale"] = float(
        item["ocd_internal_mf52_peak_scale"]
    )
    configured["project"]["results_dir"] = str(result_dir)
    configured["ego_override"] = {
        "lane_id": item["initial_lane_id"],
        "lane_role": item["initial_lane_role"],
        "rear_axle_x_m": lane_pose.x,
        "rear_axle_y_m": lane_pose.y,
        "heading_rad": lane_pose.heading,
    }
    return configured


def rebuild_manifest(dataset_root: Path, grid_size: int,
                     dataset_name: str = "three_lane_scale_v1") -> dict:
    lock_path = dataset_root / ".manifest.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rollouts = [
            json.loads(path.read_text())
            for path in sorted((dataset_root / "rollouts").glob("*/rollout.json"))
        ]
        accepted, duplicates = _deduplicate(rollouts, dataset_root)
        all_ids = [solution for rollout in rollouts for solution in rollout.get("solution_ids", [])]
        episode_ids = sorted(
            path.parent.name for path in (dataset_root / "episodes").glob("*/episode.json")
        )
        payload = {
            "contract_version": CONTRACT_VERSION,
            "dataset_name": dataset_name,
            "grid_episode_count": grid_size,
            "completed_episode_count": len(episode_ids),
            "episode_ids": episode_ids,
            "rollouts": rollouts,
            "accepted_solution_ids": accepted,
            "duplicate_solutions": duplicates,
            "excluded_solution_ids": sorted(set(all_ids) - set(accepted)),
            "rejected_rollout_ids": [
                item["rollout_id"] for item in rollouts
                if not item.get("admitted_as_training_label")
            ],
            "split_group_key": "episode_id",
        }
        temporary = dataset_root / f"dataset_manifest.{os.getpid()}.tmp"
        write_json(temporary, payload)
        temporary.replace(dataset_root / "dataset_manifest.json")
        return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    config = json.loads(args.config.read_text())
    if config["contract_version"] != CONTRACT_VERSION:
        raise ValueError(f"Unsupported contract {config['contract_version']}")
    grid = expand_grid(config)
    dataset_name = config.get("dataset_name", "three_lane_scale_v1")
    output = args.output_root.resolve()
    dataset_root, raw_root = output / "dataset", output / "raw_runs"
    scene_config_root = output / "scenario_configs"
    base_scene = load_config(Path(config["base_scenario_config_path"]))
    base_scenario, _ = build_scenario(base_scene)
    repository_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=RESEARCH, text=True
    ).strip()

    assigned = [index for index in range(len(grid)) if index % args.num_shards == args.shard_index]
    for position, grid_index in enumerate(assigned, start=1):
        item = grid[grid_index]
        lane_pose = lane_start_pose(base_scenario, item["initial_lane_id"])
        scene_config = make_scene_config(base_scene, lane_pose, item, output)
        scene_config_path = scene_config_root / f"episode_{grid_index:03d}.yaml"
        scene_config_path.parent.mkdir(parents=True, exist_ok=True)
        scene_config_path.write_text(yaml.safe_dump(scene_config, sort_keys=False))

        scenario, _ = build_scenario(scene_config)
        apply_initial_speed_override(
            scenario,
            float(item["initial_speed_mps"]),
            target_rear_axle_pose=lane_pose,
        )
        obstacle = scene_config["obstacle"]
        obstacle_pose = StateSE2(
            float(obstacle["center_x_m"]), float(obstacle["center_y_m"]),
            float(obstacle["heading_rad"]),
        )
        geometry = SceneGeometry(
            scenario,
            obstacle_pose,
            obstacle_dimensions=(float(obstacle["length_m"]), float(obstacle["width_m"])),
            road_lane_ids=list(scene_config["road"]["same_direction_lane_ids"]),
            reference_lane_id=item["initial_lane_id"],
        )
        episode_config = {
            "scenario_token": scene_config["scenario"]["token"],
            "ocd_internal_mf52_peak_scale": item["ocd_internal_mf52_peak_scale"],
            "expert_replan_period_s": config["expert_replan_period_s"],
            "lqr_ocd_period_s": config["lqr_ocd_period_s"],
        }
        episode = build_episode(scenario, geometry, episode_config)
        episode["grid"] = {"grid_index": grid_index, **item}
        episode["scene_variant"] = {
            "name": dataset_name,
            "all_non_ego_log_traffic_removed": True,
            "same_direction_lane_ids": scene_config["road"]["same_direction_lane_ids"],
            "scenario_config_path": str(scene_config_path.resolve()),
        }
        episode_id = stable_id("episode", episode)
        episode["episode_id"] = episode_id
        episode["provenance"] = {
            "repository_commit": repository_commit,
            "collector": "07_expert_data_collection/collect_three_lane_scale.py",
            "grid_config": str(args.config.resolve()),
            "optimizer_randomness": "deterministic; constrained stop/left/right branches",
        }
        write_json(dataset_root / "episodes" / episode_id / "episode.json", episode)

        outcomes = []
        for candidate in config["candidates"]:
            maneuver = candidate["maneuver_type"]
            rollout_id = stable_id("rollout", {
                "episode_id": episode_id, "maneuver_type": maneuver
            })
            rollout_path = dataset_root / "rollouts" / rollout_id
            try:
                run_expert(
                    period_s=float(config["expert_replan_period_s"]),
                    force=args.force,
                    output_root=raw_root,
                    output_name=rollout_id,
                    initial_speed_mps=float(item["initial_speed_mps"]),
                    peak_scale=float(item["ocd_internal_mf52_peak_scale"]),
                    maneuver=candidate["optimizer_maneuver"],
                    pass_side=1 if candidate["pass_side"] == "left" else -1,
                    scenario_token=scene_config["scenario"]["token"],
                    ipopt_max_iterations=int(candidate["ipopt_max_iterations"]),
                    scenario_config_path=scene_config_path,
                    verbose=False,
                )
                manifest = package_rollout(
                    raw_root / rollout_id,
                    rollout_path,
                    episode_id,
                    episode,
                    maneuver,
                    scenario,
                    geometry,
                    sample_interval_s=float(config["retained_sample_interval_s"]),
                )
            except Exception as error:
                manifest = {
                    "contract_version": CONTRACT_VERSION,
                    "episode_id": episode_id,
                    "rollout_id": rollout_id,
                    "maneuver_type": maneuver,
                    "admitted_as_training_label": False,
                    "rejection_reasons": ["collection_exception"],
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "solution_ids": [],
                    "planning_sample_ids": [],
                }
                write_json(rollout_path / "rollout.json", manifest)
            outcomes.append({
                "maneuver": maneuver,
                "admitted": manifest["admitted_as_training_label"],
                "solutions": len(manifest.get("solution_ids", [])),
                "reasons": manifest["rejection_reasons"],
            })
        print(json.dumps({
            "shard": args.shard_index,
            "progress": f"{position}/{len(assigned)}",
            "grid_index": grid_index,
            "condition": item,
            "outcomes": outcomes,
        }, ensure_ascii=False), flush=True)

    final = rebuild_manifest(dataset_root, len(grid), dataset_name)
    print(json.dumps({
        "shard": args.shard_index,
        "assigned_episodes": len(assigned),
        "currently_completed_episodes": final["completed_episode_count"],
        "currently_accepted_solutions": len(final["accepted_solution_ids"]),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
