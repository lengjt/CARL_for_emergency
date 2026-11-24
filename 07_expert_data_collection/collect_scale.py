#!/usr/bin/env python3
"""Resumable, shardable expert-data collection over a parameter grid."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import traceback
import subprocess

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / name) for name in (
    "04_nuplan_static_obstacle", "05_nuplan_ocd_comparison", "06_optimal_control_expert",
)] + [str(HERE)]

from run_official_interplan import build_scenario, stopped_vehicle_poses  # noqa: E402
from run_comparison import apply_initial_speed_override  # noqa: E402
from expert_optimizer import SceneGeometry  # noqa: E402
from run_expert_closed_loop import run as run_expert  # noqa: E402
from collect_pilot import _deduplicate  # noqa: E402
from data_contract import CONTRACT_VERSION, build_episode, package_rollout, stable_id, write_json  # noqa: E402


DEFAULT_CONFIG = HERE / "config/scale_v1.json"
DEFAULT_OUTPUT = HERE / "outputs/scale_v1"


def expand_grid(config):
    keys = ["scenario_tokens", "initial_speeds_mps", "ocd_internal_mf52_peak_scales",
            "obstacle_longitudinal_offsets_m", "obstacle_lateral_offsets_m"]
    return [dict(zip(keys, values)) for values in itertools.product(*(config[key] for key in keys))]


def obstacle_override(scenario, longitudinal_offset_m: float, lateral_offset_m: float):
    poses = stopped_vehicle_poses(scenario)
    if len(poses) != 1:
        raise ValueError("Scale collector currently requires exactly one injected stopped vehicle")
    pose, heading = poses[0], scenario.initial_ego_state.rear_axle.heading
    dx = math.cos(heading) * longitudinal_offset_m - math.sin(heading) * lateral_offset_m
    dy = math.sin(heading) * longitudinal_offset_m + math.cos(heading) * lateral_offset_m
    return [[pose.x + dx, pose.y + dy, pose.heading]]


def rebuild_manifest(dataset_root: Path, grid_size: int):
    rollouts = [json.loads(path.read_text()) for path in sorted((dataset_root / "rollouts").glob("*/rollout.json"))]
    accepted, duplicates = _deduplicate(rollouts, dataset_root)
    all_ids = [solution for rollout in rollouts for solution in rollout.get("solution_ids", [])]
    episode_ids = sorted(path.parent.name for path in (dataset_root / "episodes").glob("*/episode.json"))
    payload = {
        "contract_version": CONTRACT_VERSION, "grid_episode_count": grid_size,
        "completed_episode_count": len(episode_ids), "episode_ids": episode_ids,
        "rollouts": rollouts, "accepted_solution_ids": accepted,
        "duplicate_solutions": duplicates,
        "excluded_solution_ids": sorted(set(all_ids) - set(accepted)),
        "rejected_rollout_ids": [item["rollout_id"] for item in rollouts
                                 if not item.get("admitted_as_training_label")],
        "split_group_key": "episode_id",
    }
    write_json(dataset_root / "dataset_manifest.json", payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["contract_version"] != CONTRACT_VERSION:
        raise ValueError(f"Unsupported contract {config['contract_version']}")
    grid = expand_grid(config)
    stop = len(grid) if args.max_episodes is None else min(len(grid), args.start_index + args.max_episodes)
    output, dataset_root = args.output_root.resolve(), args.output_root.resolve() / "dataset"
    raw_root = output / "raw_runs"
    for grid_index in range(args.start_index, stop):
        item = grid[grid_index]
        base_scenario, _ = build_scenario(item["scenario_tokens"])
        override = obstacle_override(base_scenario, item["obstacle_longitudinal_offsets_m"],
                                     item["obstacle_lateral_offsets_m"])
        scenario, _ = build_scenario(item["scenario_tokens"], override)
        apply_initial_speed_override(scenario, item["initial_speeds_mps"])
        geometry = SceneGeometry(scenario, stopped_vehicle_poses(scenario)[0])
        episode_config = {
            "scenario_token": item["scenario_tokens"],
            "ocd_internal_mf52_peak_scale": item["ocd_internal_mf52_peak_scales"],
            "expert_replan_period_s": config["expert_replan_period_s"],
            "lqr_ocd_period_s": config["lqr_ocd_period_s"],
        }
        episode = build_episode(scenario, geometry, episode_config)
        episode["grid"] = {"grid_index": grid_index, **item,
                           "stopped_vehicle_override": override}
        episode_id = stable_id("episode", episode)
        episode["episode_id"] = episode_id
        episode["provenance"] = {
            "repository_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=RESEARCH, text=True).strip(),
            "collector": "07_expert_data_collection/collect_scale.py",
            "grid_config": str(args.config.resolve()),
            "optimizer_randomness": "deterministic; no random initial seed",
        }
        write_json(dataset_root / "episodes" / episode_id / "episode.json", episode)
        print(f"episode {grid_index + 1}/{len(grid)} {episode_id} {item}", flush=True)
        for candidate in config["candidates"]:
            maneuver = candidate["maneuver_type"]
            rollout_id = stable_id("rollout", {"episode_id": episode_id, "maneuver_type": maneuver})
            rollout_path = dataset_root / "rollouts" / rollout_id
            try:
                run_expert(
                    period_s=config["expert_replan_period_s"], force=args.force,
                    output_root=raw_root, output_name=rollout_id,
                    initial_speed_mps=item["initial_speeds_mps"],
                    peak_scale=item["ocd_internal_mf52_peak_scales"],
                    maneuver=candidate["optimizer_maneuver"],
                    pass_side=1 if candidate["pass_side"] == "left" else -1,
                    scenario_token=item["scenario_tokens"], stopped_vehicle_override=override,
                    ipopt_max_iterations=candidate["ipopt_max_iterations"],
                )
                manifest = package_rollout(
                    raw_root / rollout_id, rollout_path, episode_id, episode, maneuver, scenario, geometry,
                    sample_interval_s=config["retained_sample_interval_s"])
            except Exception as error:
                manifest = {
                    "contract_version": CONTRACT_VERSION, "episode_id": episode_id, "rollout_id": rollout_id,
                    "maneuver_type": maneuver, "admitted_as_training_label": False,
                    "rejection_reasons": ["collection_exception"], "error": str(error),
                    "traceback": traceback.format_exc(), "solution_ids": [], "planning_sample_ids": [],
                }
                write_json(rollout_path / "rollout.json", manifest)
            print(json.dumps({"maneuver": maneuver, "admitted": manifest["admitted_as_training_label"],
                              "solutions": len(manifest.get("solution_ids", [])),
                              "reasons": manifest["rejection_reasons"]}), flush=True)
            rebuild_manifest(dataset_root, len(grid))
    final = rebuild_manifest(dataset_root, len(grid))
    print(json.dumps({"completed_episodes": final["completed_episode_count"],
                      "accepted_solutions": len(final["accepted_solution_ids"]),
                      "rejected_rollouts": len(final["rejected_rollout_ids"]),
                      "duplicates": len(final["duplicate_solutions"])}, indent=2))


if __name__ == "__main__":
    main()
