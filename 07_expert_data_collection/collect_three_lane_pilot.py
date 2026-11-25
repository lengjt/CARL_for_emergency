#!/usr/bin/env python3
"""Collect stop/left/right expert alternatives in the traffic-free three-lane scene."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / name) for name in (
    "04_nuplan_static_obstacle", "05_nuplan_ocd_comparison", "06_optimal_control_expert",
)] + [str(HERE)]

from collect_pilot import _deduplicate
from data_contract import CONTRACT_VERSION, build_episode, package_rollout, stable_id, write_json
from expert_optimizer import SceneGeometry
from nuplan.common.actor_state.state_representation import StateSE2
from run_comparison import apply_initial_speed_override
from run_experiment import build_scenario, load_config
from run_expert_closed_loop import run as run_expert

DEFAULT_CONFIG = HERE / "config/three_lane_pilot.json"
DEFAULT_OUTPUT = HERE / "outputs/three_lane_pilot"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["contract_version"] != CONTRACT_VERSION:
        raise ValueError(f"Unsupported contract: {config['contract_version']}")

    scene_config_path = Path(config["scenario_config_path"])
    scene_config = load_config(scene_config_path)
    scenario, _ = build_scenario(scene_config)
    apply_initial_speed_override(scenario, float(config["initial_speed_mps"]))
    obstacle = scene_config["obstacle"]
    obstacle_pose = StateSE2(
        float(obstacle["center_x_m"]), float(obstacle["center_y_m"]), float(obstacle["heading_rad"])
    )
    geometry = SceneGeometry(
        scenario, obstacle_pose,
        obstacle_dimensions=(float(obstacle["length_m"]), float(obstacle["width_m"])),
        road_lane_ids=list(scene_config["road"]["same_direction_lane_ids"]),
    )
    episode_config = {
        "scenario_token": config["scenario_token"],
        "ocd_internal_mf52_peak_scale": config["ocd_internal_mf52_peak_scale"],
        "expert_replan_period_s": config["expert_replan_period_s"],
        "lqr_ocd_period_s": config["lqr_ocd_period_s"],
    }
    episode = build_episode(scenario, geometry, episode_config)
    episode["scene_variant"] = {
        "name": "three_lane_early_obstacle_only",
        "scenario_config_path": str(scene_config_path.resolve()),
        "all_non_ego_log_traffic_removed": True,
        "same_direction_lane_ids": scene_config["road"]["same_direction_lane_ids"],
        "obstacle_distance_from_initial_m": 50.0,
        "straight_three_lane_distance_after_obstacle_m": 70.89109560622617,
    }
    episode_id = stable_id("episode", episode)
    episode["episode_id"] = episode_id
    episode["provenance"] = {
        "repository_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=RESEARCH, text=True
        ).strip(),
        "collector": "07_expert_data_collection/collect_three_lane_pilot.py",
        "grid_config": str(args.config.resolve()),
        "optimizer_randomness": "deterministic; left/right alternatives use separate constrained initializations",
    }

    output = args.output_root.resolve()
    dataset_root, raw_root = output / "dataset", output / "raw_runs"
    write_json(dataset_root / "episodes" / episode_id / "episode.json", episode)
    manifests = []
    for candidate in config["candidates"]:
        maneuver = candidate["maneuver_type"]
        rollout_id = stable_id("rollout", {"episode_id": episode_id, "maneuver_type": maneuver})
        rollout_path = dataset_root / "rollouts" / rollout_id
        print(f"[{maneuver}] running {rollout_id}", flush=True)
        try:
            run_expert(
                period_s=float(config["expert_replan_period_s"]),
                force=args.force,
                output_root=raw_root,
                output_name=rollout_id,
                initial_speed_mps=float(config["initial_speed_mps"]),
                peak_scale=float(config["ocd_internal_mf52_peak_scale"]),
                maneuver=candidate["optimizer_maneuver"],
                pass_side=1 if candidate["pass_side"] == "left" else -1,
                scenario_token=config["scenario_token"],
                ipopt_max_iterations=int(candidate["ipopt_max_iterations"]),
                scenario_config_path=scene_config_path,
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
        manifests.append(manifest)
        print(json.dumps({
            "maneuver": maneuver,
            "admitted": manifest["admitted_as_training_label"],
            "solutions": len(manifest.get("solution_ids", [])),
            "reasons": manifest["rejection_reasons"],
        }), flush=True)

    accepted, duplicates = _deduplicate(manifests, dataset_root)
    all_ids = [solution for rollout in manifests for solution in rollout.get("solution_ids", [])]
    payload = {
        "contract_version": CONTRACT_VERSION,
        "dataset_name": "three_lane_pilot",
        "episode_ids": [episode_id],
        "rollouts": manifests,
        "accepted_solution_ids": accepted,
        "duplicate_solutions": duplicates,
        "excluded_solution_ids": sorted(set(all_ids) - set(accepted)),
        "rejected_rollout_ids": [
            item["rollout_id"] for item in manifests if not item["admitted_as_training_label"]
        ],
        "split_group_key": "episode_id",
    }
    write_json(dataset_root / "dataset_manifest.json", payload)
    print(json.dumps({
        "episode_id": episode_id,
        "accepted_solutions": len(accepted),
        "duplicates": len(duplicates),
        "rejected_rollouts": len(payload["rejected_rollout_ids"]),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
