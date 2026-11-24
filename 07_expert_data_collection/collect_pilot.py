#!/usr/bin/env python3
"""Collect, downsample, deduplicate, and screen the three-maneuver pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / name) for name in (
    "04_nuplan_static_obstacle", "05_nuplan_ocd_comparison", "06_optimal_control_expert",
)] + [str(HERE)]

from run_official_interplan import build_scenario, stopped_vehicle_poses  # noqa: E402
from run_comparison import apply_initial_speed_override  # noqa: E402
from expert_optimizer import SceneGeometry  # noqa: E402
from run_expert_closed_loop import run as run_expert  # noqa: E402
from data_contract import CONTRACT_VERSION, build_episode, package_rollout, stable_id, write_json  # noqa: E402


DEFAULT_CONFIG = HERE / "config/pilot.json"
DEFAULT_OUTPUT = HERE / "outputs/pilot_v2"


def _deduplicate(manifests: list[dict], dataset_root: Path) -> tuple[list[str], list[dict]]:
    accepted, duplicates, by_planning = [], [], {}
    for manifest in manifests:
        if not manifest.get("admitted_as_training_label"):
            continue
        arrays = np.load(dataset_root / "rollouts" / manifest["rollout_id"] / "reference_solutions.npz")
        for planning_id, solution_id, reference in zip(
            arrays["planning_sample_ids"], arrays["solution_ids"], arrays["reference_local"]
        ):
            duplicate_of = None
            for previous_id, previous in by_planning.get(str(planning_id), []):
                position = float(np.sqrt(np.mean((reference[:, 1:3] - previous[:, 1:3]) ** 2)))
                heading = float(np.sqrt(np.mean((reference[:, 3] - previous[:, 3]) ** 2)))
                speed = float(np.sqrt(np.mean((reference[:, 4] - previous[:, 4]) ** 2)))
                if position < 0.25 and heading < 0.03 and speed < 0.25:
                    duplicate_of = previous_id
                    duplicates.append({
                        "solution_id": str(solution_id), "duplicate_of": previous_id,
                        "planning_sample_id": str(planning_id), "position_rms_m": position,
                        "heading_rms_rad": heading, "speed_rms_mps": speed,
                    })
                    break
            if duplicate_of is None:
                accepted.append(str(solution_id))
                by_planning.setdefault(str(planning_id), []).append((str(solution_id), reference))
    return accepted, duplicates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--candidate", choices=["safe_stop", "pass_left", "pass_right"], action="append")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["contract_version"] != CONTRACT_VERSION:
        raise ValueError(f"Unsupported contract: {config['contract_version']}")
    output, dataset_root = args.output_root.resolve(), args.output_root.resolve() / "dataset"
    raw_root = output / "raw_runs"
    scenario, _ = build_scenario(config["scenario_token"])
    apply_initial_speed_override(scenario, config["initial_speed_mps"])
    geometry = SceneGeometry(scenario, stopped_vehicle_poses(scenario)[0])
    episode = build_episode(scenario, geometry, config)
    episode_id = stable_id("episode", episode)
    episode["episode_id"] = episode_id
    episode["provenance"] = {
        "repository_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=RESEARCH, text=True).strip(),
        "collector": "07_expert_data_collection/collect_pilot.py",
        "optimizer_randomness": "deterministic; no random initial seed",
    }
    write_json(dataset_root / "episodes" / episode_id / "episode.json", episode)
    selected_names = set(args.candidate or [item["maneuver_type"] for item in config["candidates"]])
    manifests = []
    for candidate in config["candidates"]:
        maneuver = candidate["maneuver_type"]
        rollout_id = stable_id("rollout", {"episode_id": episode_id, "maneuver_type": maneuver})
        rollout_path = dataset_root / "rollouts" / rollout_id
        if maneuver not in selected_names:
            existing = rollout_path / "rollout.json"
            if existing.is_file(): manifests.append(json.loads(existing.read_text()))
            continue
        print(f"[{maneuver}] running {rollout_id}", flush=True)
        try:
            run_expert(
                period_s=config["expert_replan_period_s"], force=args.force,
                output_root=raw_root, output_name=rollout_id,
                initial_speed_mps=config["initial_speed_mps"],
                peak_scale=config["ocd_internal_mf52_peak_scale"],
                maneuver=candidate["optimizer_maneuver"],
                pass_side=1 if candidate["pass_side"] == "left" else -1,
                scenario_token=config["scenario_token"],
                ipopt_max_iterations=candidate["ipopt_max_iterations"],
            )
            manifest = package_rollout(
                raw_root / rollout_id, rollout_path, episode_id, episode, maneuver, scenario, geometry,
                sample_interval_s=config["retained_sample_interval_s"],
            )
        except Exception as error:
            manifest = {
                "contract_version": CONTRACT_VERSION, "episode_id": episode_id, "rollout_id": rollout_id,
                "maneuver_type": maneuver, "admitted_as_training_label": False,
                "rejection_reasons": ["collection_exception"], "error": str(error),
                "traceback": traceback.format_exc(), "solution_ids": [], "planning_sample_ids": [],
            }
            write_json(rollout_path / "rollout.json", manifest)
        manifests.append(manifest)
        print(json.dumps({"maneuver": maneuver, "admitted": manifest["admitted_as_training_label"],
                          "reasons": manifest["rejection_reasons"]}), flush=True)
    accepted_ids, duplicates = _deduplicate(manifests, dataset_root)
    all_ids = [solution_id for item in manifests for solution_id in item.get("solution_ids", [])]
    rejected_rollouts = [item["rollout_id"] for item in manifests if not item["admitted_as_training_label"]]
    manifest = {
        "contract_version": CONTRACT_VERSION, "episode_ids": [episode_id], "rollouts": manifests,
        "accepted_solution_ids": accepted_ids, "rejected_rollout_ids": rejected_rollouts,
        "duplicate_solutions": duplicates,
        "excluded_solution_ids": sorted(set(all_ids) - set(accepted_ids)),
        "split_group_key": "episode_id",
    }
    write_json(dataset_root / "dataset_manifest.json", manifest)
    print(json.dumps({"episode_id": episode_id, "accepted_solutions": len(accepted_ids),
                      "duplicates": len(duplicates), "rejected_rollouts": len(rejected_rollouts)}, indent=2))


if __name__ == "__main__":
    main()
