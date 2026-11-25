#!/usr/bin/env python3
"""Verify structural and semantic invariants of an expert dataset v2 shard."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE / "outputs/pilot_v2/dataset"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--require-pilot-multimodality", action="store_true")
    args = parser.parse_args()
    root = args.dataset.resolve()
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    checks = {
        "contract_version": manifest["contract_version"] == "expert_dataset_v2",
        "episodes_present": bool(manifest["episode_ids"]),
        "split_by_episode": manifest["split_group_key"] == "episode_id",
        "accepted_solutions_present": bool(manifest["accepted_solution_ids"]),
    }
    accepted = set(manifest["accepted_solution_ids"])
    accepted_planning_ids = []
    for rollout in manifest["rollouts"]:
        rollout_id = rollout["rollout_id"]
        directory = root / "rollouts" / rollout_id
        checks[f"{rollout_id}:manifest_exists"] = (directory / "rollout.json").is_file()
        if not rollout.get("solution_ids"):
            continue
        labels = np.load(directory / "reference_solutions.npz")
        count = rollout["solution_count"]
        checks[f"{rollout_id}:labels_aligned"] = (
            labels["reference_local"].shape == (count, 81, 8)
            and labels["reference_global"].shape == (count, 81, 8)
            and labels["query_state_global"].shape == (count, 7)
            and labels["dynamics_condition"].shape == (count, 5)
        )
        checks[f"{rollout_id}:relative_time_grid"] = bool(np.allclose(
            labels["reference_local"][:, :, 0], np.arange(81) * 0.1, atol=1e-6))
        checks[f"{rollout_id}:reference_starts_at_query"] = bool(
            # The nuPlan interpolation boundary can differ from the logged query by
            # sub-millimetre / sub-milliradian numerical noise.
            np.max(np.abs(labels["reference_local"][:, 0, 1:4])) < 1e-3)
        checks[f"{rollout_id}:extended_reference_fields"] = list(
            labels["reference_local_columns"].astype(str))[-3:] == [
                "acceleration_mps2", "tire_steering_angle_rad", "yaw_rate_radps"]
        input_lines = [json.loads(line) for line in (directory / "planning_inputs.jsonl").read_text().splitlines()]
        checks[f"{rollout_id}:full_inputs_aligned"] = len(input_lines) == count and all(
            item["context"]["ego_history"] and item["context"]["tracked_object_history"] is not None
            for item in input_lines)
        if rollout["admitted_as_training_label"]:
            checks[f"{rollout_id}:closed_loop_safe"] = (
                not rollout["closed_loop_metrics"]["collision"]
                and not rollout["closed_loop_metrics"]["road_departure"])
            accepted_planning_ids.extend(
                str(planning_id) for planning_id, solution_id in zip(
                    labels["planning_sample_ids"], labels["solution_ids"]
                ) if str(solution_id) in accepted)
    if args.require_pilot_multimodality:
        counts = Counter(accepted_planning_ids)
        checks["same_planning_input_has_multiple_solutions"] = any(count >= 2 for count in counts.values())
    verification = {"passed": bool(all(checks.values())), "checks": checks}
    (root / "verification.json").write_text(json.dumps(verification, indent=2, sort_keys=True) + "\n")
    print(json.dumps(verification, indent=2, sort_keys=True))
    if not verification["passed"]:
        raise RuntimeError("Dataset verification failed")


if __name__ == "__main__":
    main()
