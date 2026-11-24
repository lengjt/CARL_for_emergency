#!/usr/bin/env python3
"""Write a compact screening report for an expert dataset v2 shard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE / "outputs/scale_v1/dataset"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    root = args.dataset.resolve()
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    rows = []
    for item in manifest["rollouts"]:
        metrics = item.get("closed_loop_metrics", {})
        rows.append({
            "episode_id": item["episode_id"], "maneuver": item["maneuver_type"],
            "admitted": item["admitted_as_training_label"],
            "solutions": item.get("solution_count", 0),
            "clearance_m": metrics.get("minimum_obstacle_clearance_m"),
            "actual_side": metrics.get("detected_pass_side"),
            "reasons": item.get("rejection_reasons", []),
        })
    payload = {
        "contract_version": manifest["contract_version"],
        "episodes": len(manifest["episode_ids"]), "rollouts": len(rows),
        "accepted_solutions": len(manifest["accepted_solution_ids"]),
        "duplicates": len(manifest["duplicate_solutions"]),
        "rejected_rollouts": len(manifest["rejected_rollout_ids"]), "rows": rows,
    }
    (root / "screening_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    lines = ["# Expert-data screening summary", "",
             f"Episodes: {payload['episodes']}; accepted solutions: {payload['accepted_solutions']}; "
             f"rejected rollouts: {payload['rejected_rollouts']}; duplicates: {payload['duplicates']}.", "",
             "| Episode | Maneuver | Admitted | Solutions | Clearance (m) | Actual side | Reason |",
             "|---|---|---:|---:|---:|---|---|"]
    for row in rows:
        clearance = "-" if row["clearance_m"] is None else f"{row['clearance_m']:.3f}"
        lines.append(f"| {row['episode_id']} | {row['maneuver']} | {row['admitted']} | "
                     f"{row['solutions']} | {clearance} | {row['actual_side'] or '-'} | "
                     f"{', '.join(row['reasons']) or '-'} |")
    (root / "SCREENING_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
