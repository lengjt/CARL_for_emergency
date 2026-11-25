#!/usr/bin/env python3
"""Measure expert targets under the released Flow Planner normalization statistics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from flow_sft.index import read_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("08_flow_planner_sft/manifests/accepted_samples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("08_flow_planner_sft/reports/normalization_range.json"))
    args = parser.parse_args()
    records = read_index(args.index)
    chunks = []
    grouped = {}
    for record in records:
        grouped.setdefault(record.rollout_dir, []).append(record)
    for directory, rows in grouped.items():
        labels = np.load(Path(directory) / "reference_solutions.npz")
        accepted_indices = [row.solution_index for row in rows]
        reference = labels["reference_local"][accepted_indices, 1:, :]
        values = np.stack(
            [reference[..., 1], reference[..., 2], np.cos(reference[..., 3]), np.sin(reference[..., 3])], axis=-1
        )
        chunks.append(values.reshape(-1, 4))
    raw = np.concatenate(chunks)
    normalized = (raw - np.asarray([10.0, 0.0, 0.0, 0.0])) / np.asarray([20.0, 20.0, 1.0, 1.0])
    names = ["x", "y", "cos_heading", "sin_heading"]
    report = {
        "sample_count": len(records),
        "point_count": len(normalized),
        "official_mean": [10.0, 0.0, 0.0, 0.0],
        "official_std": [20.0, 20.0, 1.0, 1.0],
        "statistics_reestimated": False,
        "normalized": {
            name: {
                "min": float(normalized[:, index].min()),
                "p01": float(np.quantile(normalized[:, index], 0.01)),
                "p50": float(np.quantile(normalized[:, index], 0.50)),
                "p99": float(np.quantile(normalized[:, index], 0.99)),
                "max": float(normalized[:, index].max()),
            }
            for index, name in enumerate(names)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
