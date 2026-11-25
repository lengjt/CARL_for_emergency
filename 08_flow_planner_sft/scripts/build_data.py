#!/usr/bin/env python3
"""Validate the frozen baseline and generate deterministic index/split manifests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from flow_sft.index import build_episode_catalog, build_index, validate_frozen_selection, write_index
from flow_sft.split import create_grouped_split, validate_no_leakage, write_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("08_flow_planner_sft/manifests"))
    parser.add_argument("--seed", type=int, default=3402)
    args = parser.parse_args()
    validation = validate_frozen_selection()
    records = build_index()
    catalog = build_episode_catalog()
    split = create_grouped_split(records, args.seed, catalog)
    leakage = validate_no_leakage(records, split)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_index(records, args.output_dir / "accepted_samples.jsonl")
    write_split(split, args.output_dir / "split_seed3402.json")
    report = {
        "baseline_validation": validation,
        "accepted_samples": len(records),
        "selected_episodes": len(catalog),
        "episodes_with_accepted_samples": len({row.episode_id for row in records}),
        "leakage": leakage,
    }
    (args.output_dir / "build_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
