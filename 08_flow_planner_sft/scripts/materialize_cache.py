#!/usr/bin/env python3
"""Materialize official adapter tensors without changing frozen expert data."""
from __future__ import annotations

import argparse
from pathlib import Path

from flow_sft.adapter import ExpertFlowDataset
from flow_sft.index import read_index
from flow_sft.split import load_split
from flow_sft.training import filter_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("08_flow_planner_sft/manifests/accepted_samples.jsonl"))
    parser.add_argument("--split-manifest", type=Path, default=Path("08_flow_planner_sft/manifests/split_seed3402.json"))
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--cache-dir", type=Path, default=Path("08_flow_planner_sft/cache/tensors"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    records = filter_records(read_index(args.index), load_split(args.split_manifest), args.split)
    if args.limit is not None:
        records = records[: args.limit]
    dataset = ExpertFlowDataset(records, args.cache_dir)
    for index in range(len(dataset)):
        dataset[index]
        if (index + 1) % 100 == 0:
            print(f"cached {index + 1}/{len(dataset)}", flush=True)


if __name__ == "__main__":
    main()
