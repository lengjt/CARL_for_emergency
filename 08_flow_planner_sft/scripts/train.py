#!/usr/bin/env python3
"""Train SFT-NoDyn from the released EMA-compatible Flow Planner weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from flow_sft.index import read_index
from flow_sft.split import load_split
from flow_sft.training import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("08_flow_planner_sft/config/sft_nodyn.yaml"))
    parser.add_argument("--index", type=Path, default=Path("08_flow_planner_sft/manifests/accepted_samples.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("08_flow_planner_sft/manifests/split_seed3402.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-validation-batches", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for key, value in {
        "device": args.device,
        "output_dir": str(args.output_dir) if args.output_dir else None,
        "epochs": args.epochs,
        "max_train_batches": args.max_train_batches,
        "max_validation_batches": args.max_validation_batches,
    }.items():
        if value is not None:
            config[key] = value
    report = train(config, read_index(args.index), load_split(args.split))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
