#!/usr/bin/env python3
"""Run offline Flow Matching and multi-candidate trajectory evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from flow_sft.evaluation import evaluate
from flow_sft.index import read_index
from flow_sft.split import load_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=Path("08_flow_planner_sft/manifests/accepted_samples.jsonl"))
    parser.add_argument("--split-manifest", type=Path, default=Path("08_flow_planner_sft/manifests/split_seed3402.json"))
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--loss-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--output", type=Path, default=Path("08_flow_planner_sft/runs/evaluation.json"))
    args = parser.parse_args()
    config = {
        "checkpoint": str(args.checkpoint), "device": args.device, "seed": 3402,
        "split": args.split, "candidates": args.candidates, "max_samples": args.max_samples,
        "output": str(args.output), "cache_dir": "08_flow_planner_sft/cache/tensors",
        "num_workers": args.num_workers, "loss_batch_size": args.loss_batch_size, "cfg_weight": 1.0,
    }
    report = evaluate(config, read_index(args.index), load_split(args.split_manifest))
    print(json.dumps({key: report[key] for key in ("flow_matching_loss", "overall", "grouped")}, indent=2))


if __name__ == "__main__":
    main()
