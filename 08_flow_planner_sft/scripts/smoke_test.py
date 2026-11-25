#!/usr/bin/env python3
"""Run one-batch overfit plus backward/EMA/checkpoint/resume/inference smoke checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import flow_sft  # installs paths for the unmodified upstream packages
from flow_planner.data.utils.collect import collect_batch
from flow_sft.adapter import ExpertFlowDataset
from flow_sft.index import read_index
from flow_sft.modeling import (
    ExponentialMovingAverage,
    build_official_model,
    load_checkpoint_strict,
    optimizer_for_sft,
    resume_training_checkpoint,
    save_training_checkpoint,
)
from flow_sft.training import loss_components, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("08_flow_planner_sft/manifests/accepted_samples.jsonl"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--work-dir", type=Path, default=Path("08_flow_planner_sft/runs/smoke"))
    parser.add_argument("--report", type=Path, default=Path("08_flow_planner_sft/reports/smoke_cpu.json"))
    args = parser.parse_args()
    set_seed(3402)
    record = read_index(args.index)[0]
    sample = ExpertFlowDataset([record])[0]
    batch = collect_batch([sample]).to(args.device)
    model, _ = build_official_model(args.device)
    load_report = load_checkpoint_strict(model)
    optimizer = optimizer_for_sft(model, encoder_lr=3e-6, decoder_lr=1e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps))
    ema = ExponentialMovingAverage(model, decay=0.999)
    losses = []
    grad_norms = []
    model.train()
    for _ in range(args.steps):
        # Fixed FM noise/time and CFG draw make this a true one-example overfit diagnostic.
        set_seed(12345)
        optimizer.zero_grad(set_to_none=True)
        values = loss_components(model, batch.copy(args.device))
        values["total_loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        ema.update(model)
        scheduler.step()
        losses.append(float(values["total_loss"].detach().cpu()))
        grad_norms.append(float(grad_norm.detach().cpu()))

    args.work_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.work_dir / "smoke.pth"
    config = {"kind": "cpu_smoke", "steps": args.steps}
    save_training_checkpoint(checkpoint, model, ema, optimizer, scheduler, 0, {"loss": losses[-1]}, config)
    reloaded, _ = build_official_model(args.device)
    reloaded_optimizer = optimizer_for_sft(reloaded, 3e-6, 1e-5, 1e-4)
    reloaded_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(reloaded_optimizer, T_max=max(1, args.steps))
    reloaded_ema = ExponentialMovingAverage(reloaded, decay=0.999)
    resume = resume_training_checkpoint(
        checkpoint, reloaded, reloaded_ema, reloaded_optimizer, reloaded_scheduler, args.device
    )
    reloaded_ema.shadow.eval()
    with torch.no_grad():
        prediction = reloaded_ema.shadow(batch.copy(args.device), mode="inference", use_cfg=False, cfg_weight=1.0)
    report = {
        "completed": True,
        "device": args.device,
        "sample": record.solution_id,
        "pretrained_load": load_report,
        "steps": args.steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "relative_loss_reduction": (losses[0] - losses[-1]) / losses[0],
        "losses": losses,
        "gradient_norms": grad_norms,
        "ema_updated": True,
        "checkpoint_saved": checkpoint.exists(),
        "checkpoint_resume_epoch": resume["epoch"],
        "inference_shape": list(prediction.shape),
        "inference_finite": bool(torch.isfinite(prediction).all()),
    }
    if report["inference_shape"] != [1, 1, 80, 4] or not report["inference_finite"]:
        raise RuntimeError(f"Inference smoke failed: {report}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
