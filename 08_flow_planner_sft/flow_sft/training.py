"""Single-device SFT-NoDyn training loop with official Flow Matching losses."""
from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.utils as nn_utils
from torch.utils.data import DataLoader, WeightedRandomSampler

from flow_planner.data.utils.collect import collect_batch

from .adapter import ExpertFlowDataset
from .index import SampleRecord, validate_frozen_selection, sha256
from .bootstrap import MODEL_CONFIG
from .split import validate_no_leakage
from .modeling import (
    ExponentialMovingAverage,
    build_official_model,
    load_checkpoint_strict,
    optimizer_for_sft,
    resume_training_checkpoint,
    save_training_checkpoint,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def filter_records(records: list[SampleRecord], split: dict, name: str) -> list[SampleRecord]:
    episodes = set(split["episodes"][name])
    return [record for record in records if record.episode_id in episodes]


def sampling_weights(records: list[SampleRecord]) -> torch.Tensor:
    episode_count = Counter(row.episode_id for row in records)
    stratum_count = Counter((row.maneuver_type, f"{row.peak_scale:g}") for row in records)
    weights = [
        (1.0 / episode_count[row.episode_id]) * (1.0 / math.sqrt(stratum_count[(row.maneuver_type, f"{row.peak_scale:g}")]))
        for row in records
    ]
    scale = len(weights) / sum(weights)
    return torch.tensor([value * scale for value in weights], dtype=torch.double)


def loss_components(model, batch) -> dict[str, torch.Tensor]:
    _, raw = model(batch, mode="train")
    ego = raw["ego_planning_loss"]
    consistency = raw["consistency_loss"]
    return {"ego_planning_loss": ego, "consistency_loss": consistency, "total_loss": ego + 0.5 * consistency}


@torch.no_grad()
def validation_loss(model, loader, device: str, max_batches: int | None = None, seed: int = 3402) -> dict:
    model.eval()
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    set_seed(seed)
    totals = defaultdict(float)
    count = 0
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        batch = batch.to(device)
        values = loss_components(model, batch)
        for key, value in values.items():
            totals[key] += float(value.detach().cpu()) * batch.ego_current.shape[0]
        count += batch.ego_current.shape[0]
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)
    if not count:
        raise RuntimeError("Validation loader produced no batches")
    return {key: value / count for key, value in totals.items()}


def train(config: dict, records: list[SampleRecord], split: dict) -> dict:
    device = config["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; formal SFT training was not started")
    set_seed(int(config["seed"]))
    validate_frozen_selection()
    validate_no_leakage(records, split)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "metrics.jsonl").exists() and not config.get("resume"):
        raise RuntimeError(f"Output already contains metrics; use a fresh output directory: {output_dir}")
    (output_dir / "resolved_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    (output_dir / "split_manifest.json").write_text(json.dumps(split, indent=2, sort_keys=True) + "\n")
    (output_dir / "provenance.json").write_text(json.dumps({
        "model_config_sha256": sha256(MODEL_CONFIG),
        "pretrained_checkpoint_sha256": sha256(Path(config["pretrained_checkpoint"])),
        "torch_version": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }, indent=2) + "\n")

    train_records = filter_records(records, split, "train")
    validation_records = filter_records(records, split, "validation")
    cache_dir = Path(config["cache_dir"]) if config.get("cache_dir") else None
    train_set = ExpertFlowDataset(train_records, cache_dir)
    validation_set = ExpertFlowDataset(validation_records, cache_dir)
    generator = torch.Generator().manual_seed(int(config["seed"]))
    sampler = WeightedRandomSampler(
        sampling_weights(train_records), num_samples=len(train_records), replacement=True, generator=generator
    )
    loader_kwargs = {
        "batch_size": int(config["batch_size"]),
        "num_workers": int(config["num_workers"]),
        "collate_fn": collect_batch,
        "pin_memory": device == "cuda",
    }
    train_loader = DataLoader(train_set, sampler=sampler, drop_last=False, **loader_kwargs)
    validation_loader = DataLoader(validation_set, shuffle=False, drop_last=False, **loader_kwargs)

    model, _ = build_official_model(device)
    preload_report = load_checkpoint_strict(model, Path(config["pretrained_checkpoint"]))
    optimizer = optimizer_for_sft(
        model,
        encoder_lr=float(config["encoder_lr"]),
        decoder_lr=float(config["decoder_lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(config["epochs"])))
    ema = ExponentialMovingAverage(model, decay=float(config["ema_decay"]))
    start_epoch = 0
    if config.get("resume"):
        resume = resume_training_checkpoint(Path(config["resume"]), model, ema, optimizer, scheduler, device)
        start_epoch = resume["epoch"] + 1

    history = []
    best = float("inf")
    stale = 0
    started = time.time()
    for epoch in range(start_epoch, int(config["epochs"])):
        model.train()
        accum = defaultdict(float)
        steps = 0
        for step, batch in enumerate(train_loader):
            if config.get("max_train_batches") is not None and step >= int(config["max_train_batches"]):
                break
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            values = loss_components(model, batch)
            values["total_loss"].backward()
            grad_norm = nn_utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip_norm"]), error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            for key, value in values.items():
                accum[key] += float(value.detach().cpu())
            accum["gradient_norm"] += float(grad_norm.detach().cpu())
            steps += 1
            if steps % 100 == 0:
                print(f"epoch={epoch + 1} batch={steps}/{len(train_loader)} loss={accum['total_loss'] / steps:.6f}", flush=True)
        if not steps:
            raise RuntimeError("Training loader produced no batches")
        scheduler.step()
        train_metrics = {key: value / steps for key, value in accum.items()}
        val_metrics = validation_loss(
            ema.shadow,
            validation_loader,
            device,
            max_batches=config.get("max_validation_batches"),
            seed=int(config["seed"]),
        )
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "lr": {group.get("name", str(index)): group["lr"] for index, group in enumerate(optimizer.param_groups)},
            "elapsed_seconds": time.time() - started,
        }
        history.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        with (output_dir / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        latest = output_dir / "checkpoints" / "latest.pth"
        save_training_checkpoint(latest, model, ema, optimizer, scheduler, epoch, row, config)
        if val_metrics["total_loss"] < best:
            best = val_metrics["total_loss"]
            stale = 0
            save_training_checkpoint(output_dir / "checkpoints" / "best.pth", model, ema, optimizer, scheduler, epoch, row, config)
        else:
            stale += 1
        if stale >= int(config["early_stopping_patience"]):
            break
    report = {
        "completed": True,
        "pretrained_load": preload_report,
        "epochs_completed": len(history),
        "best_validation_loss": best,
        "history": history,
        "checkpoint": str(output_dir / "checkpoints" / "best.pth"),
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
