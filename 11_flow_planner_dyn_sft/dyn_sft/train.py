"""Controlled training loop for M0 (NoDyn), M1 (Ego), and M2 (FullDyn) on the Physical-Group Split."""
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

from .bootstrap import MODEL_CONFIG, STAGE08_CACHE_DIR, STAGE_ROOT
from .data import (
    DynExpertFlowDataset,
    audit_and_filter_spinout_slices,
    collect_dyn_batch,
    load_accepted_records,
    load_dynamics_lookup,
    validate_physical_group_split,
)
from .model import (
    ExponentialMovingAverage,
    build_dynamics_model,
    build_optimizer,
    save_dyn_checkpoint,
)
from flow_sft.index import SampleRecord, sha256, validate_frozen_selection


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def filter_split_records(
    records: list[SampleRecord],
    split: dict,
    split_name: str,
    exclude_ids: set[str] | None = None,
) -> list[SampleRecord]:
    episodes = set(split["episodes"][split_name])
    excluded = exclude_ids or set()
    return [r for r in records if r.episode_id in episodes and r.solution_id not in excluded]


def sampling_weights(records: list[SampleRecord]) -> torch.Tensor:
    episode_count = Counter(row.episode_id for row in records)
    stratum_count = Counter((row.maneuver_type, f"{row.peak_scale:g}") for row in records)
    weights = [
        (1.0 / episode_count[row.episode_id])
        * (1.0 / math.sqrt(stratum_count[(row.maneuver_type, f"{row.peak_scale:g}")]))
        for row in records
    ]
    scale = len(weights) / sum(weights)
    return torch.tensor([w * scale for w in weights], dtype=torch.double)


def loss_components(model, batch_data, batch_dyn) -> dict[str, torch.Tensor]:
    _, raw = model(batch_data, dynamics_condition=batch_dyn, mode="train")
    ego = raw["ego_planning_loss"]
    consistency = raw["consistency_loss"]
    return {
        "ego_planning_loss": ego,
        "consistency_loss": consistency,
        "total_loss": ego + 0.5 * consistency,
    }


@torch.no_grad()
def evaluate_validation_loss(
    model,
    loader: DataLoader,
    device: str,
    max_batches: int | None = None,
    seed: int = 3402,
) -> dict[str, float]:
    model.eval()
    # In validation loss evaluation, disable condition dropout so we measure true conditioned FM loss.
    prev_drop = model.dynamics_embedder.cond_drop_prob
    model.dynamics_embedder.cond_drop_prob = 0.0
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    set_seed(seed)
    totals = defaultdict(float)
    count = 0
    try:
        for index, (batch_data, batch_dyn) in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            batch_data = batch_data.to(device)
            batch_dyn = batch_dyn.to(device)
            values = loss_components(model, batch_data, batch_dyn)
            bsz = int(batch_data.ego_current.shape[0])
            for key, value in values.items():
                totals[key] += float(value.detach().cpu()) * bsz
            count += bsz
    finally:
        model.dynamics_embedder.cond_drop_prob = prev_drop
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    if not count:
        raise RuntimeError("Validation loader produced zero samples")
    return {key: val / count for key, val in totals.items()}


def run_training(config: dict) -> dict:
    device = str(config["device"])
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for formal training, but CUDA is unavailable.")

    seed = int(config["seed"])
    set_seed(seed)
    validate_frozen_selection()

    records = load_accepted_records()
    split_path = Path(config.get("split_path", STAGE_ROOT / "manifests" / "group_split_seed3402.json"))
    split = json.loads(split_path.read_text())
    leakage = validate_physical_group_split(records, split)

    filter_report_path = STAGE_ROOT / "manifests" / "spinout_filter_report.json"
    if filter_report_path.exists():
        filter_report = json.loads(filter_report_path.read_text())
        excluded_train_ids = set(filter_report["excluded_solution_ids"])
    else:
        excluded_train_ids, filter_report = audit_and_filter_spinout_slices(records)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "metrics.jsonl").exists() and not config.get("overwrite", False):
        raise RuntimeError(f"Output directory already contains metrics: {output_dir}")
    if (output_dir / "metrics.jsonl").exists():
        (output_dir / "metrics.jsonl").unlink()

    dyn_lookup = load_dynamics_lookup(records)
    train_records = filter_split_records(
        records, split, "train", exclude_ids=excluded_train_ids if config.get("filter_spinout", True) else None
    )
    # Also exclude the 0-count or spinout-decoupled slices in validation FM loss only if any exist,
    # while keeping validation report explicit.
    val_records = filter_split_records(
        records, split, "validation", exclude_ids=excluded_train_ids if config.get("filter_spinout", True) else None
    )

    cache_dir = Path(config.get("cache_dir", STAGE08_CACHE_DIR))
    train_set = DynExpertFlowDataset(train_records, dyn_lookup, cache_dir=cache_dir)
    val_set = DynExpertFlowDataset(val_records, dyn_lookup, cache_dir=cache_dir)

    gen = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        sampling_weights(train_records), num_samples=len(train_records), replacement=True, generator=gen
    )
    loader_kwargs = {
        "batch_size": int(config["batch_size"]),
        "num_workers": int(config["num_workers"]),
        "collate_fn": collect_dyn_batch,
        "pin_memory": device == "cuda",
    }
    train_loader = DataLoader(train_set, sampler=sampler, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_kwargs)

    pretrained_path = Path(config["pretrained_checkpoint"])
    model, preload_report = build_dynamics_model(
        device=device,
        conditioning_mode=config["conditioning_mode"],
        cond_drop_prob=float(config.get("cond_drop_prob", 0.20)),
        mlp_dim=int(config.get("dynamics_mlp_dim", 128)),
        pretrained_checkpoint=pretrained_path,
    )
    optimizer = build_optimizer(
        model,
        encoder_lr=float(config["encoder_lr"]),
        decoder_lr=float(config["decoder_lr"]),
        dynamics_lr=float(config.get("dynamics_lr", 1.0e-4)),
        weight_decay=float(config["weight_decay"]),
    )
    epochs = int(config["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    ema = ExponentialMovingAverage(model, decay=float(config["ema_decay"]))

    (output_dir / "resolved_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    (output_dir / "provenance.json").write_text(
        json.dumps(
            {
                "split_path": str(split_path),
                "split_sha256": sha256(split_path),
                "leakage_check": leakage,
                "train_sample_count": len(train_records),
                "validation_sample_count": len(val_records),
                "excluded_spinout_count_global": len(excluded_train_ids),
                "model_config_sha256": sha256(MODEL_CONFIG),
                "pretrained_checkpoint_sha256": sha256(pretrained_path),
                "torch_version": str(torch.__version__),
                "cuda_runtime": torch.version.cuda,
                "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    history = []
    best_val = float("inf")
    best_epoch = -1
    stale = 0
    started = time.time()

    for epoch in range(epochs):
        model.train()
        accum = defaultdict(float)
        steps = 0
        for step, (batch_data, batch_dyn) in enumerate(train_loader):
            if config.get("max_train_batches") is not None and step >= int(config["max_train_batches"]):
                break
            batch_data = batch_data.to(device)
            batch_dyn = batch_dyn.to(device)
            optimizer.zero_grad(set_to_none=True)
            values = loss_components(model, batch_data, batch_dyn)
            values["total_loss"].backward()
            grad_norm = nn_utils.clip_grad_norm_(
                model.parameters(), float(config["gradient_clip_norm"]), error_if_nonfinite=True
            )
            optimizer.step()
            ema.update(model)
            for k, v in values.items():
                accum[k] += float(v.detach().cpu())
            accum["gradient_norm"] += float(grad_norm.detach().cpu())
            steps += 1
            if steps % 200 == 0:
                print(
                    f"[{config['name']}] epoch={epoch + 1}/{epochs} step={steps}/{len(train_loader)} "
                    f"loss={accum['total_loss'] / steps:.6f}",
                    flush=True,
                )
        if not steps:
            raise RuntimeError("Training loader produced zero batches")
        scheduler.step()

        train_metrics = {k: v / steps for k, v in accum.items()}
        val_metrics = evaluate_validation_loss(
            ema.shadow,
            val_loader,
            device=device,
            max_batches=config.get("max_validation_batches"),
            seed=seed,
        )
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "lr": {g.get("name", str(i)): g["lr"] for i, g in enumerate(optimizer.param_groups)},
            "elapsed_seconds": time.time() - started,
        }
        history.append(row)
        print(f"[{config['name']}] " + json.dumps(row, sort_keys=True), flush=True)
        with (output_dir / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

        ckpt_dir = output_dir / "checkpoints"
        save_dyn_checkpoint(ckpt_dir / "latest.pth", model, ema, optimizer, scheduler, epoch, row, config)
        if val_metrics["total_loss"] < best_val:
            best_val = val_metrics["total_loss"]
            best_epoch = epoch
            stale = 0
            save_dyn_checkpoint(ckpt_dir / "best.pth", model, ema, optimizer, scheduler, epoch, row, config)
            torch.save(
                {
                    "format_version": 2,
                    "conditioning_mode": model.conditioning_mode,
                    "ema_state_dict": ema.state_dict(),
                    "epoch": epoch,
                    "config": config,
                },
                ckpt_dir / "ema.pth",
            )
        else:
            stale += 1
        if stale >= int(config.get("early_stopping_patience", 6)):
            print(f"[{config['name']}] Early stopping triggered at epoch {epoch + 1}", flush=True)
            break

    total_wall = time.time() - started
    report = {
        "name": config["name"],
        "conditioning_mode": config["conditioning_mode"],
        "completed": True,
        "wall_seconds": total_wall,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "pretrained_load": preload_report,
        "best_checkpoint": str(output_dir / "checkpoints" / "best.pth"),
        "ema_checkpoint": str(output_dir / "checkpoints" / "ema.pth"),
        "ema_sha256": sha256(output_dir / "checkpoints" / "ema.pth"),
        "history": history,
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
