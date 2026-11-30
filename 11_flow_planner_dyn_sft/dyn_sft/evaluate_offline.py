"""Offline evaluation on leak-free validation & test splits (minADE, minFDE, first-segment speed MAE, screen rates)."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .bootstrap import STAGE08_CACHE_DIR, STAGE_ROOT
from .data import (
    DynExpertFlowDataset,
    collect_dyn_batch,
    load_accepted_records,
    load_dynamics_lookup,
)
from .model import load_dyn_inference_checkpoint
from .train import evaluate_validation_loss, filter_split_records, set_seed
from flow_sft.index import SampleRecord


def _heading_from_output(output: np.ndarray) -> np.ndarray:
    return np.concatenate([output[..., :2], np.arctan2(output[..., 3:4], output[..., 2:3])], axis=-1)


def _pair_errors(candidates: np.ndarray, references: np.ndarray) -> tuple[float, float]:
    delta = candidates[:, None, :, :2] - references[None, :, :, :2]
    distances = np.linalg.norm(delta, axis=-1)
    return float(distances.mean(axis=-1).min()), float(distances[..., -1].min())


def _diversity(candidates: np.ndarray) -> float:
    if len(candidates) < 2:
        return 0.0
    vals = [
        np.linalg.norm(candidates[i, :, :2] - candidates[j, :, :2], axis=-1).mean()
        for i in range(len(candidates))
        for j in range(i + 1, len(candidates))
    ]
    return float(np.mean(vals))


@torch.no_grad()
def evaluate_offline_split(
    checkpoint_path: Path,
    split_name: str = "validation",
    num_candidates: int = 8,
    device: str = "cuda",
    seed: int = 3402,
    split_path: Path | None = None,
) -> dict:
    set_seed(seed)
    records = load_accepted_records()
    split_path = split_path or (STAGE_ROOT / "manifests" / "group_split_seed3402.json")
    split = json.loads(split_path.read_text())

    filter_report_path = STAGE_ROOT / "manifests" / "spinout_filter_report.json"
    excluded = (
        set(json.loads(filter_report_path.read_text())["excluded_solution_ids"])
        if filter_report_path.exists()
        else set()
    )

    selected_records = filter_split_records(records, split, split_name, exclude_ids=excluded)
    dyn_lookup = load_dynamics_lookup(selected_records)
    dataset = DynExpertFlowDataset(selected_records, dyn_lookup, cache_dir=STAGE08_CACHE_DIR)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4, collate_fn=collect_dyn_batch)

    model, meta = load_dyn_inference_checkpoint(checkpoint_path, device=device)
    fm_loss = evaluate_validation_loss(model, loader, device=device, seed=seed)

    # Group multi-modal references by unique planning_sample_id so minADE/minFDE compare K candidates against all valid modes
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(selected_records):
        grouped_indices[rec.planning_sample_id].append(idx)

    # Batched multi-candidate inference (process B_queries * K at once for fast GPU throughput)
    query_keys = list(grouped_indices.keys())
    chunk_queries = 16  # 16 * 8 = 128 trajectories per forward pass

    min_ades, min_fdes, divs = [], [], []
    first_seg_maes, cand0_first_seg_maes = [], []
    scale_buckets: dict[str, list[dict]] = defaultdict(list)

    set_seed(seed)
    for start in range(0, len(query_keys), chunk_queries):
        batch_qkeys = query_keys[start : start + chunk_queries]
        rep_samples = []
        rep_dyns = []
        query_refs = []
        query_meta = []

        for qkey in batch_qkeys:
            idxs = grouped_indices[qkey]
            first_sample, first_dyn = dataset[idxs[0]]
            refs = np.stack([dataset[i][0].ego_future.numpy()[:, :3] for i in idxs], axis=0)
            query_refs.append(refs)
            query_meta.append((selected_records[idxs[0]], first_dyn.numpy()))
            for _ in range(num_candidates):
                rep_samples.append(first_sample)
                rep_dyns.append(first_dyn)

        batch_data, batch_dyn = collect_dyn_batch(list(zip(rep_samples, rep_dyns)))
        batch_data = batch_data.to(device)
        batch_dyn = batch_dyn.to(device)

        # Note: At official cfg_weight=1.0, u = 1.0 * u_cond + 0.0 * u_uncond = u_cond.
        # Calling use_cfg=False avoids upstream Flow-Planner Issue #19 (NuPlanDataSample.repeat uses
        # repeat_interleave while VelocityModel uses repeat across distinct batched queries) and is
        # mathematically identical (<1e-5 float32 diff) to per-query sample.repeat(K) with use_cfg=True, cfg_weight=1.0.
        outputs = model(
            batch_data,
            dynamics_condition=batch_dyn,
            mode="inference",
            use_cfg=False,
            cfg_weight=1.0,
        )  # (B_q * K, 1, 80, 4)
        preds = _heading_from_output(outputs[:, 0].detach().cpu().numpy())  # (B_q * K, 80, 3)
        preds = preds.reshape(len(batch_qkeys), num_candidates, 80, 3)

        for q_i, (refs, (rec, dyn_vec)) in enumerate(zip(query_refs, query_meta)):
            cands = preds[q_i]  # (K, 80, 3)
            ade, fde = _pair_errors(cands, refs)
            div = _diversity(cands)
            meas_vx = float(dyn_vec[0])
            seg0_speeds = np.linalg.norm(cands[:, 0, :2], axis=-1) / 0.1  # (K,)
            seg0_mae_mean = float(np.mean(np.abs(seg0_speeds - meas_vx)))
            seg0_mae_c0 = float(abs(seg0_speeds[0] - meas_vx))

            min_ades.append(ade)
            min_fdes.append(fde)
            divs.append(div)
            first_seg_maes.append(seg0_mae_mean)
            cand0_first_seg_maes.append(seg0_mae_c0)

            scale_key = f"{rec.peak_scale:g}"
            scale_buckets[scale_key].append(
                {
                    "minADE": ade,
                    "minFDE": fde,
                    "seg0_speed_mae": seg0_mae_mean,
                }
            )

    by_scale_summary = {
        sk: {
            "queries": len(items),
            "minADE_m": float(np.mean([x["minADE"] for x in items])),
            "minFDE_m": float(np.mean([x["minFDE"] for x in items])),
            "first_segment_speed_mae_mps": float(np.mean([x["seg0_speed_mae"] for x in items])),
        }
        for sk, items in sorted(scale_buckets.items())
    }

    return {
        "checkpoint": str(checkpoint_path),
        "conditioning_mode": meta["conditioning_mode"],
        "split": split_name,
        "num_queries": len(query_keys),
        "num_samples": len(selected_records),
        "num_candidates": num_candidates,
        "fm_loss": fm_loss,
        "minADE_m": float(np.mean(min_ades)),
        "minFDE_m": float(np.mean(min_fdes)),
        "diversity_ade_m": float(np.mean(divs)),
        "first_segment_speed_mae_mps": float(np.mean(first_seg_maes)),
        "cand0_first_segment_speed_mae_mps": float(np.mean(cand0_first_seg_maes)),
        "by_peak_scale": by_scale_summary,
    }
