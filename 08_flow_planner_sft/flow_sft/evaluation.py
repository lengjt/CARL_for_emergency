"""Offline Flow Matching and trajectory screening for SFT-NoDyn."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from flow_planner.data.utils.collect import collect_batch

from .adapter import ExpertFlowDataset
from .index import SampleRecord
from .modeling import build_official_model, load_checkpoint_strict
from .training import filter_records, set_seed, validation_loss


def _heading_from_output(output: np.ndarray) -> np.ndarray:
    return np.concatenate([output[..., :2], np.arctan2(output[..., 3:4], output[..., 2:3])], axis=-1)


def _angle_error(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(first - second), np.cos(first - second))


def _pair_errors(candidates: np.ndarray, references: np.ndarray) -> tuple[float, float]:
    # candidates KxTx3, references RxTx3. minADE/minFDE use xy, matching common planner reporting.
    delta = candidates[:, None, :, :2] - references[None, :, :, :2]
    distances = np.linalg.norm(delta, axis=-1)
    return float(distances.mean(axis=-1).min()), float(distances[..., -1].min())


def _diversity(candidates: np.ndarray) -> float:
    if len(candidates) < 2:
        return 0.0
    values = []
    for first in range(len(candidates)):
        for second in range(first + 1, len(candidates)):
            values.append(np.linalg.norm(candidates[first, :, :2] - candidates[second, :, :2], axis=-1).mean())
    return float(np.mean(values))


def _screen_geometry(candidates: np.ndarray, sample, record: SampleRecord) -> dict:
    episode = json.loads(Path(record.episode_path).read_text())
    obstacle = episode["obstacles"][0]
    query = json.loads((Path(record.rollout_dir) / "planning_inputs.jsonl").read_text().splitlines()[record.solution_index])
    current = query["context"]["ego_history"][-1]
    dx = obstacle["center_x_m"] - current["rear_axle_x_m"]
    dy = obstacle["center_y_m"] - current["rear_axle_y_m"]
    c, s = math.cos(current["heading_rad"]), math.sin(current["heading_rad"])
    obstacle_xy = np.asarray([c * dx + s * dy, -s * dx + c * dy])
    # Conservative center-distance broad phase; reported explicitly as an initial screen.
    collision_radius = 0.5 * math.hypot(5.176 + obstacle["length_m"], 2.297 + obstacle["width_m"])
    collision = np.linalg.norm(candidates[..., :2] - obstacle_xy, axis=-1).min(axis=-1) < collision_radius

    routes = sample.routes.detach().cpu().numpy()
    route_points = routes[..., :2].reshape(-1, 2)
    route_points = route_points[np.any(np.abs(route_points) > 1e-7, axis=-1)]
    if len(route_points):
        distances = np.linalg.norm(candidates[:, :, None, :2] - route_points[None, None, :, :], axis=-1)
        road_departure = distances.min(axis=-1).max(axis=-1) > 6.0
    else:
        road_departure = np.ones(len(candidates), dtype=bool)
    return {
        "any_geometric_collision_screen": bool(collision.any()),
        "collision_candidate_rate": float(collision.mean()),
        "any_route_centerline_departure_screen": bool(road_departure.any()),
        "route_departure_candidate_rate": float(road_departure.mean()),
    }


def evaluate(config: dict, records: list[SampleRecord], split: dict) -> dict:
    device = config["device"]
    set_seed(int(config["seed"]))
    selected = filter_records(records, split, config.get("split", "validation"))
    if config.get("max_samples") is not None:
        selected = selected[: int(config["max_samples"])]
    dataset = ExpertFlowDataset(selected, Path(config["cache_dir"]) if config.get("cache_dir") else None)
    loader = DataLoader(
        dataset,
        batch_size=int(config.get("loss_batch_size", 1)),
        shuffle=False,
        num_workers=int(config.get("num_workers", 0)),
        collate_fn=collect_batch,
    )
    model, _ = build_official_model(device)
    checkpoint_report = load_checkpoint_strict(model, Path(config["checkpoint"]))
    flow_loss = validation_loss(model, loader, device, max_batches=config.get("max_loss_batches"), seed=int(config["seed"]))

    references_by_planning: dict[str, list[np.ndarray]] = defaultdict(list)
    for index, record in enumerate(selected):
        sample = dataset[index]
        references_by_planning[record.planning_sample_id].append(sample.ego_future.detach().cpu().numpy())

    rows = []
    model.eval()
    candidates_per_input = int(config.get("candidates", 4))
    seen_planning = set()
    with torch.no_grad():
        for index, record in enumerate(selected):
            if record.planning_sample_id in seen_planning:
                continue
            seen_planning.add(record.planning_sample_id)
            sample = dataset[index]
            batched = sample.repeat(candidates_per_input).to(device)
            output = model(batched, mode="inference", use_cfg=True, cfg_weight=float(config.get("cfg_weight", 1.0)))
            candidates = _heading_from_output(output[:, 0].detach().cpu().numpy())
            references = np.stack(references_by_planning[record.planning_sample_id])
            min_ade, min_fde = _pair_errors(candidates, references)
            geometry = _screen_geometry(candidates, sample, record)
            rows.append(
                {
                    "episode_id": record.episode_id,
                    "planning_sample_id": record.planning_sample_id,
                    "initial_speed_mps": record.initial_speed_mps,
                    "peak_scale": record.peak_scale,
                    "initial_lane": record.initial_lane,
                    "maneuver_types": sorted(
                        {item.maneuver_type for item in selected if item.planning_sample_id == record.planning_sample_id}
                    ),
                    "minADE_m": min_ade,
                    "minFDE_m": min_fde,
                    "diversity_pairwise_ADE_m": _diversity(candidates),
                    **geometry,
                }
            )
            if len(rows) % 200 == 0:
                print(f"evaluated {len(rows)} planning inputs", flush=True)

    def aggregate(items: list[dict]) -> dict:
        numeric = [
            "minADE_m",
            "minFDE_m",
            "diversity_pairwise_ADE_m",
            "collision_candidate_rate",
            "route_departure_candidate_rate",
        ]
        return {"count": len(items), **{key: float(np.mean([row[key] for row in items])) for key in numeric}}

    grouped = {}
    for field in ("initial_speed_mps", "peak_scale", "initial_lane"):
        values = defaultdict(list)
        for row in rows:
            values[str(row[field])].append(row)
        grouped[field] = {key: aggregate(items) for key, items in sorted(values.items())}
    maneuver_values = defaultdict(list)
    for row in rows:
        for maneuver in row["maneuver_types"]:
            maneuver_values[maneuver].append(row)
    grouped["maneuver_type"] = {key: aggregate(items) for key, items in sorted(maneuver_values.items())}

    report = {
        "checkpoint_load": checkpoint_report,
        "split": config.get("split", "validation"),
        "flow_matching_loss": flow_loss,
        "overall": aggregate(rows),
        "grouped": grouped,
        "screening_note": "Collision and route checks are conservative geometric initial screens, not closed-loop metrics.",
        "rows": rows,
    }
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
