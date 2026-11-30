"""Leak-free physical-group split, spin-out slice filter, and dynamics-aware dataset."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

from .bootstrap import (
    REPO_ROOT,
    STAGE08_CACHE_DIR,
    STAGE08_MANIFEST,
    STAGE09_ROOT,
    STAGE_ROOT,
)
from flow_planner.data.dataset.nuplan import NuPlanDataSample
from flow_planner.data.utils.collect import collect_batch
from flow_sft.adapter import EXPECTED_SHAPES, ExpertFlowDataset, validate_shapes
from flow_sft.index import SampleRecord, build_episode_catalog, sha256, validate_frozen_selection

SPLITS = ("train", "validation", "test")
DYNAMICS_COLUMNS = (
    "longitudinal_velocity_mps",
    "lateral_velocity_mps",
    "yaw_rate_radps",
    "tire_steering_angle_rad",
    "ocd_internal_mf52_peak_scale",
)


def dataset_family(dataset_name: str) -> str:
    return "single" if dataset_name == "scale_v1" else "three_lane"


def physical_group_key(dataset_name: str, initial_lane: str, obstacle_position: str, initial_speed_mps: float) -> str:
    return f"{dataset_family(dataset_name)}|{initial_lane}|{obstacle_position}|v={float(initial_speed_mps):g}"


def record_physical_group(record: SampleRecord) -> str:
    return physical_group_key(
        record.dataset, record.initial_lane, record.obstacle_position, record.initial_speed_mps
    )


def load_accepted_records(manifest_path: Path = STAGE08_MANIFEST) -> list[SampleRecord]:
    validate_frozen_selection()
    records = [SampleRecord(**json.loads(line)) for line in manifest_path.read_text().splitlines() if line.strip()]
    if len(records) != 16247:
        raise RuntimeError(f"Expected 16247 accepted samples, got {len(records)}")
    return records


def load_dynamics_lookup(records: Iterable[SampleRecord]) -> dict[str, np.ndarray]:
    """Load 5D dynamics_condition vectors for all records from frozen reference_solutions.npz."""
    by_rollout: dict[str, list[SampleRecord]] = defaultdict(list)
    for row in records:
        by_rollout[row.rollout_dir].append(row)
    lookup: dict[str, np.ndarray] = {}
    for rollout_dir, rows in by_rollout.items():
        npz = np.load(Path(rollout_dir) / "reference_solutions.npz")
        solution_ids = npz["solution_ids"].astype(str)
        conditions = npz["dynamics_condition"].astype(np.float32)
        for row in rows:
            if solution_ids[row.solution_index] != row.solution_id:
                raise RuntimeError(f"Solution ID mismatch for {row.solution_id}")
            vec = conditions[row.solution_index]
            if vec.shape != (5,) or not np.isfinite(vec).all():
                raise RuntimeError(f"Invalid dynamics_condition for {row.solution_id}: {vec}")
            lookup[row.solution_id] = vec
    return lookup


def audit_and_filter_spinout_slices(
    records: list[SampleRecord],
    max_abs_vy_mps: float = 1.0,
    max_abs_yaw_rate_radps: float = 0.6,
) -> tuple[set[str], dict]:
    """Identify post-spinout / tracker-decoupled query slices without touching frozen data."""
    by_rollout: dict[str, list[SampleRecord]] = defaultdict(list)
    for row in records:
        by_rollout[row.rollout_dir].append(row)

    excluded_solution_ids: set[str] = set()
    flagged_rollouts = []
    for rollout_dir in sorted(by_rollout):
        rows = by_rollout[rollout_dir]
        p = Path(rollout_dir)
        executed = np.load(p / "executed_trajectory.npz")["trajectory"]
        # executed columns: rel_time(0), ts_us(1), x(2), y(3), heading(4), speed(5), vx(6), vy(7), yaw_rate(8)...
        exec_times_us = executed[:, 1]
        exec_vy = np.abs(executed[:, 7])
        exec_yr = np.abs(executed[:, 8])
        spin_mask = (exec_vy > max_abs_vy_mps) | (exec_yr > max_abs_yaw_rate_radps)

        npz = np.load(p / "reference_solutions.npz")
        dyn_all = npz["dynamics_condition"]
        ref_global = npz["reference_global"]  # (N, 81, 8): col 0 is timestamp_us

        first_spin_ts_us = float(exec_times_us[np.flatnonzero(spin_mask)[0]]) if np.any(spin_mask) else None
        rollout_excluded = []
        for row in rows:
            idx = row.solution_index
            vx, vy, yr, _, _ = dyn_all[idx]
            query_ts_us = float(ref_global[idx, 0, 0])
            query_unstable = (
                abs(float(vy)) > max_abs_vy_mps
                or abs(float(yr)) > max_abs_yaw_rate_radps
                or (float(vx) < 0.2 and abs(float(vy)) > 0.3)
            )
            in_spin_tail = first_spin_ts_us is not None and query_ts_us >= first_spin_ts_us - 1e3
            if query_unstable or in_spin_tail:
                excluded_solution_ids.add(row.solution_id)
                rollout_excluded.append(
                    {
                        "solution_id": row.solution_id,
                        "query_timestamp_us": query_ts_us,
                        "vx_mps": float(vx),
                        "vy_mps": float(vy),
                        "yaw_rate_radps": float(yr),
                    }
                )
        if first_spin_ts_us is not None or rollout_excluded:
            flagged_rollouts.append(
                {
                    "rollout_id": rows[0].rollout_id,
                    "episode_id": rows[0].episode_id,
                    "maneuver_type": rows[0].maneuver_type,
                    "peak_scale": rows[0].peak_scale,
                    "initial_speed_mps": rows[0].initial_speed_mps,
                    "max_exec_abs_vy_mps": float(exec_vy.max()),
                    "max_exec_abs_yaw_rate_radps": float(exec_yr.max()),
                    "first_spin_rel_time_s": float(executed[np.flatnonzero(spin_mask)[0], 0])
                    if np.any(spin_mask)
                    else None,
                    "total_accepted_in_rollout": len(rows),
                    "excluded_tail_samples": len(rollout_excluded),
                    "retained_pre_spin_samples": len(rows) - len(rollout_excluded),
                    "excluded_details": rollout_excluded,
                }
            )

    report = {
        "thresholds": {
            "max_abs_vy_mps": max_abs_vy_mps,
            "max_abs_yaw_rate_radps": max_abs_yaw_rate_radps,
        },
        "total_accepted_samples": len(records),
        "total_admitted_rollouts": len(by_rollout),
        "flagged_spinout_rollout_count": len(flagged_rollouts),
        "excluded_training_sample_count": len(excluded_solution_ids),
        "retained_sample_count": len(records) - len(excluded_solution_ids),
        "excluded_solution_ids": sorted(excluded_solution_ids),
        "flagged_rollouts": flagged_rollouts,
    }
    return excluded_solution_ids, report


def _stable_noise(seed: int, value: str) -> float:
    raw = hashlib.sha256(f"{seed}:{value}".encode()).digest()[:8]
    return int.from_bytes(raw, "big") / 2**64


def create_physical_group_split(
    records: list[SampleRecord],
    seed: int = 3402,
    episode_catalog: dict[str, dict] | None = None,
) -> dict:
    """Split all 528 episodes by physical group so zero cross-adhesion twins cross splits."""
    episode_catalog = episode_catalog or build_episode_catalog()
    by_episode: dict[str, list[SampleRecord]] = defaultdict(list)
    for row in records:
        by_episode[row.episode_id].append(row)

    phys_groups: dict[str, list[str]] = defaultdict(list)
    group_meta: dict[str, dict] = {}
    for episode_id, meta in sorted(episode_catalog.items()):
        gkey = physical_group_key(
            meta["dataset"], meta["initial_lane"], meta["obstacle_position"], meta["initial_speed_mps"]
        )
        phys_groups[gkey].append(episode_id)
        group_meta[gkey] = {
            "dataset_family": dataset_family(meta["dataset"]),
            "initial_lane": str(meta["initial_lane"]),
            "obstacle_position": str(meta["obstacle_position"]),
            "initial_speed_mps": float(meta["initial_speed_mps"]),
        }

    # Stratify physical groups by (dataset_family, initial_lane, initial_speed_mps)
    strata: dict[str, list[str]] = defaultdict(list)
    for gkey, meta in group_meta.items():
        has_samples = any(len(by_episode.get(ep, [])) > 0 for ep in phys_groups[gkey])
        stratum = f"{meta['dataset_family']}|{meta['initial_lane']}|v={meta['initial_speed_mps']:g}|valid={int(has_samples)}"
        strata[stratum].append(gkey)

    target = {"train": 0.70, "validation": 0.15, "test": 0.15}
    group_assign: dict[str, str] = {}
    global_counts = Counter()
    total_groups = len(phys_groups)

    for stratum in sorted(strata, key=lambda k: (len(strata[k]), k)):
        ordered = sorted(strata[stratum], key=lambda g: _stable_noise(seed, g))
        local_counts = Counter()
        for gkey in ordered:
            split = min(
                SPLITS,
                key=lambda name: (
                    local_counts[name] / max(1, len(ordered)) - target[name],
                    global_counts[name] / max(1, total_groups) - target[name],
                    SPLITS.index(name),
                ),
            )
            group_assign[gkey] = split
            local_counts[split] += 1
            global_counts[split] += 1

    desired = {"train": round(total_groups * 0.70), "validation": round(total_groups * 0.15)}
    desired["test"] = total_groups - desired["train"] - desired["validation"]
    candidates = sorted(phys_groups, key=lambda g: (_stable_noise(seed + 1, g), g))
    while global_counts != Counter(desired):
        source = next((name for name in SPLITS if global_counts[name] > desired[name]), None)
        dest = next((name for name in SPLITS if global_counts[name] < desired[name]), None)
        if source is None or dest is None:
            break
        # Prefer moving a group whose stratum has >1 item in source to preserve coverage
        chosen = None
        for gkey in candidates:
            if group_assign[gkey] != source:
                continue
            meta = group_meta[gkey]
            same_lane_speed = [
                other
                for other, sp in group_assign.items()
                if sp == source
                and group_meta[other]["dataset_family"] == meta["dataset_family"]
                and group_meta[other]["initial_lane"] == meta["initial_lane"]
                and group_meta[other]["initial_speed_mps"] == meta["initial_speed_mps"]
            ]
            if len(same_lane_speed) > 1:
                chosen = gkey
                break
        if chosen is None:
            chosen = next(g for g in candidates if group_assign[g] == source)
        group_assign[chosen] = dest
        global_counts[source] -= 1
        global_counts[dest] += 1

    episodes_by_split = {
        name: sorted(
            ep for gkey, sp in group_assign.items() if sp == name for ep in phys_groups[gkey]
        )
        for name in SPLITS
    }
    groups_by_split = {
        name: sorted(gkey for gkey, sp in group_assign.items() if sp == name)
        for name in SPLITS
    }

    manifest = {
        "version": "physical_group_v1",
        "seed": seed,
        "group_key": "dataset_family|initial_lane|obstacle_position|initial_speed_mps",
        "ratios": target,
        "physical_groups": groups_by_split,
        "episodes": episodes_by_split,
        "counts": {
            name: {
                "physical_groups": len(groups_by_split[name]),
                "episodes": len(episodes_by_split[name]),
                "samples": sum(len(by_episode.get(ep, [])) for ep in episodes_by_split[name]),
                "planning_samples": len(
                    {row.planning_sample_id for ep in episodes_by_split[name] for row in by_episode.get(ep, [])}
                ),
            }
            for name in SPLITS
        },
        "stratification": {},
    }
    for name in SPLITS:
        dist = {
            k: Counter()
            for k in ("dataset", "initial_lane", "initial_speed_mps", "peak_scale", "obstacle_position", "maneuver_type")
        }
        for ep in episodes_by_split[name]:
            meta = episode_catalog[ep]
            for k in ("dataset", "initial_lane", "initial_speed_mps", "peak_scale", "obstacle_position"):
                dist[k][str(meta[k])] += 1
            maneuvers = {r.maneuver_type for r in by_episode.get(ep, [])} or {"no_accepted_solution"}
            for m in maneuvers:
                dist["maneuver_type"][m] += 1
        manifest["stratification"][name] = {k: dict(sorted(c.items())) for k, c in dist.items()}

    leakage = validate_physical_group_split(records, manifest, episode_catalog)
    manifest["leakage_check"] = leakage
    return manifest


def validate_physical_group_split(
    records: list[SampleRecord], manifest: dict, episode_catalog: dict[str, dict] | None = None
) -> dict:
    episode_catalog = episode_catalog or build_episode_catalog()
    ep_sets = {name: set(manifest["episodes"][name]) for name in SPLITS}
    if any(ep_sets[a] & ep_sets[b] for i, a in enumerate(SPLITS) for b in SPLITS[i + 1 :]):
        raise RuntimeError("episode_id leakage across splits")

    ep_to_split = {ep: name for name in SPLITS for ep in ep_sets[name]}
    if set(ep_to_split) != set(episode_catalog):
        raise RuntimeError("Episode split does not cover exact 528-episode catalog")

    planning_sets = {name: set() for name in SPLITS}
    for row in records:
        planning_sets[ep_to_split[row.episode_id]].add(row.planning_sample_id)
    if any(planning_sets[a] & planning_sets[b] for i, a in enumerate(SPLITS) for b in SPLITS[i + 1 :]):
        raise RuntimeError("planning_sample_id leakage across splits")

    phys_sets = {name: set() for name in SPLITS}
    for ep, meta in episode_catalog.items():
        gkey = physical_group_key(
            meta["dataset"], meta["initial_lane"], meta["obstacle_position"], meta["initial_speed_mps"]
        )
        phys_sets[ep_to_split[ep]].add(gkey)
    cross_scale_overlap = sum(
        len(phys_sets[a] & phys_sets[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1 :]
    )
    if cross_scale_overlap != 0:
        raise RuntimeError(f"Cross-adhesion physical group leakage detected: {cross_scale_overlap}")

    return {
        "episode_overlap": 0,
        "planning_sample_overlap": 0,
        "physical_group_cross_adhesion_overlap": 0,
        "physical_group_counts": {name: len(phys_sets[name]) for name in SPLITS},
        "episode_counts": {name: len(ep_sets[name]) for name in SPLITS},
        "planning_sample_counts": {name: len(planning_sets[name]) for name in SPLITS},
    }


def build_validation_cohort_manifest(
    records: list[SampleRecord],
    split_manifest: dict,
    cases_dir: Path,
    seed: int = 3402,
) -> dict:
    """Select 12 stratified three-lane validation episodes (6 low-scale 0.3/0.4 + 6 mid/high-scale 0.5..1.0)."""
    val_episodes = set(split_manifest["episodes"]["validation"])
    by_episode: dict[str, list[SampleRecord]] = defaultdict(list)
    for row in records:
        if row.episode_id in val_episodes and row.dataset != "scale_v1":
            by_episode[row.episode_id].append(row)

    # Candidate pool: qualified validation three-lane episodes
    pool = []
    for ep_id, rows in sorted(by_episode.items()):
        r0 = rows[0]
        ep_data = json.loads(Path(r0.episode_path).read_text())
        maneuvers = sorted({r.maneuver_type for r in rows})
        pool.append(
            {
                "episode_id": ep_id,
                "episode_path": r0.episode_path,
                "dataset": r0.dataset,
                "initial_lane": r0.initial_lane,
                "initial_speed_mps": float(r0.initial_speed_mps),
                "peak_scale": float(r0.peak_scale),
                "obstacle_position": r0.obstacle_position,
                "maneuvers": maneuvers,
                "episode_json": ep_data,
            }
        )

    # Target peak_scale quotas across 12 cases:
    # 3x 0.3, 3x 0.4, 2x 0.5, 1x 0.6, 1x 0.7, 1x 0.85, 1x 1.0 (= 12 cases: 6 low-grip, 6 mid/high-grip)
    desired_scales = [0.3, 0.3, 0.3, 0.4, 0.4, 0.4, 0.5, 0.5, 0.6, 0.7, 0.85, 1.0]
    selected = []
    used_eps = set()
    lane_counts = Counter()
    speed_counts = Counter()
    group_counts = Counter()

    for target_scale in desired_scales:
        candidates = [
            item
            for item in pool
            if abs(item["peak_scale"] - target_scale) < 1e-6 and item["episode_id"] not in used_eps
        ]
        if not candidates:
            raise RuntimeError(f"No qualified validation three-lane episode for scale={target_scale}")
        candidates.sort(
            key=lambda item: (
                group_counts[
                    physical_group_key(
                        item["dataset"], item["initial_lane"], item["obstacle_position"], item["initial_speed_mps"]
                    )
                ],
                lane_counts[item["initial_lane"]],
                speed_counts[item["initial_speed_mps"]],
                # Prefer harder / multi-maneuver or higher-speed cases at low grip
                -item["initial_speed_mps"] if target_scale <= 0.4 else 0.0,
                _stable_noise(seed, item["episode_id"]),
            )
        )
        pick = candidates[0]
        selected.append(pick)
        used_eps.add(pick["episode_id"])
        lane_counts[pick["initial_lane"]] += 1
        speed_counts[pick["initial_speed_mps"]] += 1
        gkey = physical_group_key(
            pick["dataset"], pick["initial_lane"], pick["obstacle_position"], pick["initial_speed_mps"]
        )
        group_counts[gkey] += 1

    # Also try to ensure at least one strict cross-scale pair (0.3 vs 0.7/1.0) in the 12 cases!
    # Check how many physical groups appear >=2 times; that's actually great because same validation group
    # at 0.3 and 0.7/1.0 directly tests cross-adhesion response on the exact same unseen scene!
    # Pick 4 low-scale diagnostic cases (2 at 0.3, 2 at 0.4 spanning different lanes/speeds) for extra seeds [0, 1, 2]
    low_indices = [i for i, item in enumerate(selected) if item["peak_scale"] <= 0.4]
    extra_seed_indices = set(low_indices[:2] + low_indices[3:5])

    cases_dir.mkdir(parents=True, exist_ok=True)
    manifest_cases = []
    for idx, item in enumerate(selected):
        case_id = f"val_case_{idx:02d}"
        ep = item["episode_json"]
        raw_cfg_path = Path(ep["scene_variant"]["scenario_config_path"])
        if not raw_cfg_path.exists():
            raw_cfg_path = (
                REPO_ROOT
                / "07_expert_data_collection"
                / "outputs"
                / raw_cfg_path.parts[-3]
                / raw_cfg_path.parts[-2]
                / raw_cfg_path.parts[-1]
            )
        cfg = yaml.safe_load(raw_cfg_path.read_text())
        cfg["ego_override"]["speed_mps"] = float(item["initial_speed_mps"])
        cfg["project"]["results_dir"] = str(STAGE_ROOT / "runs" / "UNUSED")
        cfg_path = cases_dir / f"{case_id}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        seeds = [0, 1, 2] if idx in extra_seed_indices else [0]
        manifest_cases.append(
            {
                "case_id": case_id,
                "episode_id": item["episode_id"],
                "episode_path": item["episode_path"],
                "config": str(cfg_path.relative_to(REPO_ROOT)),
                "config_sha256": sha256(cfg_path),
                "seeds": seeds,
                "diagnostic_extra_seeds": idx in extra_seed_indices,
                "admitted_expert_maneuvers": item["maneuvers"],
                "metadata": {
                    "dataset": item["dataset"],
                    "initial_lane": item["initial_lane"],
                    "initial_speed_mps": item["initial_speed_mps"],
                    "peak_scale": item["peak_scale"],
                    "obstacle_position": item["obstacle_position"],
                    "physical_group": physical_group_key(
                        item["dataset"], item["initial_lane"], item["obstacle_position"], item["initial_speed_mps"]
                    ),
                },
            }
        )

    protocol_sha = sha256(STAGE09_ROOT / "config" / "protocol.json")
    return {
        "version": "stage11_leakfree_val_cohort_v1",
        "split_source": "11_flow_planner_dyn_sft/manifests/group_split_seed3402.json",
        "split_name": "validation",
        "protocol_path": "09_sft_closed_loop_audit/config/protocol.json",
        "protocol_sha256": protocol_sha,
        "rollouts_per_arm": sum(len(c["seeds"]) for c in manifest_cases),
        "cases": manifest_cases,
    }


class DynExpertFlowDataset(Dataset):
    """Dataset returning (NuPlanDataSample, dynamics_condition[5]) using cached Stage 08 tensors."""

    def __init__(
        self,
        records: list[SampleRecord],
        dynamics_lookup: dict[str, np.ndarray],
        cache_dir: Path = STAGE08_CACHE_DIR,
    ):
        self.records = records
        self.dynamics_lookup = dynamics_lookup
        self.base_dataset = ExpertFlowDataset(records, cache_dir=cache_dir)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[NuPlanDataSample, torch.Tensor]:
        sample = self.base_dataset[index]
        record = self.records[index]
        dyn = torch.from_numpy(self.dynamics_lookup[record.solution_id].copy())
        return sample, dyn


def collect_dyn_batch(items: list[tuple[NuPlanDataSample, torch.Tensor]]) -> tuple[NuPlanDataSample, torch.Tensor]:
    samples = [item[0] for item in items]
    dyns = torch.stack([item[1] for item in items], dim=0)
    return collect_batch(samples), dyns
