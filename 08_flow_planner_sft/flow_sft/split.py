"""Deterministic grouped and approximately stratified episode splits."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .index import SampleRecord

SPLITS = ("train", "validation", "test")


def _stable_noise(seed: int, value: str) -> float:
    raw = hashlib.sha256(f"{seed}:{value}".encode()).digest()[:8]
    return int.from_bytes(raw, "big") / 2**64


def create_grouped_split(
    records: list[SampleRecord], seed: int = 3402, episode_catalog: dict[str, dict] | None = None
) -> dict:
    by_episode: dict[str, list[SampleRecord]] = defaultdict(list)
    for record in records:
        by_episode[record.episode_id].append(record)
    episode_catalog = episode_catalog or {
        key: {
            "dataset": rows[0].dataset,
            "initial_lane": rows[0].initial_lane,
            "initial_speed_mps": rows[0].initial_speed_mps,
            "peak_scale": rows[0].peak_scale,
            "obstacle_position": rows[0].obstacle_position,
        }
        for key, rows in by_episode.items()
    }
    episodes = []
    for episode_id, metadata in episode_catalog.items():
        rows = by_episode.get(episode_id, [])
        maneuvers = "+".join(sorted({row.maneuver_type for row in rows})) or "no_accepted_solution"
        stratum = "|".join(
            [
                str(metadata["dataset"]),
                str(metadata["initial_lane"]),
                f"v={metadata['initial_speed_mps']:g}",
                f"s={metadata['peak_scale']:g}",
                str(metadata["obstacle_position"]),
                maneuvers,
            ]
        )
        episodes.append((episode_id, stratum, len(rows)))

    grouped: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    for item in episodes:
        grouped[item[1]].append(item)
    assignments: dict[str, str] = {}
    target = {"train": 0.70, "validation": 0.15, "test": 0.15}
    counts = Counter()
    # Rarest strata first; stable seeded ordering within each stratum.
    for stratum in sorted(grouped, key=lambda key: (len(grouped[key]), key)):
        group = sorted(grouped[stratum], key=lambda item: _stable_noise(seed, item[0]))
        local = Counter()
        for episode_id, _, sample_count in group:
            split = min(
                SPLITS,
                key=lambda name: (
                    local[name] / max(1, len(group)) - target[name],
                    counts[name] / max(1, len(episodes)) - target[name],
                    SPLITS.index(name),
                ),
            )
            assignments[episode_id] = split
            local[split] += 1
            counts[split] += 1

    # Tiny/singleton strata can bias the greedy pass. Move whole episodes until
    # global episode counts match the exact rounded 70/15/15 targets.
    n = len(episodes)
    desired = {"train": round(n * 0.70), "validation": round(n * 0.15)}
    desired["test"] = n - desired["train"] - desired["validation"]
    current = Counter(assignments.values())
    candidates = sorted(episodes, key=lambda item: (_stable_noise(seed + 1, item[0]), item[0]))
    while current != Counter(desired):
        source = next((name for name in SPLITS if current[name] > desired[name]), None)
        dest = next((name for name in SPLITS if current[name] < desired[name]), None)
        if source is None or dest is None:
            break
        episode_id = next(item[0] for item in candidates if assignments[item[0]] == source)
        assignments[episode_id] = dest
        current[source] -= 1
        current[dest] += 1

    result = {
        "version": 1,
        "seed": seed,
        "group_key": "episode_id",
        "ratios": target,
        "episodes": {name: sorted(key for key, value in assignments.items() if value == name) for name in SPLITS},
    }
    result["counts"] = {
        name: {
            "episodes": len(result["episodes"][name]),
            "samples": sum(len(by_episode.get(key, [])) for key in result["episodes"][name]),
            "planning_samples": len({row.planning_sample_id for key in result["episodes"][name] for row in by_episode.get(key, [])}),
        }
        for name in SPLITS
    }
    result["stratification"] = {}
    for name in SPLITS:
        distribution = {key: Counter() for key in ("dataset", "initial_lane", "initial_speed_mps", "peak_scale", "obstacle_position", "maneuver_type")}
        for episode_id in result["episodes"][name]:
            metadata = episode_catalog[episode_id]
            for key in ("dataset", "initial_lane", "initial_speed_mps", "peak_scale", "obstacle_position"):
                distribution[key][str(metadata[key])] += 1
            maneuvers = {row.maneuver_type for row in by_episode.get(episode_id, [])} or {"no_accepted_solution"}
            for maneuver in maneuvers:
                distribution["maneuver_type"][maneuver] += 1
        result["stratification"][name] = {
            key: dict(sorted(counter.items())) for key, counter in distribution.items()
        }
    validate_no_leakage(records, result)
    return result


def validate_no_leakage(records: list[SampleRecord], manifest: dict) -> dict:
    episode_sets = {name: set(manifest["episodes"][name]) for name in SPLITS}
    if any(episode_sets[a] & episode_sets[b] for i, a in enumerate(SPLITS) for b in SPLITS[i + 1 :]):
        raise RuntimeError("episode_id leakage across splits")
    planning = {name: set() for name in SPLITS}
    mapping = {episode: name for name in SPLITS for episode in episode_sets[name]}
    for row in records:
        if row.episode_id not in mapping:
            raise RuntimeError(f"Unassigned episode: {row.episode_id}")
        planning[mapping[row.episode_id]].add(row.planning_sample_id)
    if any(planning[a] & planning[b] for i, a in enumerate(SPLITS) for b in SPLITS[i + 1 :]):
        raise RuntimeError("planning_sample_id leakage across splits")
    return {
        "episode_overlap": 0,
        "planning_sample_overlap": 0,
        "episode_counts": {name: len(episode_sets[name]) for name in SPLITS},
        "planning_sample_counts": {name: len(planning[name]) for name in SPLITS},
    }


def write_split(manifest: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def load_split(path: Path) -> dict:
    return json.loads(path.read_text())
