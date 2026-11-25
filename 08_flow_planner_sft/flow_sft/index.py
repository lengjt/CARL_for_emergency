"""Validated index over accepted expert solutions only."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .bootstrap import DATASET_BASELINE, DEFAULT_SELECTION, REPO_ROOT


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class SampleRecord:
    dataset: str
    episode_id: str
    rollout_id: str
    planning_sample_id: str
    solution_id: str
    maneuver_type: str
    solution_index: int
    rollout_dir: str
    episode_path: str
    initial_lane: str
    initial_speed_mps: float
    peak_scale: float
    obstacle_position: str

    def to_dict(self) -> dict:
        return asdict(self)


def _resolve_selection_path(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute() and path.exists():
        return path
    candidate = REPO_ROOT / "07_expert_data_collection" / "outputs" / path
    if candidate.exists():
        return candidate
    # Selection files contain absolute paths from the collection host. Rebase by dataset name.
    return REPO_ROOT / "07_expert_data_collection" / "outputs" / path.parts[-2] / path.parts[-1]


def validate_frozen_selection(
    baseline_path: Path = DATASET_BASELINE,
    selection_path: Path = DEFAULT_SELECTION,
) -> dict:
    baseline = json.loads(baseline_path.read_text())
    selection = json.loads(selection_path.read_text())
    baseline_datasets = {item["name"]: item for item in baseline["datasets"]}
    checks = {
        "selection_sha256": sha256(selection_path)
        == baseline["default_training_selection"]["selection_file_sha256"],
        "dataset_names": [item["name"] for item in selection["datasets"]]
        == baseline["default_training_selection"]["datasets"],
    }
    observed = {}
    for item in selection["datasets"]:
        root = _resolve_selection_path(item["path"])
        manifest_path = root / "dataset_manifest.json"
        actual = sha256(manifest_path)
        expected = baseline_datasets[item["name"]]["manifest_sha256"]
        manifest = json.loads(manifest_path.read_text())
        count = len(manifest["accepted_solution_ids"])
        observed[item["name"]] = {
            "path": str(root),
            "manifest_sha256": actual,
            "expected_sha256": expected,
            "accepted_solution_count": count,
        }
        checks[f"{item['name']}:sha256"] = actual == expected == item["manifest_sha256"]
        checks[f"{item['name']}:accepted_count"] = count == item["accepted_solution_count"]
    checks["total_accepted"] = sum(x["accepted_solution_count"] for x in observed.values()) == 16247
    if not all(checks.values()):
        failed = [key for key, value in checks.items() if not value]
        raise RuntimeError(f"Frozen expert selection validation failed: {failed}")
    return {"passed": True, "checks": checks, "datasets": observed}


def _episode_strata(episode: dict) -> tuple[str, float, float, str]:
    grid = episode.get("grid", {})
    initial_lane = str(grid.get("initial_lane_role", grid.get("initial_lane_id", "unknown")))
    speed = float(
        grid.get("initial_speed_mps", grid.get("initial_speeds_mps", episode["initial_ego_state"]["longitudinal_velocity_mps"]))
    )
    scale = float(episode["environment"]["ocd_internal_mf52_peak_scale"])
    distance = grid.get("obstacle_distance_m", grid.get("obstacle_longitudinal_offsets_m", "unknown"))
    lateral = grid.get("obstacle_lateral_offset_m", grid.get("obstacle_lateral_offsets_m", "unknown"))
    return initial_lane, speed, scale, f"d={distance}|y={lateral}"


def build_index() -> list[SampleRecord]:
    report = validate_frozen_selection()
    records: list[SampleRecord] = []
    seen_solutions: set[str] = set()
    for dataset, details in report["datasets"].items():
        root = Path(details["path"])
        manifest = json.loads((root / "dataset_manifest.json").read_text())
        accepted = set(manifest["accepted_solution_ids"])
        observed_accepted: set[str] = set()
        for rollout in manifest["rollouts"]:
            rollout_id = rollout["rollout_id"]
            rollout_dir = root / "rollouts" / rollout_id
            labels_path = rollout_dir / "reference_solutions.npz"
            if not labels_path.exists():
                continue
            labels = np.load(labels_path)
            episode_id = rollout["episode_id"]
            episode_path = root / "episodes" / episode_id / "episode.json"
            episode = json.loads(episode_path.read_text())
            lane, speed, scale, obstacle = _episode_strata(episode)
            for index, (planning_id, solution_id) in enumerate(
                zip(labels["planning_sample_ids"].astype(str), labels["solution_ids"].astype(str))
            ):
                if solution_id not in accepted:
                    continue
                if solution_id in seen_solutions:
                    raise RuntimeError(f"Duplicate accepted solution_id: {solution_id}")
                seen_solutions.add(solution_id)
                observed_accepted.add(solution_id)
                records.append(
                    SampleRecord(
                        dataset=dataset,
                        episode_id=episode_id,
                        rollout_id=rollout_id,
                        planning_sample_id=planning_id,
                        solution_id=solution_id,
                        maneuver_type=rollout["maneuver_type"],
                        solution_index=index,
                        rollout_dir=str(rollout_dir),
                        episode_path=str(episode_path),
                        initial_lane=lane,
                        initial_speed_mps=speed,
                        peak_scale=scale,
                        obstacle_position=obstacle,
                    )
                )
        if observed_accepted != accepted:
            missing = sorted(accepted - observed_accepted)[:5]
            raise RuntimeError(f"Accepted IDs not resolved in {dataset}: {missing}")
    if len(records) != 16247:
        raise RuntimeError(f"Expected 16247 accepted samples, got {len(records)}")
    return records


def build_episode_catalog() -> dict[str, dict]:
    """Return all 528 selected episodes, including audit-only zero-label episodes."""
    report = validate_frozen_selection()
    catalog: dict[str, dict] = {}
    for dataset, details in report["datasets"].items():
        root = Path(details["path"])
        manifest = json.loads((root / "dataset_manifest.json").read_text())
        for episode_id in manifest["episode_ids"]:
            episode_path = root / "episodes" / episode_id / "episode.json"
            episode = json.loads(episode_path.read_text())
            lane, speed, scale, obstacle = _episode_strata(episode)
            if episode_id in catalog:
                raise RuntimeError(f"Duplicate episode_id across selected datasets: {episode_id}")
            catalog[episode_id] = {
                "dataset": dataset,
                "initial_lane": lane,
                "initial_speed_mps": speed,
                "peak_scale": scale,
                "obstacle_position": obstacle,
                "episode_path": str(episode_path),
            }
    if len(catalog) != 528:
        raise RuntimeError(f"Expected 528 selected episodes, got {len(catalog)}")
    return catalog


def write_index(records: Iterable[SampleRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")


def read_index(path: Path) -> list[SampleRecord]:
    return [SampleRecord(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def iter_planning_inputs(record: SampleRecord) -> Iterator[dict]:
    with (Path(record.rollout_dir) / "planning_inputs.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            if item["planning_sample_id"] == record.planning_sample_id:
                yield item
