"""Adapt frozen expert records through the official Flow Planner preprocessor."""
from __future__ import annotations

import json
import os
import tempfile
import warnings
from zipfile import BadZipFile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .bootstrap import FLOW_ROOT  # also installs upstream import paths
from .index import SampleRecord

from flow_planner.data.data_process.data_processor import DataProcessor
from flow_planner.data.dataset.nuplan import NuPlanDataSample
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import TrafficLightStatusData, TrafficLightStatusType
from nuplan.common.maps.nuplan_map.map_factory import NuPlanMapFactory
from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks


EXPECTED_SHAPES = {
    "ego_past": (21, 14),
    "ego_current": (16,),
    "ego_future": (80, 3),
    "neighbor_past": (32, 21, 11),
    "lanes": (70, 20, 12),
    "lanes_speedlimit": (70, 1),
    "lanes_has_speedlimit": (70, 1),
    "routes": (25, 20, 12),
    "routes_speedlimit": (25, 1),
    "routes_has_speedlimit": (25, 1),
    "map_objects": (5, 10),
}


@lru_cache(maxsize=1)
def _map_factory() -> NuPlanMapFactory:
    database = GPKGMapsDB(
        map_version="nuplan-maps-v1.0", map_root=str((FLOW_ROOT / "data" / "maps").resolve())
    )
    return NuPlanMapFactory(database)


@lru_cache(maxsize=8)
def _map_api(name: str):
    return _map_factory().build_map_from_name(name)


def _ego(record: dict) -> EgoState:
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(record["rear_axle_x_m"], record["rear_axle_y_m"], record["heading_rad"]),
        rear_axle_velocity_2d=StateVector2D(record["rear_axle_vx_mps"], record["rear_axle_vy_mps"]),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=record["tire_steering_angle_rad"],
        time_point=TimePoint(int(record["timestamp_us"])),
        vehicle_parameters=get_pacifica_parameters(),
        angular_vel=record["yaw_rate_radps"],
    )


def _observation(records: list[dict], timestamp_us: int) -> DetectionsTracks:
    objects = []
    for index, item in enumerate(records):
        object_type = TrackedObjectType[item["type"]]
        metadata = SceneObjectMetadata(
            timestamp_us=timestamp_us,
            token=str(item["token"]),
            track_token=str(item["token"]),
            track_id=index,
            category_name=item["type"].lower(),
        )
        objects.append(
            Agent(
                tracked_object_type=object_type,
                oriented_box=OrientedBox(
                    StateSE2(item["x_m"], item["y_m"], item["heading_rad"]),
                    length=item["length_m"],
                    width=item["width_m"],
                    height=1.5,
                ),
                velocity=StateVector2D(item.get("vx_mps", 0.0), item.get("vy_mps", 0.0)),
                metadata=metadata,
            )
        )
    return DetectionsTracks(TrackedObjects(objects))


def _traffic_lights(items: list[dict]) -> list[TrafficLightStatusData]:
    return [
        TrafficLightStatusData(
            status=TrafficLightStatusType[item["status"]],
            lane_connector_id=int(item["lane_connector_id"]),
            timestamp=int(item["timestamp"]),
        )
        for item in items
    ]


def _planning_input(record: SampleRecord) -> dict:
    matches = []
    with (Path(record.rollout_dir) / "planning_inputs.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            if item["planning_sample_id"] == record.planning_sample_id:
                matches.append(item)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one planning input for {record.solution_id}, got {len(matches)}")
    return matches[0]


def _load_label(record: SampleRecord) -> tuple[np.ndarray, dict]:
    labels = np.load(Path(record.rollout_dir) / "reference_solutions.npz")
    index = record.solution_index
    if str(labels["solution_ids"][index]) != record.solution_id:
        raise RuntimeError(f"Solution index mismatch for {record.solution_id}")
    reference = labels["reference_local"][index]
    if reference.shape != (81, 8):
        raise RuntimeError(f"Expected 81x8 reference, got {reference.shape}")
    if not np.allclose(reference[:, 0], np.arange(81) * 0.1, atol=1e-6):
        raise RuntimeError(f"Invalid future time grid for {record.solution_id}")
    if np.max(np.abs(reference[0, 1:4])) >= 1e-3:
        raise RuntimeError(f"Reference does not start at query frame for {record.solution_id}")
    audit = {
        "reference_acceleration_mps2": reference[1:, 5].astype(np.float32),
        "reference_tire_steering_angle_rad": reference[1:, 6].astype(np.float32),
        "reference_yaw_rate_radps": reference[1:, 7].astype(np.float32),
        "dynamics_condition": labels["dynamics_condition"][index].astype(np.float32),
    }
    # Point zero is the current query pose. Flow Planner labels are exactly the next 80 points.
    return reference[1:, 1:4].astype(np.float32), audit


def _sample_from_npz(path: Path) -> NuPlanDataSample:
    arrays = np.load(path)
    kwargs = {key: torch.from_numpy(arrays[key]) for key in arrays.files if key != "batched"}
    return NuPlanDataSample(batched=False, **kwargs)


class ExpertFlowDataset(Dataset):
    """One accepted expert solution per item; same-input modes remain separate."""

    def __init__(self, records: list[SampleRecord], cache_dir: Path | None = None):
        self.records = records
        self.cache_dir = cache_dir
        self.processor = DataProcessor(None)

    def __len__(self) -> int:
        return len(self.records)

    def cache_path(self, record: SampleRecord) -> Path | None:
        return None if self.cache_dir is None else self.cache_dir / record.dataset / f"{record.solution_id}.npz"

    def adapt(self, record: SampleRecord) -> tuple[NuPlanDataSample, dict]:
        item = _planning_input(record)
        context = item["context"]
        ego_states = [_ego(row) for row in context["ego_history"]]
        if len(ego_states) != 22 or ego_states[-1].time_point.time_us != item["timestamp_us"]:
            raise RuntimeError(f"History/current alignment failure for {record.solution_id}")
        observations = [
            _observation(rows, ego.time_point.time_us)
            for rows, ego in zip(context["tracked_object_history"], ego_states)
        ]
        history = SimulationHistoryBuffer.initialize_from_list(
            buffer_size=len(ego_states),
            ego_states=ego_states,
            observations=observations,
            sample_interval=float(context["history_sample_interval_s"]),
        )
        episode = json.loads(Path(record.episode_path).read_text())
        scenario = episode["scenario"]
        tensors = self.processor.observation_adapter(
            history,
            _traffic_lights(context["traffic_light_data"]),
            _map_api(scenario["map_name"]),
            list(scenario["route_roadblock_ids"]),
            device="cpu",
        )
        future, audit = _load_label(record)
        sample = NuPlanDataSample(
            batched=False,
            ego_past=tensors["ego_agent_past"][0],
            ego_current=tensors["ego_current_state"][0],
            ego_future=torch.from_numpy(future),
            neighbor_past=tensors["neighbor_agents_past"][0],
            neighbor_future=torch.empty((0, 80, 3), dtype=torch.float32),
            neighbor_future_observed=torch.empty((0, 80, 3), dtype=torch.float32),
            lanes=tensors["lanes"][0],
            lanes_speedlimit=tensors["lanes_speed_limit"][0],
            lanes_has_speedlimit=tensors["lanes_has_speed_limit"][0],
            routes=tensors["route_lanes"][0],
            routes_speedlimit=tensors["route_lanes_speed_limit"][0],
            routes_has_speedlimit=tensors["route_lanes_has_speed_limit"][0],
            map_objects=tensors["static_objects"][0],
        )
        validate_shapes(sample)
        audit.update(
            {
                "episode_id": record.episode_id,
                "planning_sample_id": record.planning_sample_id,
                "solution_id": record.solution_id,
                "maneuver_type": record.maneuver_type,
            }
        )
        return sample, audit

    def __getitem__(self, index: int) -> NuPlanDataSample:
        record = self.records[index]
        cache = self.cache_path(record)
        if cache is not None and cache.exists():
            try:
                sample = _sample_from_npz(cache)
                validate_shapes(sample)
                return sample
            except (BadZipFile, EOFError, OSError) as error:
                warnings.warn(f"Rebuilding incomplete derived cache {cache}: {error}")
        sample, _ = self.adapt(record)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            # Weighted sampling can send the same solution to two workers.
            # Publish only complete ZIP archives to readers.
            with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, **{
                    key: value.detach().cpu().numpy()
                    for key, value in sample.__dict__.items()
                    if isinstance(value, torch.Tensor)
                })
            os.replace(temporary, cache)
        return sample


def validate_shapes(sample: NuPlanDataSample) -> None:
    failures = {
        key: (tuple(getattr(sample, key).shape), expected)
        for key, expected in EXPECTED_SHAPES.items()
        if tuple(getattr(sample, key).shape) != expected
    }
    if failures:
        raise RuntimeError(f"Flow Planner tensor shape mismatch: {failures}")
    if not torch.isfinite(sample.ego_future).all():
        raise RuntimeError("Non-finite trajectory label")
    if torch.max(torch.abs(sample.ego_future[0, :2])) > 10.0:
        raise RuntimeError("First future point is implausibly far from local origin")
