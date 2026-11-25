#!/usr/bin/env python3
"""Rank real nuPlan-mini scenes for unconstrained-side obstacle avoidance."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union


HERE = Path(__file__).resolve().parent
FLOW_ROOT = HERE.parent / "01_flow_planner"
sys.path.insert(0, str(FLOW_ROOT / "upstream" / "nuplan-devkit"))

from nuplan.common.actor_state.state_representation import Point2D  # noqa: E402
from nuplan.common.maps.maps_datatypes import SemanticMapLayer  # noqa: E402
from nuplan.planning.utils.multithreading.worker_sequential import Sequential  # noqa: E402


TARGET_DISTANCES_M = tuple(float(value) for value in range(25, 61, 5))
MOVING_TYPES = {"VEHICLE", "PEDESTRIAN", "BICYCLE"}


def angle_error(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def barrier_polygon(x: float, y: float, heading: float, length: float = 4.0,
                    width: float = 2.2) -> Polygon:
    c, s = math.cos(heading), math.sin(heading)
    corners = []
    for longitudinal, lateral in (
        (length / 2, width / 2), (length / 2, -width / 2),
        (-length / 2, -width / 2), (-length / 2, width / 2),
    ):
        corners.append((x + c * longitudinal - s * lateral,
                        y + s * longitudinal + c * lateral))
    return Polygon(corners)


def build_scenarios():
    source = (
        FLOW_ROOT / "artifacts/nuplan/exp/simulation/closed_loop_nonreactive_agents/"
        "flow_planner_mini/2026-10-13_21-31-26/code/hydra/config.yaml"
    )
    cfg = OmegaConf.load(source)
    cfg.scenario_builder.data_root = str(FLOW_ROOT / "data/nuplan-v1.1/splits/mini")
    cfg.scenario_builder.map_root = str(FLOW_ROOT / "data/maps")
    cfg.scenario_builder.sensor_root = str(FLOW_ROOT / "data/nuplan-v1.1/sensor_blobs")
    cfg.scenario_builder.db_files = None
    cfg.scenario_builder.max_workers = 1
    cfg.scenario_builder.verbose = False
    cfg.scenario_filter.limit_total_scenarios = None
    cfg.scenario_filter.remove_invalid_goals = True
    cfg.scenario_filter.shuffle = False
    builder = instantiate(cfg.scenario_builder)
    return builder.get_scenarios(instantiate(cfg.scenario_filter), Sequential())


def cumulative_distance(states) -> list[float]:
    result = [0.0]
    for previous, current in zip(states, states[1:]):
        result.append(result[-1] + math.hypot(
            current.rear_axle.x - previous.rear_axle.x,
            current.rear_axle.y - previous.rear_axle.y,
        ))
    return result


def lane_group(lane, pose):
    candidates = [lane]
    for adjacent in lane.adjacent_edges:
        if adjacent is None or adjacent.id in {item.id for item in candidates}:
            continue
        adjacent_pose = adjacent.baseline_path.get_nearest_pose_from_position(
            Point2D(pose.x, pose.y))
        if (adjacent.get_roadblock_id() == lane.get_roadblock_id()
                and angle_error(adjacent_pose.heading, pose.heading) < math.radians(10)):
            candidates.append(adjacent)
    return candidates


def cross_section_width(lanes, pose) -> float:
    normal_x, normal_y = -math.sin(pose.heading), math.cos(pose.heading)
    line = LineString([
        (pose.x - 50 * normal_x, pose.y - 50 * normal_y),
        (pose.x + 50 * normal_x, pose.y + 50 * normal_y),
    ])
    cross_section = unary_union([lane.polygon for lane in lanes]).intersection(line)
    geometries = ([cross_section] if cross_section.geom_type == "LineString"
                  else getattr(cross_section, "geoms", []))
    return max((item.length for item in geometries if item.geom_type == "LineString"),
               default=0.0)


def traffic_metrics_batch(scenario, candidates: list[dict]) -> list[dict]:
    prepared = []
    for candidate in candidates:
        pose, lanes = candidate["pose"], candidate["lanes"]
        lane_union = unary_union([lane.polygon for lane in lanes])
        prepared.append({
            "corridor": lane_union.intersection(Point(pose.x, pose.y).buffer(70.0)),
            "barrier": barrier_polygon(pose.x, pose.y, pose.heading),
            "minimum_distance": {},
            "initial_tracks": set(),
            "static_minimum": float("inf"),
        })
    iterations = min(scenario.get_number_of_iterations(), 101)
    for iteration in range(iterations):
        observation = scenario.get_tracked_objects_at_iteration(iteration)
        for obj in observation.tracked_objects.tracked_objects:
            for item in prepared:
                if not item["corridor"].intersects(obj.box.geometry):
                    continue
                distance = obj.box.geometry.distance(item["barrier"])
                if obj.tracked_object_type.name in MOVING_TYPES:
                    key = (obj.track_token, obj.tracked_object_type.name)
                    item["minimum_distance"][key] = min(
                        distance, item["minimum_distance"].get(key, float("inf")))
                    if iteration == 0:
                        item["initial_tracks"].add(key)
                elif iteration == 0:
                    item["static_minimum"] = min(item["static_minimum"], distance)
    results = []
    for item in prepared:
        distances = list(item["minimum_distance"].values())
        results.append({
            "moving_tracks_first_10s": len(distances),
            "initial_moving_tracks": len(item["initial_tracks"]),
            "moving_barrier_overlaps": sum(distance <= 1e-6 for distance in distances),
            "moving_within_5m": sum(distance < 5.0 for distance in distances),
            "moving_within_10m": sum(distance < 10.0 for distance in distances),
            "nearest_moving_clearance_m": min(distances) if distances else None,
            "nearest_initial_static_clearance_m": (
                item["static_minimum"] if math.isfinite(item["static_minimum"]) else None
            ),
        })
    return results


def main() -> None:
    scenarios = build_scenarios()
    source_ranking = json.loads((HERE / "wide_candidate_ranking.json").read_text())
    source_tokens = {item["token"] for item in source_ranking}
    geometry_candidates = []
    for scenario_index, scenario in enumerate(scenarios, start=1):
        if scenario.token not in source_tokens:
            continue
        speed = scenario.initial_ego_state.dynamic_car_state.speed
        if not 5.5 <= speed <= 15.0:
            continue
        states = [scenario.initial_ego_state] + list(scenario.get_expert_ego_trajectory())
        cumulative = cumulative_distance(states)
        if cumulative[-1] < 65.0:
            continue
        first60 = [index for index, distance in enumerate(cumulative) if distance <= 60.0]
        heading_range = max(angle_error(states[index].rear_axle.heading,
                                        states[0].rear_axle.heading) for index in first60)
        if heading_range > math.radians(6.0):
            continue
        connector = False
        for index in first60:
            state = states[index]
            point = Point2D(state.rear_axle.x, state.rear_axle.y)
            if scenario.map_api.get_all_map_objects(point, SemanticMapLayer.LANE_CONNECTOR):
                connector = True
                break
        if connector:
            continue
        for target_distance in TARGET_DISTANCES_M:
            target = min(range(len(states)), key=lambda index: abs(
                cumulative[index] - target_distance))
            point = Point2D(states[target].rear_axle.x, states[target].rear_axle.y)
            lane = scenario.map_api.get_one_map_object(point, SemanticMapLayer.LANE)
            if lane is None or lane.get_roadblock_id() not in scenario.get_route_roadblock_ids():
                continue
            pose = lane.baseline_path.get_nearest_pose_from_position(point)
            lanes = lane_group(lane, pose)
            width = cross_section_width(lanes, pose)
            if len(lanes) < 2 or width < 6.4:
                continue
            geometry_candidates.append({
                "scenario": scenario,
                "target_distance_m": cumulative[target],
                "pose": pose,
                "lane": lane,
                "lanes": lanes,
                "lane_union_width_m": width,
                "heading_range_deg": math.degrees(heading_range),
            })

    grouped = defaultdict(list)
    for candidate in geometry_candidates:
        grouped[candidate["scenario"].token].append(candidate)
    ranked = []
    for group_index, candidates in enumerate(grouped.values(), start=1):
        if group_index % 50 == 0:
            print(f"traffic {group_index}/{len(grouped)}", flush=True)
        scenario = candidates[0]["scenario"]
        metrics = traffic_metrics_batch(scenario, candidates)
        for candidate, traffic in zip(candidates, metrics):
            pose, lanes = candidate["pose"], candidate["lanes"]
            ranked.append({
                "token": scenario.token,
                "type": scenario.scenario_type,
                "map": scenario.map_api.map_name,
                "log": scenario.log_name,
                "database": str(scenario._log_file),
                "duration_s": scenario.duration_s.time_s,
                "initial_speed_mps": scenario.initial_ego_state.dynamic_car_state.speed,
                "target_distance_m": candidate["target_distance_m"],
                "heading_range_first_60m_deg": candidate["heading_range_deg"],
                "ego_lane_id": candidate["lane"].id,
                "roadblock_id": candidate["lane"].get_roadblock_id(),
                "same_direction_lane_ids": [lane.id for lane in lanes],
                "same_direction_lane_count": len(lanes),
                "lane_union_width_m": candidate["lane_union_width_m"],
                "obstacle_pose": {"center_x_m": pose.x, "center_y_m": pose.y,
                                  "heading_rad": pose.heading},
                "obstacle_dimensions_m": [4.0, 2.2],
                **traffic,
            })
    ranked.sort(key=lambda item: (
        item["moving_barrier_overlaps"], item["moving_within_5m"],
        item["moving_within_10m"], item["initial_moving_tracks"],
        item["heading_range_first_60m_deg"], -item["lane_union_width_m"],
    ))
    output = HERE / "avoidance_candidate_ranking.json"
    output.write_text(json.dumps(ranked, indent=2) + "\n")
    print(json.dumps({
        "official_scenarios": len(scenarios),
        "source_geometry_scenarios": len(source_tokens),
        "geometry_candidates": len(geometry_candidates),
        "clean_candidates": sum(item["moving_within_10m"] == 0 for item in ranked),
        "top": ranked[:20],
        "output": str(output.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
