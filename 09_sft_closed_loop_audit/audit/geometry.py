"""Read-only nuPlan vector geometry, with query-frame and coverage audits."""
from functools import lru_cache
import math
import numpy as np
from shapely.affinity import rotate, translate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

from . import ROOT
from flow_sft.adapter import _map_api
from nuplan.common.maps.maps_datatypes import SemanticMapLayer


def angle(x):
    return np.arctan2(np.sin(x), np.cos(x))


def body_polygon(pose, length=5.176, width=2.297, rear_to_center=1.461):
    x, y, heading = pose
    corners = np.asarray([[rear_to_center + length / 2, width / 2],
                          [rear_to_center + length / 2, -width / 2],
                          [rear_to_center - length / 2, -width / 2],
                          [rear_to_center - length / 2, width / 2]])
    c, s = math.cos(heading), math.sin(heading)
    return Polygon(corners @ np.asarray([[c, s], [-s, c]]) + [x, y])


class RoadGeometry:
    def __init__(self, episode, radius=500.0, tolerance=1e-6):
        self.episode = episode
        initial = episode["initial_ego_state"]
        self.origin = np.asarray([initial["rear_axle_x_m"], initial["rear_axle_y_m"], initial["heading_rad"]])
        self.radius, self.tolerance = radius, tolerance
        self.map_api = _map_api(episode["scenario"]["map_name"])
        # NuPlan does not expose DRIVABLE_AREA as map objects. This is the
        # exact vector layer used by the public is_in_layer API, read only.
        frame = self.map_api._get_vector_map_layer(SemanticMapLayer.DRIVABLE_AREA)
        x, y = self.origin[:2]
        patch = box(x-radius, y-radius, x+radius, y+radius)
        polygons = list(frame.geometry[frame.geometry.intersects(patch)])
        invalid = sum(not p.is_valid for p in polygons)
        fixed = [p if p.is_valid else p.buffer(0) for p in polygons]
        self.drivable = self.local_polygon(unary_union(fixed))
        seed_ids = episode["scene_variant"]["same_direction_lane_ids"]
        seeds = [self.map_api.get_map_object(key, SemanticMapLayer.LANE) for key in seed_ids]
        self.old_corridor = self.local_polygon(unary_union([o.polygon for o in seeds]))
        queue = list(seeds)
        visited, reachable = set(), []
        while queue:
            item = queue.pop()
            identity = (type(item).__name__, item.id)
            if identity in visited or not item.polygon.intersects(patch):
                continue
            visited.add(identity)
            reachable.append(item.polygon if item.polygon.is_valid else item.polygon.buffer(0))
            queue.extend(item.outgoing_edges)
        lane_union=unary_union(reachable)
        intersections=self.map_api._get_vector_map_layer(SemanticMapLayer.INTERSECTION)
        connected_junctions=[p for p in intersections.geometry if p.intersects(patch) and p.intersection(lane_union).area>1e-6]
        reachable.extend(connected_junctions)
        self.corridor = self.local_polygon(unary_union(reachable))
        self.prepared = {key: prep(getattr(self, key).buffer(tolerance))
                         for key in ("drivable", "corridor", "old_corridor")}
        obstacle = episode["obstacles"][0]
        pose = self.local_poses(np.asarray([[obstacle["center_x_m"], obstacle["center_y_m"], obstacle["heading_rad"]]]))[0]
        self.obstacle_pose = pose
        self.obstacle = body_polygon(pose, obstacle["length_m"], obstacle["width_m"], 0.0)
        self.audit = {"source": "NuPlanMap._get_vector_map_layer(DRIVABLE_AREA), same as public is_in_layer",
                      "drivable_components": len(polygons), "repaired_invalid_polygons": invalid,
                      "successor_lane_and_connector_objects": len(visited), "connected_intersection_polygons":len(connected_junctions), "query_radius_m": radius,
                      "origin_global": self.origin.tolist(), "drivable_area_m2": self.drivable.area,
                      "old_corridor_area_m2": self.old_corridor.area, "corridor_area_m2": self.corridor.area,
                      "selected_seed_lane_ids":seed_ids,
                      "other_seed_parent_lane_ids":sorted({lane.id for seed in seeds for lane in seed.parent.interior_edges}-set(seed_ids)),
                      "note": "Drivable includes road_segments, intersections, generic_drivable_areas and car_parks. The selected corridor confines the three chosen seed lanes and their reachable successors plus connected intersections; other lanes in the same roadblock can be drivable yet outside this experimental corridor."}

    def local_polygon(self, polygon):
        return rotate(translate(polygon, -self.origin[0], -self.origin[1]),
                      -self.origin[2], origin=(0, 0), use_radians=True)

    def local_poses(self, poses):
        out = np.array(poses, dtype=float, copy=True)
        c, s = math.cos(self.origin[2]), math.sin(self.origin[2])
        out[..., :2] = (out[..., :2] - self.origin[:2]) @ np.asarray([[c, -s], [s, c]])
        out[..., 2] = angle(out[..., 2] - self.origin[2])
        return out

    def check(self, pose, margins=True):
        footprint = body_polygon(pose)
        covered = np.linalg.norm(pose[:2]) + 5.0 < self.radius
        flags = {key: not self.prepared[key].covers(footprint) for key in self.prepared}
        result = {"collision": footprint.intersects(self.obstacle), "clearance_m": footprint.distance(self.obstacle),
                  "coverage_known": bool(covered), **{f"{key}_departure": value for key, value in flags.items()}}
        if margins:
            for key in self.prepared:
                polygon = getattr(self, key)
                if not flags[key]:
                    margin = footprint.distance(polygon.boundary)
                else:
                    outside = footprint.difference(polygon)
                    probes = [Point(x, y) for x, y in footprint.exterior.coords]
                    if not outside.is_empty:
                        probes.append(outside.representative_point())
                    margin = -max(point.distance(polygon) for point in probes)
                result[f"{key}_margin_m"] = margin
        return result


@lru_cache(maxsize=32)
def load_geometry(episode_path):
    import json
    from pathlib import Path
    return RoadGeometry(json.loads(Path(episode_path).read_text()))
