import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from shapely.geometry import Polygon, box
from shapely.prepared import prep
from audit.geometry import RoadGeometry, body_polygon
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters


def test_rear_axle_body_matches_nuplan():
    for pose in [(0, 0, 0), (1, -3, 1.2), (664483.7, 3996513.6, 1.58)]:
        expected = CarFootprint.build_from_rear_axle(StateSE2(*pose), get_pacifica_parameters()).geometry
        assert body_polygon(pose).symmetric_difference(expected).area < 1e-7


def test_coordinate_round_trip_and_heading_wrap():
    road = object.__new__(RoadGeometry)
    road.origin = np.array([1000., -2000., np.pi / 2])
    poses = np.array([[1000., -2000., np.pi / 2], [1000., -1990., -3*np.pi/2]])
    local = road.local_poses(poses)
    assert np.allclose(local, [[0, 0, 0], [10, 0, 0]], atol=1e-9)
    assert abs(road.local_polygon(body_polygon(poses[0])).area - 5.176*2.297) < 1e-8


def test_body_not_just_center_and_holes():
    area = Polygon([(-10,-5),(10,-5),(10,5),(-10,5)], holes=[[(0,-.2),(.5,-.2),(.5,.2),(0,.2)]])
    assert area.contains(body_polygon((-2, 0, 0)).centroid)
    assert not prep(area).covers(body_polygon((-2, 0, 0)))
    assert box(-10,-5,10,5).contains(body_polygon((8,0,0)).centroid)
    assert not box(-10,-5,10,5).covers(body_polygon((8,0,0)))
