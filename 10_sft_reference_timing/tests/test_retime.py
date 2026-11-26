import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from timing import HERE, read_json
from timing.retime import retime_poses
from timing.bridge import convert
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states

P = read_json(HERE / 'config/protocol.json')['algorithm']


def straight(speed=12.):
    return np.c_[np.arange(1, 81) * .1 * speed, np.zeros(80), np.zeros(80)]


def test_disabled_is_exact_and_start_speed_changes_positions():
    poses = straight()
    assert np.array_equal(retime_poses(poses, 8., 0., P, False)[0], poses)
    changed, diagnostic = retime_poses(poses, 8., 0., P)
    assert abs(changed[0, 0] - .8) < 1e-12
    assert diagnostic['corrected_first_speed_mps'] == 8.
    assert np.allclose(np.diff(changed[20:, 0]), 1.2)
    assert np.all(np.diff(changed[:, 0]) >= 0)
    assert np.allclose(changed[:, 1:], 0)
    assert changed[-1, 0] < poses[-1, 0]


def test_zero_speed_repeated_points_and_exhausted_stop_path():
    stopped = np.zeros((80, 3))
    changed, diagnostic = retime_poses(stopped, 4., 0., P)
    assert np.array_equal(changed, stopped)
    assert diagnostic['bypass_reason'] == 'stationary_path_no_distance_to_retime'
    short = straight(1.)
    short[4:] = short[3]
    changed, diagnostic = retime_poses(short, 5., 0., P)
    assert np.isfinite(changed).all()
    assert changed[:, 0].max() <= .4
    assert np.array_equal(changed[-1], short[-1])
    assert diagnostic['duplicate_edge_count'] == 76
    assert diagnostic['endpoint_hold_intervals'] > 0
    changed, diagnostic = retime_poses(straight(1.), 0., 0., P)
    assert np.array_equal(changed[0], [0., 0., 0.])
    assert diagnostic['bypass_reason'] is None


@pytest.mark.parametrize('vx,vy,reason', [(-1., 0., 'negative_longitudinal_velocity'),
                                          (1., 2., 'large_sideslip')])
def test_outside_method_domain_bypasses_without_recovery_path(vx, vy, reason):
    poses = straight()
    changed, diagnostic = retime_poses(poses, vx, vy, P)
    assert np.array_equal(changed, poses)
    assert diagnostic['bypass_reason'] == reason


def test_arc_interpolation_preserves_path_order_and_heading_wrap():
    from shapely.geometry import LineString, Point
    poses = straight(5.)
    poses[20:, 1] = np.linspace(0, 3, 60)
    poses[:, 2] = np.linspace(3.1, 3.2, 80)
    changed, diagnostic = retime_poses(poses, 3., .2, P)
    line = LineString(np.r_[np.zeros((1, 2)), poses[:, :2]])
    assert max(line.distance(Point(p)) for p in changed[:, :2]) < 1e-10
    assert diagnostic['arc_progress_monotone']
    assert np.max(np.abs(np.diff(np.unwrap(changed[:, 2])))) < np.pi
    reverse = straight()
    reverse[:, 0] *= -1
    assert retime_poses(reverse, 1., 0., P)[1]['bypass_reason'] == 'path_not_forward_aligned'


def test_invalid_values_fail_instead_of_inventing_reference():
    poses = straight()
    poses[0, 0] = np.nan
    with pytest.raises(ValueError):
        retime_poses(poses, 8., 0., P)
    with pytest.raises(ValueError):
        retime_poses(straight()[:-1], 8., 0., P)


def history():
    return [EgoState.build_from_rear_axle(
        StateSE2(100. + 8. * t, -50., 0.), StateVector2D(8., 0.), StateVector2D(0., 0.),
        .01, TimePoint(int((10. + t) * 1e6)), get_pacifica_parameters())
        for t in np.arange(-2, .001, .1)]


def test_original_conversion_identity_and_fixed_time_coordinate_interface():
    poses = straight()
    raw = np.c_[poses[:, :2], np.cos(poses[:, 2]), np.sin(poses[:, 2])]
    past = history()
    disabled, _, _ = convert(raw, past, P, False)
    original = transform_predictions_to_states(poses, past, 8., .1)
    assert [list(s) for s in disabled] == [list(s) for s in original]
    changed, _, local = convert(raw, past, P, True)
    assert len(changed) == 81 and changed[0] is past[-1]
    assert [s.time_point for s in changed] == [s.time_point for s in original]
    assert np.allclose([s.rear_axle.x - past[-1].rear_axle.x for s in changed[1:]], local[:, 0])
    assert abs(changed[1].rear_axle.x - changed[0].rear_axle.x - .8) < 1e-10
    # Derived future speed is recalculated by the same official history-based routine.
    expected = transform_predictions_to_states(local, past, 8., .1)
    assert [list(s) for s in changed] == [list(s) for s in expected]


def test_lqr_derives_speed_from_positions_and_global_rotation_is_equivalent():
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    tracker = object.__new__(LQRTracker)
    tracker._discretization_time = .1
    tracker._tracking_horizon = 10
    tracker._jerk_penalty = .0001
    tracker._curvature_rate_penalty = .01
    targets = []
    for heading, stored_speed in ((0., 0.), (0., 100.), (np.pi/2, 100.)):
        states = [EgoState.build_from_rear_axle(
            StateSE2(100. + 12. * t * np.cos(heading), -50. + 12. * t * np.sin(heading), heading),
            StateVector2D(stored_speed, 0.), StateVector2D(0., 0.), 0.,
            TimePoint(int((10. + t) * 1e6)), get_pacifica_parameters()) for t in np.arange(81) * .1]
        target, _ = tracker._compute_reference_velocity_and_curvature_profile(
            SimulationIteration(states[0].time_point, 0), InterpolatedTrajectory(states))
        targets.append(target)
    assert np.allclose(targets, 12., atol=1e-8)
