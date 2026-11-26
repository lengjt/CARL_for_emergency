"""Archived-input checks: intervention + unchanged official conversion and LQR."""
import time
from collections import Counter
import numpy as np
import yaml
from shapely.geometry import LineString, Point
from . import ROOT, HERE, CONTROLS, read_json, write_json
from .prepare import check_manifest
from .bridge import convert
from .retime import retime_poses
from audit.run_case import runner, apply_initial_speed_override, StateSE2
from audit.metrics import read_csv
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateVector2D, TimePoint
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory


def state_from_row(row, vehicle):
    return EgoState.build_from_rear_axle(
        StateSE2(row['rear_axle_x_m'], row['rear_axle_y_m'], row['heading_rad']),
        StateVector2D(row['rear_axle_vx_mps'], row['rear_axle_vy_mps']), StateVector2D(0., 0.),
        row['tire_steering_angle_rad'], TimePoint(int(row['timestamp_us'])), vehicle,
        angular_vel=row['yaw_rate_radps'])


def shape_diagnostic(original, modified):
    a = LineString(np.r_[np.zeros((1, 2)), original[:, :2]])
    b = LineString(np.r_[np.zeros((1, 2)), modified[:, :2]])
    # Point-to-path distances verify original segment membership. Continuous
    # polyline distances also include corner shortcuts from the fixed output grid.
    return {'max_output_knot_distance_to_original_polyline_m': max(a.distance(Point(p)) for p in modified[:, :2]),
            'symmetric_polyline_hausdorff_m': a.hausdorff_distance(b),
            'max_interpolated_output_distance_to_original_polyline_m': max(
                a.distance(b.interpolate(x)) for x in np.linspace(0, b.length, 321))}


def main():
    started = time.monotonic()
    manifest = check_manifest()
    protocol = read_json(HERE / 'config/protocol.json')
    rows, all_diagnostics, geometries = [], [], []
    for case in manifest['cases']:
        config = yaml.safe_load((ROOT / case['config']).read_text())
        scenario, upstream = runner.build_scenario(config)
        override = config['ego_override']
        apply_initial_speed_override(scenario, override['speed_mps'], StateSE2(
            override['rear_axle_x_m'], override['rear_axle_y_m'], override['heading_rad']))
        prehistory = list(scenario.get_ego_past_trajectory(0, 2., num_samples=20))
        vehicle = scenario.ego_vehicle_parameters
        tracker = runner.build_controller(scenario, upstream)._tracker
        for seed in protocol['seeds']:
            directory = CONTROLS / f"{case['case_id']}_sft_nodyn_seed{seed}"
            actual = read_csv(directory / 'obstacle/ego_states.csv')
            archive = np.load(directory / 'planner_outputs.npz')['local_xy_cos_sin']
            refs = np.load(directory / 'obstacle/reference_trajectories_global.npz')['trajectories']
            profiles = read_json(directory / 'lqr_profiles.json')
            controls = read_csv(directory / 'obstacle/lqr_controls.csv')
            metric = read_json(directory / 'full_metrics.json')
            danger = [metric['first_events_s'][k] for k in ('collision', 'drivable_departure', 'corridor_departure')
                      if metric['first_events_s'][k] is not None]
            hazard_index = max(0, int(np.searchsorted([r['time_s'] for r in actual], min(danger))) - 1) if danger else 100
            indices = sorted({0, 10, 20, min(147, hazard_index)})
            past = prehistory.copy()
            selected = []
            for index, (raw, current) in enumerate(zip(archive, actual)):
                state = state_from_row(current, vehicle)
                past.append(state)
                past = past[-21:]
                poses = np.c_[raw[:, :2], np.arctan2(raw[:, 3].astype(float), raw[:, 2].astype(float))]
                modified, diagnostic = retime_poses(poses, current['rear_axle_vx_mps'], current['rear_axle_vy_mps'], protocol['algorithm'])
                all_diagnostics.append(diagnostic)
                if index not in indices:
                    continue
                geometry = shape_diagnostic(poses, modified)
                geometries.append(geometry)
                arms = {}
                for enabled, label in ((False, 'original'), (True, 'timed')):
                    states, _, _ = convert(raw, past, protocol['algorithm'], enabled)
                    trajectory = InterpolatedTrajectory(states)
                    iteration = SimulationIteration(state.time_point, index)
                    velocity, _ = tracker._compute_reference_velocity_and_curvature_profile(iteration, trajectory)
                    request = tracker.track_trajectory(iteration, SimulationIteration(TimePoint(state.time_point.time_us + 100000), index + 1), state, trajectory)
                    position_error = np.max(np.abs(np.asarray([[s.rear_axle.x, s.rear_axle.y] for s in states]) - refs[index, :, 1:3]))
                    if not enabled:
                        assert position_error < 1e-8, position_error
                        assert abs(velocity - profiles[index]['target_velocity_mps']) < 1e-8
                        assert abs(request.rear_axle_acceleration_2d.x - controls[index]['acceleration_mps2']) < 1e-8
                    arms[label] = {'first_segment_speed_mps': float(np.linalg.norm([states[1].rear_axle.x - states[0].rear_axle.x,
                                                                                               states[1].rear_axle.y - states[0].rear_axle.y]) / .1),
                                   'lqr_lookahead_speed_mps': float(velocity),
                                   'lqr_acceleration_request_mps2': float(request.rear_axle_acceleration_2d.x),
                                   'stored_first_future_speed_mps': states[1].dynamic_car_state.speed,
                                   'max_same_timestamp_position_shift_m': float(position_error)}
                selected.append({'ordinal': index, 'elapsed_s': current['time_s'], 'actual_vx_mps': current['rear_axle_vx_mps'],
                                 'arms': arms, 'geometry': geometry, 'diagnostic': diagnostic})
            rows.append({'case_id': case['case_id'], 'seed': seed, 'archived_calls_retimed': len(archive), 'selected_queries': selected})
    result = {'protocol': protocol['version'], 'rows': rows, 'archived_queries': len(all_diagnostics),
              'all_selected_disabled_position_lqr_acceleration_checks_passed': True,
              'bypasses': dict(Counter(d['bypass_reason'] for d in all_diagnostics if d['bypass_reason'])),
              'compute_seconds': {'median': float(np.median([d['compute_seconds'] for d in all_diagnostics])),
                                  'p95': float(np.percentile([d['compute_seconds'] for d in all_diagnostics], 95)),
                                  'max': max(d['compute_seconds'] for d in all_diagnostics)},
              'max_output_knot_distance_to_original_polyline_m': max(g['max_output_knot_distance_to_original_polyline_m'] for g in geometries),
              'wall_seconds': time.monotonic() - started,
              'scope': 'Open-loop replay of archived states/references; these trajectories are not counterfactual closed-loop outcomes. No future state enters the retimer.'}
    write_json(HERE / 'reports/offline.json', result)
    print('Archived queries:', result['archived_queries'], 'CPU seconds:', result['wall_seconds'])
    for r in rows:
        q = r['selected_queries'][0]
        print(r['case_id'], r['seed'], q['arms'])


if __name__ == '__main__':
    main()
