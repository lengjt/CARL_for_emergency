"""Paired outcomes, prefix mechanisms and frozen-grid geometry diagnostics."""
from collections import Counter
import csv
import time
import numpy as np
import yaml
from . import ROOT, HERE, RUNS, CONTROLS, read_json, write_json
from .prepare import check_manifest
from .offline import shape_diagnostic
from audit.geometry import load_geometry
from audit.metrics import read_csv, first_time


GEOMETRIC = ('collision', 'drivable_departure', 'corridor_departure')


def load(directory):
    return {'metric': read_json(directory / 'full_metrics.json'),
            'aligned': read_json(directory / 'aligned_diagnostics.json'),
            'ego': read_csv(directory / 'obstacle/ego_states.csv'),
            'lqr': read_json(directory / 'lqr_profiles.json'),
            'controls': read_csv(directory / 'obstacle/lqr_controls.csv'),
            'ocd': read_csv(directory / 'obstacle/ocd_states_controls.csv'),
            'raw': np.load(directory / 'planner_outputs.npz')['local_xy_cos_sin'],
            'queries': read_json(directory / 'planner_queries.json')}


def first_hazard(metric, names=GEOMETRIC):
    events = [metric['first_events_s'][name] for name in names if metric['first_events_s'][name] is not None]
    return min(events) if events else metric['rollout']['duration_s'] + 1e-6


def window(run, end, start=0.):
    times = np.asarray([r['time_s'] for r in run['ego']])
    state_indices = np.flatnonzero((times >= start) & (times < end))
    indices = state_indices[state_indices < len(run['controls'])]
    actual = [run['ego'][i] for i in indices]
    reference = [run['aligned']['planning_and_actual'][i]['reference'] for i in indices]
    controls = [run['controls'][i] for i in indices]
    actuators = [r for r in run['aligned']['actuators'] if start <= r['command_time_s'] < end]
    def meanabs(values):
        return float(np.mean(np.abs(values))) if len(values) else None
    def maxabs(values):
        return float(np.max(np.abs(values))) if len(values) else None
    speed_errors = [r['first_segment_speed_mps'] - a['rear_axle_vx_mps'] for r, a in zip(reference, actual)]
    target_errors = [run['lqr'][i]['target_velocity_mps'] - run['ego'][i]['rear_axle_vx_mps'] for i in indices]
    ocd_indices = [i for i, r in enumerate(run['aligned']['actuators']) if start <= r['command_time_s'] < end]
    # Tracking errors are next-state observations: censor them on response time.
    tracking = [run['aligned']['planning_and_actual'][i]['reference']['tracking_next_position_error_m']
                for i in range(len(times) - 1) if start <= times[i + 1] < end]
    heading_tracking = [run['aligned']['planning_and_actual'][i]['reference']['tracking_next_heading_error_rad']
                        for i in range(len(times) - 1) if start <= times[i + 1] < end]
    state = [run['ego'][i] for i in state_indices]
    return {'start_s_inclusive': float(start), 'end_s_exclusive': float(end),
            'states_denominator': len(state), 'commands_denominator': len(indices),
            'reference_first_minus_actual_vx_mae_mps': meanabs(speed_errors),
            'lqr_target_minus_actual_vx_mae_mps': meanabs(target_errors),
            'lqr_acceleration_request_mean_mps2': float(np.mean([r['acceleration_mps2'] for r in controls])) if controls else None,
            'lqr_acceleration_request_max_abs_mps2': maxabs([r['acceleration_mps2'] for r in controls]),
            'force_clipped_count': sum(r['force_clipped'] for r in actuators),
            'positive_force_clipped_count': sum(run['aligned']['actuators'][i]['force_clipped'] and run['ocd'][i]['force_request_raw_N'] > 0 for i in ocd_indices),
            'negative_force_clipped_count': sum(run['aligned']['actuators'][i]['force_clipped'] and run['ocd'][i]['force_request_raw_N'] < 0 for i in ocd_indices),
            'steering_clipped_count': sum(r['steering_clipped'] for r in actuators),
            'steering_at_limit_count': sum(r['steering_at_limit'] for r in actuators),
            'force_at_limit_count': sum(r['force_at_limit'] for r in actuators),
            'max_abs_steering_rad': maxabs([r['tire_steering_angle_rad'] for r in state]),
            'max_abs_vy_mps': maxabs([r['rear_axle_vy_mps'] for r in state]),
            'max_abs_yaw_radps': maxabs([r['yaw_rate_radps'] for r in state]),
            'tracking_next_position_rmse_m': float(np.sqrt(np.mean(np.asarray(tracking)**2))) if tracking else None,
            'tracking_next_heading_rmse_rad': float(np.sqrt(np.mean(np.asarray(heading_tracking)**2))) if heading_tracking else None,
            'reference_replan_rms_max_m': max((r['aligned_replan_rms_m'] or 0 for r in reference), default=None),
            'reference_collision_plans': sum(r['collision'] for r in reference),
            'mode_switch_count': sum(a['mode'] != b['mode'] for a, b in zip(reference[:-1], reference[1:]))}


def progress_summary(run, road):
    ego = run['ego']
    times = np.asarray([r['time_s'] for r in ego])
    local = road.local_poses(np.asarray([[r['rear_axle_x_m'], r['rear_axle_y_m'], r['heading_rad']] for r in ego]))
    threshold = road.obstacle_pose[0] + (5.176 + road.episode['obstacles'][0]['length_m']) / 2 + 5.
    passed = first_time(times, local[:, 0] >= threshold)
    speeds = np.asarray([r['speed_mps'] for r in ego])
    settled = np.maximum.accumulate((speeds >= .2)[::-1])[::-1] == 0
    stop_onset = first_time(times, settled) if run['metric']['actual']['completion'] == 'safe_stop' else None
    tcollision = first_hazard(run['metric'], ('collision',))
    end = min(tcollision, times[-1] + 1e-6)
    post_pass = window(run, end, passed) if passed is not None and passed < end else None
    return {'pass_threshold_rear_axle_m': float(threshold), 'first_pass_threshold_time_s': passed,
            'maximum_forward_progress_m': float(local[:, 0].max()), 'final_forward_progress_m': float(local[-1, 0]),
            'actual_travel_distance_m': float(np.linalg.norm(np.diff(local[:, :2], axis=0), axis=1).sum()),
            'progress_at_2s_m': float(np.interp(2., times, local[:, 0])),
            'progress_at_8s_m': float(np.interp(8., times, local[:, 0])),
            'settled_stop_onset_s': stop_onset,
            'final_rear_axle_distance_to_obstacle_center_m': float(road.obstacle_pose[0] - local[-1, 0]),
            'post_pass_pre_collision_dynamics': post_pass,
            'note': 'Full progress is descriptive even after geometric collision; post-collision dynamics are excluded from mechanism windows.'}


def main():
    start = time.monotonic()
    manifest = check_manifest()
    protocol = read_json(HERE / 'config/protocol.json')
    ledger = read_json(RUNS / 'ledger.json')
    failures = [r for r in ledger['jobs'] if r['state'] != 'completed']
    assert not failures and len(ledger['jobs']) == 12, failures
    pairs = []
    noise_by_seed = {}
    new_metrics = []
    for case in manifest['cases']:
        road = load_geometry(case['episode_path'])
        for seed in protocol['seeds']:
            baseline_dir = CONTROLS / f"{case['case_id']}_sft_nodyn_seed{seed}"
            treatment_dir = RUNS / f"{case['case_id']}_timed_seed{seed}"
            base, timed = load(baseline_dir), load(treatment_dir)
            status = read_json(treatment_dir / 'status.json')
            baseline_config = yaml.safe_load((baseline_dir / 'config.yaml').read_text())
            treatment_config = yaml.safe_load((treatment_dir / 'config.yaml').read_text())
            for name in ('scenario', 'simulation', 'ego_override', 'obstacle', 'road', 'planner'):
                assert baseline_config[name] == treatment_config[name], name
            assert baseline_config['project']['checkpoint'] == treatment_config['project']['checkpoint']
            assert status['checkpoint'] == manifest['checkpoint']
            assert status['evaluation_protocol_sha256'] == manifest['evaluation_protocol_sha256']
            assert timed['metric']['metrics_schema'] == base['metric']['metrics_schema'] == 3
            new_metrics.append(timed['metric'])
            noise = read_json(treatment_dir / 'ordinal_noise.json')
            if seed in noise_by_seed:
                assert noise_by_seed[seed] == noise, 'Ordinal noise differs across cases for the same seed'
            noise_by_seed[seed] = noise
            assert np.array_equal(base['raw'][0], timed['raw'][0]), 'Initial raw candidate changed'
            assert base['queries'][0] == timed['queries'][0], 'Initial model inputs changed'
            raw_changed = np.flatnonzero(np.any(base['raw'] != timed['raw'], axis=(1, 2)))
            input_changed = [i for i, (a, b) in enumerate(zip(base['queries'], timed['queries']))
                             if a['input_fingerprints'] != b['input_fingerprints']]
            common_end = min(first_hazard(base['metric']), first_hazard(timed['metric']))
            windows = {}
            for name, end in [('first_1s', min(1., common_end)), ('first_2s', min(2., common_end)), ('common_pre_danger', common_end)]:
                windows[name] = {'original': window(base, end), 'timed': window(timed, end)}
            outcomes = {}
            for name, run in [('original', base), ('timed', timed)]:
                metric = run['metric']
                outcomes[name] = {'actual': metric['actual'], 'first_events_s': metric['first_events_s'],
                                  'actuators': metric['actuators'], 'reference': metric['reference'],
                                  'rollout': metric['rollout'], 'legacy': metric['legacy'],
                                  'progress': progress_summary(run, road),
                                  'own_pre_collision': window(run, first_hazard(metric, ('collision',)))}
            a, b = outcomes['original']['actual']['completion'], outcomes['timed']['actual']['completion']
            category = 'improved_completion' if a == 'incomplete' and b != 'incomplete' else (
                'regressed_completion' if a != 'incomplete' and b == 'incomplete' else (
                    'unchanged_completion' if a == b else 'changed_success_type'))
            pair = {'case_id': case['case_id'], 'seed': seed, 'metadata': case['metadata'],
                    'completion_comparison': category, 'outcomes': outcomes, 'mechanism_windows': windows,
                    'sampling': {'initial_raw_reference_exactly_equal': True, 'initial_input_exactly_equal': True,
                                 'same_seed_ordinal_noise_exactly_equal_across_cases': True,
                                 'first_changed_raw_reference_ordinal': int(raw_changed[0]) if len(raw_changed) else None,
                                 'first_changed_input_ordinal': input_changed[0] if input_changed else None,
                                 'note': 'Only ordinal noise remains paired after branching; subsequent conditions and raw references naturally differ.'},
                    'paths': {'original': str(baseline_dir), 'timed': str(treatment_dir)}}
            diagnostics = read_json(treatment_dir / 'timing_diagnostics.json')
            pair['intervention_summary'] = {'calls': len(diagnostics),
                'bypass_counts': dict(Counter(d['bypass_reason'] for d in diagnostics if d['bypass_reason'])),
                'negative_speed_clamp_calls': sum(d['negative_speed_clamped_intervals'] > 0 for d in diagnostics),
                'endpoint_hold_calls': sum(d['endpoint_hold_intervals'] > 0 for d in diagnostics),
                'endpoint_hold_intervals': sum(d['endpoint_hold_intervals'] for d in diagnostics),
                'max_same_timestamp_shift_m': max(d['same_timestamp_max_position_shift_m'] for d in diagnostics),
                'max_terminal_distance_shortfall_m': max(d['terminal_distance_shortfall_m'] for d in diagnostics),
                'median_compute_seconds': float(np.median([d['compute_seconds'] for d in diagnostics])),
                'p95_compute_seconds': float(np.percentile([d['compute_seconds'] for d in diagnostics], 95))}
            modified = np.load(treatment_dir / 'planner_outputs.npz')['corrected_local_xy_heading']
            geom = []
            for raw, corrected in zip(timed['raw'], modified):
                poses = np.c_[raw[:, :2], np.arctan2(raw[:, 3].astype(float), raw[:, 2].astype(float))]
                geom.append(shape_diagnostic(poses, corrected))
            pair['geometry'] = {name: max(g[name] for g in geom) for name in geom[0]}
            # On the intervention's realized states: raw vs corrected first chord,
            # without confusing that comparison with archived baseline states.
            active = [i for i, d in enumerate(diagnostics) if d['bypass_reason'] is None and timed['ego'][i]['time_s'] < common_end]
            pair['same_realized_query_first_speed_effect'] = {
                'active_calls_before_common_danger': len(active),
                'original_abs_error_mae_mps': float(np.mean([abs(diagnostics[i]['original_first_speed_mps'] - diagnostics[i]['vx_mps']) for i in active])) if active else None,
                'corrected_abs_error_mae_mps': float(np.mean([abs(diagnostics[i]['corrected_first_speed_mps'] - diagnostics[i]['vx_mps']) for i in active])) if active else None}
            pairs.append(pair)
            print(case['case_id'], seed, a, '->', b, 'events', outcomes['timed']['first_events_s'], flush=True)
    summary = {}
    for arm in ('original', 'timed'):
        actual = [p['outcomes'][arm]['actual'] for p in pairs]
        summary[arm] = {'denominator': len(actual), 'completion_counts': dict(Counter(r['completion'] for r in actual)),
                        **{name + '_count': sum(r[name] for r in actual) for name in GEOMETRIC}}
    result = {'protocol': protocol['version'], 'evaluation_protocol_sha256': manifest['evaluation_protocol_sha256'],
              'checkpoint': manifest['checkpoint'], 'pairs': pairs, 'counts': summary,
              'comparison_counts': dict(Counter(p['completion_comparison'] for p in pairs)),
              'cost': {'new_intervention_rollouts': len(pairs), 'disabled_reproduction_rollouts': 1,
                       'intervention_wall_seconds_sum': sum(m['rollout']['wall_seconds'] for m in new_metrics),
                       'parallel_batch_wall_seconds': ledger['elapsed_seconds'],
                       'disabled_wall_seconds': read_json(HERE / 'reports/disabled_reproduction.json')['wall_seconds'],
                       'analyze_wall_seconds': time.monotonic() - start},
              'checks': {'initial_inputs_and_outputs_exact_all_12': True, 'ordinal_noise_paired_all_149_queries': True,
                         'nonfinite_values': sum(m['rollout']['nonfinite_values'] for m in new_metrics),
                         'geometry_unknown_actual_samples': sum(m['actual']['coverage_unknown_samples'] for m in new_metrics),
                         'geometry_unknown_reference_points': sum(m['reference']['coverage_unknown_point_count'] for m in new_metrics),
                         'timestamp_order_errors': sum(m['rollout']['timestamp_order_errors'] for m in new_metrics)},
              'failed_tasks': failures, 'scope': 'Four fixed validation cases x three seeds. Counts describe this diagnostic cohort, not population safety.'}
    write_json(HERE / 'reports/paired_results.json', result)
    write_json(HERE / 'reports/intervention_full_metrics.json', new_metrics)
    with (HERE / 'reports/paired_table.csv').open('w', newline='') as stream:
        fields = ['case_id', 'seed', 'arm', 'completion', *GEOMETRIC, 'minimum_body_clearance_m',
                  'final_speed_mps', 'first_collision_s', 'first_map_departure_s', 'first_corridor_departure_s',
                  'final_progress_m', 'first_pass_s', 'settled_stop_onset_s', 'prefix_1s_first_speed_mae',
                  'prefix_1s_lqr_speed_mae', 'prefix_1s_force_clips', 'prefix_1s_max_abs_vy', 'prefix_1s_max_abs_yaw']
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        for pair in pairs:
            for arm in ('original', 'timed'):
                o = pair['outcomes'][arm]
                w = pair['mechanism_windows']['first_1s'][arm]
                writer.writerow({'case_id': pair['case_id'], 'seed': pair['seed'], 'arm': arm,
                    **{k: o['actual'][k] for k in ('completion', *GEOMETRIC, 'minimum_body_clearance_m', 'final_speed_mps')},
                    'first_collision_s': o['first_events_s']['collision'], 'first_map_departure_s': o['first_events_s']['drivable_departure'],
                    'first_corridor_departure_s': o['first_events_s']['corridor_departure'],
                    'final_progress_m': o['progress']['final_forward_progress_m'], 'first_pass_s': o['progress']['first_pass_threshold_time_s'],
                    'settled_stop_onset_s': o['progress']['settled_stop_onset_s'],
                    'prefix_1s_first_speed_mae': w['reference_first_minus_actual_vx_mae_mps'],
                    'prefix_1s_lqr_speed_mae': w['lqr_target_minus_actual_vx_mae_mps'],
                    'prefix_1s_force_clips': w['force_clipped_count'], 'prefix_1s_max_abs_vy': w['max_abs_vy_mps'],
                    'prefix_1s_max_abs_yaw': w['max_abs_yaw_radps']})
    print(summary, result['comparison_counts'], result['cost'])


if __name__ == '__main__':
    main()
