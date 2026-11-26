"""Compact, inspectable event windows; no executed state at/after first collision."""
from . import HERE, RUNS, CONTROLS, read_json, write_json
from .analyze import load, first_hazard


def main():
    pairs = read_json(HERE / 'reports/paired_results.json')['pairs']
    records = []
    for pair in pairs:
        for arm in ('original', 'timed'):
            directory = CONTROLS / f"{pair['case_id']}_sft_nodyn_seed{pair['seed']}" if arm == 'original' else RUNS / f"{pair['case_id']}_timed_seed{pair['seed']}"
            run = load(directory)
            danger = first_hazard(run['metric'])
            collision = first_hazard(run['metric'], ('collision',))
            center = min(danger, run['metric']['rollout']['duration_s'])
            rows = []
            for index, data in enumerate(run['aligned']['planning_and_actual']):
                t = data['actual']['time_s']
                if not center - 1.2 <= t <= center + .4 or t >= collision:
                    continue
                row = {'actual': data['actual'], 'reference': dict(data['reference'])}
                if index + 1 < len(run['ego']) and run['ego'][index + 1]['time_s'] >= collision:
                    row['reference'].pop('tracking_next_position_error_m', None)
                    row['reference'].pop('tracking_next_heading_error_rad', None)
                if index < len(run['controls']):
                    ocd = run['ocd'][index]
                    row['issued_command'] = {**run['controls'][index],
                        'force_request_raw_N': ocd['force_request_raw_N'],
                        'force_request_clipped_N': ocd['force_request_clipped_N'],
                        'steering_request_rad': ocd['steering_request_rad'],
                        'lqr_target_speed_mps': run['lqr'][index]['target_velocity_mps']}
                rows.append(row)
            records.append({'case_id': pair['case_id'], 'seed': pair['seed'], 'arm': arm,
                            'center_s': center, 'first_events_s': run['metric']['first_events_s'],
                            'collision_censor_s': collision, 'rows': rows,
                            'note': 'If no danger, center is rollout end. State rows at/after collision and tracking responses at/after collision are excluded.'})
    write_json(HERE / 'reports/event_windows.json', records)
    print('Wrote', len(records), 'time-aligned event windows')


if __name__ == '__main__':
    main()
