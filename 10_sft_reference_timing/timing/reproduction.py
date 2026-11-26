"""Exact comparison of the disabled pilot with the archived case-00 control."""
import numpy as np
from . import HERE, RUNS, CONTROLS, read_json, write_json
from .prepare import check_manifest
from audit.metrics import read_csv


def main():
    check_manifest()
    a = CONTROLS / 'case_00_sft_nodyn_seed0'
    b = RUNS / 'case_00_disabled_seed0'
    checks = {}
    for name, key in (('planner_outputs.npz', 'local_xy_cos_sin'),
                      ('obstacle/reference_trajectories_global.npz', 'trajectories')):
        original, repeated = np.load(a / name)[key], np.load(b / name)[key]
        checks[name] = {'exactly_equal': np.array_equal(original, repeated),
                        'max_absolute_difference': float(np.abs(original - repeated).max()),
                        'shape': list(original.shape)}
    for name in ('obstacle/ego_states.csv', 'obstacle/lqr_controls.csv', 'obstacle/ocd_states_controls.csv'):
        original, repeated = read_csv(a / name), read_csv(b / name)
        checks[name] = {'exactly_equal': original == repeated, 'rows': len(original)}
    checks['input_fingerprints'] = {'exactly_equal': read_json(a / 'planner_queries.json') == read_json(b / 'planner_queries.json')}
    checks['lqr_profiles'] = {'exactly_equal': read_json(a / 'lqr_profiles.json') == read_json(b / 'lqr_profiles.json')}
    result = {'passed': all(c['exactly_equal'] for c in checks.values()), 'checks': checks,
              'new_disabled_rollouts': 1, 'wall_seconds': read_json(b / 'status.json')['wall_seconds'],
              'ordinal_noise_records': len(read_json(b / 'ordinal_noise.json')),
              'scope': 'One complete 149-query rollout; exact legacy sequence/trajectory/execution equivalence, not an assertion that later intervention inputs remain equal.'}
    write_json(HERE / 'reports/disabled_reproduction.json', result)
    assert result['passed'], result
    print('Disabled full-rollout reproduction is bitwise/numerically exact')


if __name__ == '__main__':
    main()
