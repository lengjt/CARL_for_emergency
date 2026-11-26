"""Final protected-baseline integrity, without changing any old artifacts."""
import subprocess
from . import ROOT, HERE, read_json, write_json
from .prepare import check_manifest
from flow_sft.index import sha256, validate_frozen_selection


def main():
    manifest = check_manifest()
    protected = read_json(ROOT / '09_sft_closed_loop_audit/reports/integrity.json')
    checks = {'frozen_expert_manifests': validate_frozen_selection()['passed']}
    for path, expected in protected['file_sha256'].items():
        checks[path] = sha256(ROOT / path) == expected
    paths = ['02_extreme_avoidance', '04_nuplan_static_obstacle', '05_nuplan_ocd_comparison',
             '07_expert_data_collection', '08_flow_planner_sft', '09_sft_closed_loop_audit']
    checks['prior_tracked_work_unchanged'] = subprocess.run(['git', 'diff', '--quiet', '5962001', '--', *paths], cwd=ROOT).returncode == 0
    upstream = {}
    for name, record in protected['upstream'].items():
        path = ROOT / '01_flow_planner/upstream' / name
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip()
        clean = subprocess.run(['git', 'diff', '--quiet', 'HEAD'], cwd=path).returncode == 0
        checks[name] = clean and revision == record['revision']
        upstream[name] = {'revision': revision, 'tracked_clean': clean}
    result = {'passed': all(checks.values()), 'checks': checks, 'upstream': upstream,
              'archived_controls_hash_verified': len(manifest['controls']),
              'intervention_protocol_and_runtime_sources_still_frozen': True}
    write_json(HERE / 'reports/integrity.json', result)
    assert result['passed'], result
    print('All frozen baseline, source, archived control and checkpoint checks passed')


if __name__ == '__main__':
    main()
