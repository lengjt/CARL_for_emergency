"""Verify archived controls and freeze exact source/config/artifact identities."""
import subprocess
import yaml
from . import ROOT, HERE, CONTROLS, read_json, write_json
from flow_sft.index import sha256, validate_frozen_selection


def check_manifest():
    manifest = read_json(HERE / 'config/manifest.json')
    for path, expected in manifest['frozen_files_sha256'].items():
        assert sha256(ROOT / path) == expected, f'Changed frozen file: {path}'
    for record in manifest['controls']:
        directory = ROOT / record['path']
        for name, expected in record['files_sha256'].items():
            assert sha256(directory / name) == expected, f'Changed archived control: {directory / name}'
    return manifest


def main():
    assert subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() == 'codex/flow-planner-sft'
    assert validate_frozen_selection()['passed']
    protocol = read_json(HERE / 'config/protocol.json')
    cohort = read_json(ROOT / '09_sft_closed_loop_audit/config/case_manifest.json')
    cases = [c for c in cohort['cases'] if c['case_id'] in protocol['cases']]
    checkpoint = cohort['checkpoints']['sft_nodyn']
    assert sha256(ROOT / checkpoint['path']) == checkpoint['sha256']
    paths = ['09_sft_closed_loop_audit/config/protocol.json', '09_sft_closed_loop_audit/config/case_manifest.json',
             '09_sft_closed_loop_audit/audit/metrics.py', '09_sft_closed_loop_audit/audit/geometry.py',
             '09_sft_closed_loop_audit/audit/run_case.py', '04_nuplan_static_obstacle/run_three_lane_flow_ocd.py',
             '04_nuplan_static_obstacle/run_experiment.py', '05_nuplan_ocd_comparison/ocd_motion_model.py',
             '05_nuplan_ocd_comparison/run_comparison.py', '02_extreme_avoidance/extreme_avoidance/backend.py',
             '02_extreme_avoidance/configs/vehicle.json']
    for path in paths:
        frozen = subprocess.check_output(['git', 'show', '5962001:' + path], cwd=ROOT)
        import hashlib
        assert hashlib.sha256(frozen).hexdigest() == sha256(ROOT / path), path
    upstream_files = ['Flow-Planner/flow_planner/planner.py',
                      'Flow-Planner/flow_planner/model/flow_planner_model/flow_planner.py',
                      'nuplan-devkit/nuplan/planning/simulation/planner/ml_planner/transform_utils.py',
                      'nuplan-devkit/nuplan/planning/simulation/controller/tracker/lqr.py',
                      'nuplan-devkit/nuplan/planning/simulation/controller/tracker/tracker_utils.py']
    paths += ['01_flow_planner/upstream/' + p for p in upstream_files]
    paths += [checkpoint['path'], '10_sft_reference_timing/config/protocol.json']
    paths += [str(p.relative_to(ROOT)) for p in (HERE / 'timing').glob('*.py')
              if p.name in ('run_case.py', 'retime.py', 'bridge.py', 'random_stream.py')]
    controls = []
    ledger = read_json(CONTROLS / 'ledger.json')
    for case in cases:
        assert sha256(ROOT / case['config']) == case['config_sha256']
        paths.append(case['config'])
        config = yaml.safe_load((ROOT / case['config']).read_text())
        paths += [config['project']['upstream_run_config'], config['project']['inference_config']]
        for seed in protocol['seeds']:
            directory = CONTROLS / f"{case['case_id']}_sft_nodyn_seed{seed}"
            status = read_json(directory / 'status.json')
            actual = yaml.safe_load((directory / 'config.yaml').read_text())
            assert status['completed'] and status['checkpoint'] == checkpoint
            if status['protocol_sha256'] != cohort['protocol_sha256']:
                # The original pilot predates the stage-09 protocol note update;
                # immutable status is retained, while final schema-3 analysis
                # and the stage-09 ledger identify its actual reanalysis policy.
                record = next(j for j in ledger['jobs'] if j['case_id'] == case['case_id']
                              and j['model'] == 'sft_nodyn' and j['seed'] == seed)
                assert record['reanalysis_protocol_sha256'] == cohort['protocol_sha256']
                from audit.metrics import evaluate_run
                recalculated = evaluate_run(directory, case, output=False)
                archived = read_json(directory / 'full_metrics.json')
                for field in ('actual', 'first_events_s', 'actuators', 'reference'):
                    assert recalculated[field] == archived[field], field
            for key in ('scenario', 'simulation', 'ego_override', 'obstacle', 'road'):
                assert actual[key] == config[key]
            assert actual['planner'] == {**config['planner'], 'seed': seed}
            assert PathString(actual['project']['checkpoint']) == PathString(ROOT / checkpoint['path'])
            assert read_json(directory / 'full_metrics.json')['metrics_schema'] == 3
            names = ['config.yaml', 'status.json', 'planner_outputs.npz', 'planner_queries.json', 'lqr_profiles.json',
                     'full_metrics.json', 'aligned_diagnostics.json', 'obstacle/ego_states.csv',
                     'obstacle/lqr_controls.csv', 'obstacle/ocd_states_controls.csv',
                     'obstacle/reference_trajectories_global.npz']
            controls.append({'case_id': case['case_id'], 'seed': seed, 'path': str(directory.relative_to(ROOT)),
                             'original_status_protocol_sha256': status['protocol_sha256'],
                             'verified_final_analysis_protocol_sha256': cohort['protocol_sha256'],
                             'files_sha256': {name: sha256(directory / name) for name in names}})
    paths = sorted({str(PathString(p).relative_to(ROOT)) if PathString(p).is_absolute() else p for p in paths})
    result = {'baseline_commit': '596200193e45d3a9a879d5de51706c29e39e5b80', 'checkpoint': checkpoint,
              'cases': cases, 'controls': controls, 'evaluation_protocol_sha256': cohort['protocol_sha256'],
              'frozen_files_sha256': {p: sha256(ROOT / p) for p in paths},
              'frozen_expert_selection_verified': True,
              'note': 'Full archived control log hashes verified before reuse. All prior tracked execution/evaluation code matches 5962001; upstream files recorded read-only.'}
    path = HERE / 'config/manifest.json'
    if path.exists():
        assert read_json(path) == result, 'Frozen manifest exists; do not silently replace protocol or sources'
    else:
        write_json(path, result)
    print('Frozen: 12 archived controls, EMA, scenario/controller/evaluation sources and intervention v1')


from pathlib import Path as PathString

if __name__ == '__main__':
    main()
