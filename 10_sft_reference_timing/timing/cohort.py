"""Exactly twelve new intervention runs; reuse archived controls, preserve failures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time
from . import ROOT, HERE, RUNS, read_json, write_json
from .prepare import check_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    manifest = check_manifest()
    protocol = read_json(HERE / 'config/protocol.json')
    assert read_json(HERE / 'reports/offline.json')['all_selected_disabled_position_lqr_acceleration_checks_passed']
    assert read_json(HERE / 'reports/disabled_reproduction.json')['passed']
    start = time.monotonic()
    jobs = [(case, seed) for case in protocol['cases'] for seed in protocol['seeds']]
    assert len(jobs) == 12
    environment = dict(os.environ, PYTHONPATH=str(HERE), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')

    def execute(job):
        case, seed = job
        directory = RUNS / f'{case}_timed_seed{seed}'
        record = {'case_id': case, 'seed': seed, 'directory': str(directory)}
        if time.monotonic() - start > protocol['budget_wall_seconds']:
            return {**record, 'state': 'budget_not_started'}
        if (directory / 'status.json').exists():
            status = read_json(directory / 'status.json')
            if not status['completed']:
                return {**record, 'state': 'previous_failure_preserved'}
            assert status['checkpoint'] == manifest['checkpoint']
            assert status['intervention_protocol_sha256'] == manifest['frozen_files_sha256']['10_sft_reference_timing/config/protocol.json']
            record['reused_completed_run'] = True
        else:
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / 'execution.log').open('w') as log:
                process = subprocess.run([sys.executable, '-u', '-m', 'timing.run_case', '--case', case, '--seed', str(seed)],
                                         cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            if process.returncode:
                return {**record, 'state': 'simulation_failed', 'returncode': process.returncode}
        with (directory / 'metrics.log').open('w') as log:
            process = subprocess.run([sys.executable, '-m', 'audit.metrics', '--case', case, '--run-dir', str(directory)],
                                     cwd=ROOT, env=dict(environment, PYTHONPATH=str(ROOT / '09_sft_closed_loop_audit')),
                                     stdout=log, stderr=subprocess.STDOUT)
        return {**record, 'state': 'completed' if process.returncode == 0 else 'metrics_failed'}

    ledger = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(execute, jobs):
            ledger.append(record)
            write_json(RUNS / 'ledger.json', {'elapsed_seconds': time.monotonic() - start, 'planned': len(jobs), 'jobs': ledger})
            print(record, flush=True)


if __name__ == '__main__':
    main()
