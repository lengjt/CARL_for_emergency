"""Collect paired results without treating this stratified cohort as a population estimate."""
import csv
import json
from collections import Counter
from pathlib import Path
import time
import shutil

from . import HERE,ROOT,RUN_ROOT
from .metrics import evaluate_run
from flow_sft.index import sha256,validate_frozen_selection


def main():
    started=time.monotonic()
    manifest=json.loads((HERE/'config/case_manifest.json').read_text())
    ledger=json.loads((RUN_ROOT/'ledger.json').read_text())
    assert ledger['finished_records']==manifest['planned_model_rollouts']
    results=[];failures=[]
    for job in ledger['jobs']:
        if job['state']!='completed':failures.append(job);continue
        directory=Path(job['directory']);case=next(c for c in manifest['cases'] if c['case_id']==job['case_id'])
        old=json.loads((directory/'full_metrics.json').read_text())
        if old.get('metrics_schema',0)<3:
            if not (directory/'full_metrics_pre_command_alignment.json').exists():
                shutil.copy2(directory/'full_metrics.json',directory/'full_metrics_pre_command_alignment.json')
            old=evaluate_run(directory,case)
        results.append(old)
    summaries=[]
    for case in manifest['cases']:
        row={key:case[key] for key in ('case_id','episode_id','reason','seeds','metadata','expert_qualified_solution_exists')}
        row['models']={}
        for model in ('official','sft_nodyn'):
            runs=[r for r in results if r['case_id']==case['case_id'] and r['model']==model]
            row['models'][model]={'denominator':len(runs),'seed_results':[{
                'seed':r['seed'],'collision':r['actual']['collision'],'map_drivable_departure':r['actual']['drivable_departure'],
                'connected_corridor_departure':r['actual']['corridor_departure'],'completion':r['actual']['completion'],
                'minimum_clearance_m':r['actual']['minimum_body_clearance_m'],'first_events_s':r['first_events_s'],
                'final_speed_mps':r['actual']['final_speed_mps'],'tracking_position_rmse_m':r['actual']['tracking_position_rmse_m']}
                for r in sorted(runs,key=lambda r:r['seed'])]}
        summaries.append(row)
    aggregate={}
    for model in ('official','sft_nodyn'):
        runs=[r for r in results if r['model']==model and r['seed']==0]
        aggregate[model]={'denominator':len(runs),'collision_cases':sum(r['actual']['collision'] for r in runs),
            'map_drivable_departure_cases':sum(r['actual']['drivable_departure'] for r in runs),
            'connected_corridor_departure_cases':sum(r['actual']['corridor_departure'] for r in runs),
            'completion_counts':dict(Counter(r['actual']['completion'] for r in runs))}
    result={'protocol_sha256':manifest['protocol_sha256'],'checkpoints':manifest['checkpoints'],
        'case_selection':'12 metadata-stratified validation cases; four preselected diagnostic cases have three seeds. Counts are cohort counts, not population success rates.',
        'base_seed_selected_cohort_counts':aggregate,'per_case':summaries,'per_rollout':results,'failures':failures,
        'cost':{'planned_model_rollouts':40,'actual_model_rollouts':len(results)+len(failures),
                'reused_pilot_rollouts':sum(j.get('reused_completed_pilot',False) for j in ledger['jobs']),
                'sum_model_simulation_wall_seconds':sum(r['rollout']['wall_seconds'] for r in results),
                'parallel_cohort_wall_seconds_excluding_initial_pilots':ledger['elapsed_seconds'],
                'collect_wall_seconds':time.monotonic()-started},
        'full_evaluation_checks':{'nonfinite_values':sum(r['rollout']['nonfinite_values'] for r in results),
            'geometry_unknown_sample_count':sum(r['actual']['coverage_unknown_samples'] for r in results),
            'timestamp_order_errors':sum(r['rollout']['timestamp_order_errors'] for r in results)},
        'baseline_revalidated':validate_frozen_selection()['passed']}
    for name,checkpoint in manifest['checkpoints'].items():assert sha256(ROOT/checkpoint['path'])==checkpoint['sha256']
    (HERE/'reports/cohort_results.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    with (HERE/'reports/rollout_table.csv').open('w',newline='') as stream:
        fields=['case_id','model','seed','collision','map_drivable_departure','connected_corridor_departure','completion','min_clearance_m','first_collision_s','first_map_departure_s','first_corridor_departure_s','final_speed_mps','wall_seconds']
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for row in results:
            a=row['actual'];events=row['first_events_s']
            writer.writerow({'case_id':row['case_id'],'model':row['model'],'seed':row['seed'],'collision':a['collision'],
                'map_drivable_departure':a['drivable_departure'],'connected_corridor_departure':a['corridor_departure'],'completion':a['completion'],
                'min_clearance_m':a['minimum_body_clearance_m'],'first_collision_s':events['collision'],'first_map_departure_s':events['drivable_departure'],
                'first_corridor_departure_s':events['corridor_departure'],'final_speed_mps':a['final_speed_mps'],'wall_seconds':row['rollout']['wall_seconds']})
    print(json.dumps({'counts':aggregate,'cost':result['cost'],'failures':failures,'checks':result['full_evaluation_checks']},indent=2))


if __name__=='__main__':main()
