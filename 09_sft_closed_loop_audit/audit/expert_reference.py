"""Re-evaluate existing exact-condition expert execution without collecting new data."""
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from . import HERE
from .metrics import evaluate_run, read_csv


def main():
    cases=json.loads((HERE/'config/case_manifest.json').read_text())['cases']
    results=[]
    for case in cases:
        for rollout in case['expert_rollouts']:
            if not rollout['admitted']:continue
            source=Path(rollout['raw_run_directory'])
            summary=json.loads((source/'summary.json').read_text())
            assert summary['initial_speed_mps']==case['metadata']['initial_speed_mps']
            assert summary['internal_peak_scale']==case['metadata']['peak_scale']
            assert summary['replan_period_s']==.1 and summary['lqr_ocd_period_s']==.1
            output=HERE/'runs/expert_reference'/f"{case['case_id']}_{rollout['maneuver']}"
            raw=output/'obstacle';raw.mkdir(parents=True,exist_ok=True)
            rows=read_csv(source/'ego_states.csv')
            for row in rows:
                row['three_lane_margin_m']=row['road_margin_m']
                row['three_lane_check_active']=1.
            with (raw/'ego_states.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            shutil.copy2(source/'ocd_states_controls.csv',raw/'ocd_states_controls.csv')
            trajectory=np.load(source/'reference_trajectories_detailed_global.npz')['trajectories']
            np.savez_compressed(raw/'reference_trajectories_global.npz',trajectories=trajectory[...,:5])
            (raw/'summary.json').write_text(json.dumps({'wall_seconds':summary['wall_time_s'],
                'first_obstacle_collision_time_s':summary['first_collision_time_s'],
                'first_three_lane_departure_before_pass_time_s':summary['first_offroad_time_s'],
                'minimum_three_lane_margin_before_pass_m':summary['minimum_road_margin_m'],
                'minimum_speed_mps':summary['minimum_speed_mps'],'final_speed_mps':summary['final_speed_mps']}))
            (output/'status.json').write_text(json.dumps({'model':'expert_'+rollout['maneuver'],'seed':None,
                'termination_reason':'archived expert scenario exhaustion','source':str(source),
                'wall_seconds':summary['wall_time_s'],'completed':True}))
            result=evaluate_run(output,case)
            result['expert_provenance']={'source':str(source),'rollout_id':rollout['rollout_id'],
                'admitted_in_frozen_manifest':True,'source_config':summary['scenario_config_path'],
                'simulation_was_rerun':False,'wall_seconds_is_archived_runtime':True,
                'reference_policy':'deterministic constrained branch, no diffusion sampling',
                'matching':'same episode ID, initial speed, initial lane pose, obstacle config, peak scale, replan/LQR period and duration'}
            results.append(result)
            print(case['case_id'],rollout['maneuver'],result['actual']['completion'],flush=True)
    (HERE/'reports/expert_references.json').write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':main()
