"""Compare executed dynamic states to accepted train-query audit fields (not model inputs)."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import HERE,ROOT,RUN_ROOT
from .metrics import read_csv
from flow_sft.index import read_index


def main():
    split=json.loads((ROOT/'08_flow_planner_sft/manifests/split_seed3402.json').read_text())
    train=set(split['episodes']['train'])
    grouped=defaultdict(list)
    for row in read_index(ROOT/'08_flow_planner_sft/manifests/accepted_samples.jsonl'):
        if row.episode_id in train:grouped[row.rollout_dir].append(row.solution_index)
    chunks=[]
    for directory,indices in grouped.items():
        z=np.load(Path(directory)/'reference_solutions.npz');chunks.append(z['dynamics_condition'][indices,:4])
    values=np.concatenate(chunks)
    names=['vx_mps','vy_mps','yaw_rate_radps','steering_rad']
    result={'accepted_train_queries':len(values),'train_quantiles':{},'diagnostic_executions':[]}
    for index,name in enumerate(names):
        result['train_quantiles'][name]={str(q):float(np.quantile(values[:,index],q)) for q in (0,.001,.01,.5,.99,.999,1)}
    for case in ('case_00','case_07'):
        raw=RUN_ROOT/f'{case}_sft_nodyn_seed0/obstacle/ego_states.csv'
        rows=read_csv(raw);series=np.array([[r[k] for k in ('rear_axle_vx_mps','rear_axle_vy_mps','yaw_rate_radps','tire_steering_angle_rad')] for r in rows])
        record={'case_id':case,'actual':{}}
        for index,name in enumerate(names):
            outside=(series[:,index]<values[:,index].min())|(series[:,index]>values[:,index].max())
            first=np.flatnonzero(outside)
            record['actual'][name]={'min':float(series[:,index].min()),'max':float(series[:,index].max()),
                'outside_train_minmax_count':int(outside.sum()),'first_outside_train_minmax_s':float(rows[first[0]]['time_s']) if len(first) else None}
        result['diagnostic_executions'].append(record)
    result['note']='These fields audit state-distribution shift; they are not all consumed by the frozen model. Train extrema can include unstable yet previously admitted rollouts.'
    (HERE/'reports/state_distribution.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
