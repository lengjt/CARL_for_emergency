"""Compare observed model inputs before and after execution in strict scale pairs."""
import json
import numpy as np
from . import HERE,RUN_ROOT


def main():
    pairs=[('case_00','case_03'),('case_02','case_04'),('case_05','case_06'),('case_07','case_08')]
    rows=[]
    for a,b in pairs:
        for model in ('official','sft_nodyn'):
            directories=[RUN_ROOT/f'{case}_{model}_seed0' for case in (a,b)]
            if not all((p/'planner_outputs.npz').exists() for p in directories):continue
            data=[np.load(p/'planner_outputs.npz') for p in directories]
            queries=[json.loads((p/'planner_queries.json').read_text()) for p in directories]
            n=min(len(q) for q in queries)
            history=[z['neighbor_past'][:n,0,:,:8] for z in data]
            delta=(history[0]-history[1])/np.asarray([20,20,1,1,20,20,20,20])
            norms=np.sqrt(np.mean(delta**2,axis=(1,2)))
            times=np.asarray([(q['timestamp_us']-queries[0][0]['timestamp_us'])*1e-6 for q in queries[0][:n]])
            first=np.flatnonzero(norms>1e-7)
            row={'case_a':a,'case_b':b,'model':model,
                 'initial_all_input_fingerprints_equal':queries[0][0]['input_fingerprints']==queries[1][0]['input_fingerprints'],
                 'initial_raw_output_max_abs_difference':float(np.abs(data[0]['local_xy_cos_sin'][0]-data[1]['local_xy_cos_sin'][0]).max()),
                 'first_normalized_history_difference_time_s':float(times[first[0]]) if len(first) else None,
                 'normalized_history_rms_difference_at_times':{str(t):float(norms[np.argmin(np.abs(times-t))]) for t in (0,.5,1,2,3,5)},
                 'observed_query_velocity_at_times':{str(t):[float(q[min(n-1,int(np.argmin(np.abs(times-t))))]['query_vx']) for q in queries] for t in (0,.5,1,2,3,5)},
                 'within_history_time_variation_max':[float(np.abs(h-h[:,-1:]).max()) for h in history],
                 'interpretation':'In this static-obstacle setup, each history is tiled current-frame object geometry, not ego-relative motion history. Between-rollout differences reflect realized current position/heading, not explicit ego speed or a measured peak scale.'}
            rows.append(row)
    (HERE/'reports/input_response.json').write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
