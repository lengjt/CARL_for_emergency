"""Check real data pairs differing in ego speed against the actual encoder arguments."""
import copy
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import HERE,ROOT
from .condition_audit import physical_key
from flow_sft.index import build_episode_catalog,read_index
from flow_sft.adapter import ExpertFlowDataset


def main():
    catalog=build_episode_catalog();split=json.loads((ROOT/'08_flow_planner_sft/manifests/split_seed3402.json').read_text())
    excluded=set(split['episodes']['test']);groups=defaultdict(list)
    for key,metadata in catalog.items():
        if key in excluded:continue
        episode=json.loads(Path(metadata['episode_path']).read_text());changed=copy.deepcopy(episode)
        changed['initial_ego_state']['longitudinal_velocity_mps']=0.
        groups[(physical_key(changed),metadata['peak_scale'])].append(key)
    initial={}
    for record in read_index(ROOT/'08_flow_planner_sft/manifests/accepted_samples.jsonl'):
        if record.episode_id in excluded or record.episode_id in initial:continue
        ep=json.loads(Path(record.episode_path).read_text());z=np.load(Path(record.rollout_dir)/'reference_solutions.npz')
        if int(z['query_timestamp_us'][record.solution_index])==ep['initial_ego_state']['timestamp_us']:initial[record.episode_id]=record
    checks=[]
    for keys in groups.values():
        eligible=sorted([key for key in keys if key in initial],key=lambda key:catalog[key]['initial_speed_mps'])
        if len(eligible)<2:continue
        first,second=eligible[0],eligible[-1]
        if not catalog[first]['dataset'].startswith('three_lane'):continue
        if catalog[first]['initial_speed_mps']==catalog[second]['initial_speed_mps']:continue
        samples=[ExpertFlowDataset([initial[key]])[0] for key in (first,second)]
        effective_keys=('neighbor_past','lanes','lanes_speedlimit','lanes_has_speedlimit','routes','map_objects')
        differences={key:float((getattr(samples[0],key).float()-getattr(samples[1],key).float()).abs().max()) for key in effective_keys}
        checks.append({'episode_a':first,'episode_b':second,'speed_a_mps':catalog[first]['initial_speed_mps'],'speed_b_mps':catalog[second]['initial_speed_mps'],
                       'peak_scale':catalog[first]['peak_scale'],'effective_encoder_max_differences':differences,
                       'ego_current_velocity_difference_mps':float(samples[0].ego_current[4]-samples[1].ego_current[4]),
                       'effective_inputs_identical':all(v==0 for v in differences.values()),
                       'expert_reference_xy_rms_m':float(np.sqrt(np.mean(np.sum((samples[0].ego_future[:,:2].numpy()-samples[1].ego_future[:,:2].numpy())**2,axis=-1))))})
        if len(checks)>=8:break
    (HERE/'reports/speed_input_aliasing.json').write_text(json.dumps({'data_splits':['train','validation'],'checks':checks,
        'note':'Reference maneuvers may differ; trajectory deltas here document data ambiguity and are not a paired same-mode performance estimate.'},indent=2)+'\n')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
