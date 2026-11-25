"""Frozen-data identifiability, admission bias and cross-split geometry audit."""
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import ROOT, HERE
from flow_sft.index import build_episode_catalog, validate_frozen_selection, read_index
from flow_sft.adapter import ExpertFlowDataset


def canonical(value):
    if isinstance(value,float):return round(value,6)
    if isinstance(value,list):return [canonical(x) for x in value]
    if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
    return value


def physical_key(episode):
    payload={key:episode[key] for key in ('scenario','initial_ego_state','obstacles','vehicle')}
    payload['scenario']={key:value for key,value in payload['scenario'].items() if key!='modified_token'}
    return hashlib.sha256(json.dumps(canonical(payload),sort_keys=True).encode()).hexdigest()


def main():
    catalog=build_episode_catalog()
    validation=validate_frozen_selection()
    split=json.loads((ROOT/'08_flow_planner_sft/manifests/split_seed3402.json').read_text())
    split_of={key:name for name,keys in split['episodes'].items() for key in keys}
    groups=defaultdict(list); episodes={};rollouts={};conditions=defaultdict(lambda:defaultdict(Counter))
    dataset_conditions=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    initial_solutions=defaultdict(list)
    records=read_index(ROOT/'08_flow_planner_sft/manifests/accepted_samples.jsonl')
    record_of={r.solution_id:r for r in records}
    accepted_first={}
    for dataset,details in validation['datasets'].items():
        root=Path(details['path']);manifest=json.loads((root/'dataset_manifest.json').read_text())
        accepted=set(manifest['accepted_solution_ids'])
        for rollout in manifest['rollouts']:
            key=rollout['episode_id'];rollouts.setdefault(key,[]).append(rollout)
            scale=catalog[key]['peak_scale'];mode=rollout['maneuver_type']
            conditions[str(scale)][mode]['rollouts']+=1
            qualified=len(set(rollout['solution_ids'])&accepted)
            conditions[str(scale)][mode]['qualified_rollouts']+=int(qualified>0)
            conditions[str(scale)][mode]['accepted_labels']+=qualified
            dataset_conditions[dataset][str(scale)][mode].update({'rollouts':1,'qualified_rollouts':int(qualified>0),'accepted_labels':qualified})
            # Test trajectories do not inform this diagnostic stage. Their
            # geometry/split metadata may still be counted for overlap auditing.
            if not qualified or split_of[key]=='test':continue
            directory=root/'rollouts'/rollout['rollout_id']
            with np.load(directory/'reference_solutions.npz') as z:
                for index,sid in enumerate(z['solution_ids'].astype(str)):
                    if sid not in accepted:continue
                    episode=json.loads(Path(catalog[key]['episode_path']).read_text())
                    if int(z['query_timestamp_us'][index])!=episode['initial_ego_state']['timestamp_us']:continue
                    context=None
                    planning_id=str(z['planning_sample_ids'][index])
                    for line in (directory/'planning_inputs.jsonl').open():
                        item=json.loads(line)
                        if item['planning_sample_id']==planning_id:context=item['context'];break
                    assert context is not None
                    signature=hashlib.sha256(json.dumps(canonical(context),sort_keys=True).encode()).hexdigest()
                    ref=z['reference_local'][index].copy()
                    v=ref[:,4];a=ref[:,5]
                    brake=np.flatnonzero(a < -.2)
                    data={'episode_id':key,'solution_id':sid,'mode':mode,'scale':scale,'split':split_of[key],
                          'context_sha256_rounded_1e_6':signature,'speed_t0_mps':float(v[0]),
                          'speed_t1_mps':float(v[10]),'speed_t3_mps':float(v[30]),'speed_t8_mps':float(v[-1]),
                          'first_reference_decel_below_minus_0p2_s':float(ref[brake[0],0]) if len(brake) else None,
                          'initial_reference_accel_mps2':float(a[0]),'reference':ref}
                    initial_solutions[key].append(data)
                    accepted_first.setdefault(key,record_of[sid])
        for episode_id in manifest['episode_ids']:
            episode=json.loads(Path(catalog[episode_id]['episode_path']).read_text())
            episodes[episode_id]=episode
            groups[physical_key(episode)].append(episode_id)
    multiscale=[keys for keys in groups.values() if len({catalog[key]['peak_scale'] for key in keys})>1]
    pair_rows=[];identical_context_pairs=0;different_same_mode=0
    for keys in multiscale:
        for first,second in itertools.combinations(sorted(keys),2):
            if catalog[first]['peak_scale']==catalog[second]['peak_scale']:continue
            for a in initial_solutions[first]:
                for b in initial_solutions[second]:
                    if a['mode']!=b['mode']:continue
                    equal=a['context_sha256_rounded_1e_6']==b['context_sha256_rounded_1e_6']
                    delta=a['reference'][1:,1:3]-b['reference'][1:,1:3]
                    rms=float(np.sqrt(np.mean(np.sum(delta**2,axis=-1))))
                    identical_context_pairs+=int(equal)
                    different_same_mode+=int(equal and rms>1.)
                    pair_rows.append({'episode_a':first,'episode_b':second,'scale_a':a['scale'],'scale_b':b['scale'],
                                      'mode':a['mode'],'context_equal':equal,'trajectory_xy_rms_m':rms,
                                      'speed_t3_delta_mps':a['speed_t3_mps']-b['speed_t3_mps'],
                                      'brake_time_a':a['first_reference_decel_below_minus_0p2_s'],
                                      'brake_time_b':b['first_reference_decel_below_minus_0p2_s']})
    # Verify actual full official tensors, including map/route, for a bounded set
    # of strict paired initial contexts; raw-context hashes alone are not sufficient.
    tensor_comparisons=[]
    selected=[]
    for row in sorted(pair_rows,key=lambda r:-r['trajectory_xy_rms_m']):
        key=(row['episode_a'],row['episode_b'])
        if row['context_equal'] and key not in selected:
            selected.append(key)
        if len(selected)>=8:break
    for first,second in selected:
        samples=[ExpertFlowDataset([accepted_first[key]])[0] for key in (first,second)]
        tensor_keys=['ego_past','ego_current','neighbor_past','lanes','routes','map_objects','lanes_speedlimit','lanes_has_speedlimit','routes_speedlimit','routes_has_speedlimit']
        per_key={key:float((getattr(samples[0],key).float()-getattr(samples[1],key).float()).abs().max()) for key in tensor_keys}
        tensor_comparisons.append({'episode_a':first,'episode_b':second,'max_absolute_differences':per_key,
                                   'all_input_tensors_equal':all(v==0 for v in per_key.values())})
    shared={name:[] for name in ('validation','test')}
    for keys in multiscale:
        if not any(split_of[key]=='train' for key in keys):continue
        for name in shared:
            shared[name].extend(key for key in keys if split_of[key]==name)
    cohort=json.loads((HERE/'config/case_manifest.json').read_text())['cases']
    cohort_pairs=[]
    for a,b in itertools.combinations(cohort,2):
        first,second=a['episode_id'],b['episode_id']
        if physical_key(episodes[first])!=physical_key(episodes[second]):continue
        cohort_pairs.append({'case_a':a['case_id'],'case_b':b['case_id'],
            'qualified_modes_a':[r['maneuver_type'] for r in rollouts[first] if r['admitted_as_training_label']],
            'qualified_modes_b':[r['maneuver_type'] for r in rollouts[second] if r['admitted_as_training_label']],
            'initial_solutions_a':[{k:v for k,v in d.items() if k!='reference'} for d in initial_solutions[first]],
            'initial_solutions_b':[{k:v for k,v in d.items() if k!='reference'} for d in initial_solutions[second]]})
    result={'trajectory_analysis_splits':['train','validation'],'test_usage':'metadata-only overlap/admission counts; no test rollout, threshold adjustment or model selection',
        'physical_matching_precision':'1e-6 for floating metadata; map, route, obstacle, vehicle, full initial state and timestamp matched; only peak scale/episode identity excluded',
        'episodes':len(episodes),'physical_groups':len(groups),'multiscale_physical_groups':len(multiscale),
        'cross_split_similar_scenes':{name:{'total_episodes':len(split['episodes'][name]),'episodes_with_matched_training_geometry_other_scale':len(set(keys)),'episode_ids':sorted(set(keys))} for name,keys in shared.items()},
        'admission_by_peak_scale_and_mode':conditions,
        'admission_by_dataset_peak_scale_and_mode':dataset_conditions,
        'accepted_initial_same_mode_scale_pairs':len(pair_rows),'identical_initial_context_pairs':identical_context_pairs,
        'identical_context_pairs_with_same_mode_xy_rms_over_1m':different_same_mode,
        'actual_official_input_tensor_checks':tensor_comparisons,'cohort_strict_pairs':cohort_pairs,
        'same_mode_pair_details':pair_rows,
        'interpretation_limits':['Episode grouping prevents ID leakage but not near-identical geometry across scale/splits.',
          'Different accepted expert trajectories demonstrate input ambiguity in the data, not that one trajectory cannot work under both scales.',
          'Missing qualified maneuvers imply feasibility unknown; admission and solver policy can bias the conditional labels.',
          'Historical relative agent motion can encode realized dynamics after execution, while identical initial inputs cannot reveal the hidden peak scale.']}
    (HERE/'reports').mkdir(exist_ok=True)
    (HERE/'reports/condition_identifiability.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({key:result[key] for key in ('physical_groups','multiscale_physical_groups','accepted_initial_same_mode_scale_pairs','identical_initial_context_pairs','identical_context_pairs_with_same_mode_xy_rms_over_1m','cross_split_similar_scenes')},indent=2))


if __name__=='__main__':main()
