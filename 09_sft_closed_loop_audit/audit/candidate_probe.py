"""Offline-only multi-candidate probe; never changes the frozen rollout selection rule."""
import json
from pathlib import Path
import numpy as np
import torch
from . import HERE, ROOT
from .geometry import load_geometry
from .metrics import trajectory_kinematics
from flow_sft.index import read_index
from flow_sft.adapter import ExpertFlowDataset
from flow_sft.modeling import build_official_model, load_checkpoint_strict
from flow_sft.training import set_seed


def main():
    manifest=json.loads((HERE/'config/case_manifest.json').read_text())
    records=read_index(ROOT/'08_flow_planner_sft/manifests/accepted_samples.jsonl')
    cases=[c for c in manifest['cases'] if c['diagnostic_extra_seeds']]
    result=[]
    for name,checkpoint in manifest['checkpoints'].items():
        model,_=build_official_model('cuda');load_checkpoint_strict(model,ROOT/checkpoint['path']);model.eval()
        for case in cases:
            road=load_geometry(case['episode_path']);timestamp=road.episode['initial_ego_state']['timestamp_us']
            chosen=None
            for record in records:
                if record.episode_id!=case['episode_id']:continue
                z=np.load(Path(record.rollout_dir)/'reference_solutions.npz')
                if int(z['query_timestamp_us'][record.solution_index])==timestamp:
                    chosen=record;break
            if chosen is None:
                result.append({'case_id':case['case_id'],'model':name,'state':'no accepted initial context'});continue
            sample=ExpertFlowDataset([chosen])[0].repeat(16).to('cuda')
            set_seed(3402)
            with torch.no_grad():pred=model(sample,mode='inference',use_cfg=True,cfg_weight=1.).cpu().numpy()[:,0]
            candidates=[]
            for candidate in pred:
                local=np.concatenate([np.zeros((1,3)),np.c_[candidate[:,:2],np.arctan2(candidate[:,3],candidate[:,2])]],axis=0)
                checks=[road.check(p,margins=False) for p in local]
                velocity,curvature,lat=trajectory_kinematics(local,np.arange(81)*.1)
                candidates.append({'collision':any(x['collision'] for x in checks),'drivable_departure':any(x['drivable_departure'] for x in checks),
                    'corridor_departure':any(x['corridor_departure'] for x in checks),
                    'first_segment_speed_mps':float(np.linalg.norm(local[1,:2])/.1),
                    'max_kinematic_lateral_accel_mps2':float(np.abs(lat).max()),
                    'first_1s_max_kinematic_lateral_accel_mps2':float(np.abs(lat[:11]).max()),
                    'min_body_clearance_m':min(x['clearance_m'] for x in checks)})
            result.append({'case_id':case['case_id'],'model':name,'sampling_seed':3402,'candidate_count':16,
                           'geometrically_clear_candidates':sum(not(c['collision'] or c['drivable_departure'] or c['corridor_departure']) for c in candidates),
                           'candidates':candidates,'note':'Offline probe only; geometry and kinematic acceleration are not a proof of dynamic feasibility. No reranking or controller change was executed.'})
    (HERE/'reports/candidate_probe.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k!='candidates'} for r in result],indent=2))


if __name__=='__main__':main()
