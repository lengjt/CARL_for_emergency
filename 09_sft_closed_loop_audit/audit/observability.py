"""Frozen-model sensitivity probe for existing ego channels, without injecting any new condition."""
import json
import numpy as np
import torch
from . import HERE, ROOT
from flow_sft.index import read_index
from flow_sft.adapter import ExpertFlowDataset
from flow_sft.modeling import build_official_model, load_checkpoint_strict
from flow_sft.training import set_seed


def main():
    manifest=json.loads((HERE/'config/case_manifest.json').read_text())
    case=manifest['cases'][0]
    records=read_index(ROOT/'08_flow_planner_sft/manifests/accepted_samples.jsonl')
    record=next(r for r in records if r.episode_id==case['episode_id'] and r.solution_index==0)
    base=ExpertFlowDataset([record])[0].repeat(1).to('cuda')
    variants={'baseline':base.copy('cuda')}
    speed=base.copy('cuda');speed.ego_current[:,4]=15.;variants['existing_ego_vx_set_to_15']=speed
    history=base.copy('cuda');history.ego_past[:,:,4]=15.;history.ego_past[:,:,:2]*=2.;variants['existing_ego_history_modified']=history
    dynamics=base.copy('cuda');dynamics.ego_current[:,5]=2.;dynamics.ego_current[:,8]=.2;dynamics.ego_current[:,9]=.5
    variants['existing_ego_vy_steering_yaw_modified']=dynamics
    result=[]
    for name,checkpoint in manifest['checkpoints'].items():
        model,_=build_official_model('cuda');load_checkpoint_strict(model,ROOT/checkpoint['path']);model.eval()
        outputs={}
        for label,sample in variants.items():
            set_seed(12345)
            with torch.no_grad():outputs[label]=model(sample.copy('cuda'),mode='inference',use_cfg=True,cfg_weight=1.).cpu().numpy()
        result.append({'model':name,'with_ego_history':model.model_encoder.with_ego_history,
            'baseline_ego_vx_mps':float(base.ego_current[0,4]),
            'effective_encoder_arguments':['neighbors','static','lanes','lanes_speed_limit','lanes_has_speed_limit','routes'],
            'max_absolute_raw_output_changes':{label:float(np.abs(output-outputs['baseline']).max()) for label,output in outputs.items()},
            'raw_static_obstacle_history_max_time_variation':float((base.neighbor_past[0,0]-base.neighbor_past[0,0,-1:]).abs().max()),
            'scope':'raw 80-point model output only; nuPlan postprocessing and LQR still consume actual ego history/state. No parameters or model structure were changed.'})
    (HERE/'reports/ego_observability.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
