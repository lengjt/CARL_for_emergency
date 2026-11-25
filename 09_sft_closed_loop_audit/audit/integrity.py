"""Verify all protected baselines and shared tracking/execution sources remain unchanged."""
import hashlib
import json
import subprocess
from . import HERE,ROOT
from flow_sft.index import sha256,validate_frozen_selection


def main():
    baseline=json.loads((ROOT/'08_flow_planner_sft/reports/sft_nodyn_v1.json').read_text())
    manifest=json.loads((HERE/'config/case_manifest.json').read_text())
    checks={'frozen_expert_manifests':validate_frozen_selection()['passed']}
    files={}
    for model,record in manifest['checkpoints'].items():
        actual=sha256(ROOT/record['path']);files[record['path']]=actual;checks[model+'_checkpoint']=actual==record['sha256']
    for key,value in baseline['exported_weights'].items():
        actual=sha256(ROOT/value['path']);files[value['path']]=actual;checks['baseline_export_'+key]=actual==value['sha256']
    actual=sha256(ROOT/baseline['checkpoint']);files[baseline['checkpoint']]=actual
    checks['baseline_recoverable_checkpoint']=actual==baseline['checkpoint_sha256']
    for path in ('05_nuplan_ocd_comparison/ocd_motion_model.py','02_extreme_avoidance/extreme_avoidance/backend.py',
                 '02_extreme_avoidance/configs/vehicle.json','04_nuplan_static_obstacle/run_experiment.py',
                 '04_nuplan_static_obstacle/run_three_lane_flow_ocd.py'):
        original=subprocess.check_output(['git','show','8e75780:'+path],cwd=ROOT)
        expected=hashlib.sha256(original).hexdigest();actual=sha256(ROOT/path)
        files[path]=actual;checks[path]=expected==actual
    upstream={}
    for name in ('Flow-Planner','nuplan-devkit'):
        path=ROOT/'01_flow_planner/upstream'/name
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()
        clean=subprocess.run(['git','diff','--quiet','HEAD','--'],cwd=path).returncode==0
        upstream[name]={'revision':revision,'tracked_source_clean':clean}
        checks[name+'_unchanged']=clean
    assert all(checks.values()),checks
    (HERE/'reports/integrity.json').write_text(json.dumps({'passed':True,'checks':checks,'file_sha256':files,'upstream':upstream},indent=2,sort_keys=True)+'\n')
    print('Protected baseline and shared execution source checks passed')


if __name__=='__main__':main()
