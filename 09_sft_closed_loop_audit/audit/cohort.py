"""Budgeted paired subprocess experiments; immutable per-run logs and resumability."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil
import yaml

from . import ROOT, HERE, RUN_ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--output-root",type=Path,default=RUN_ROOT)
    args=parser.parse_args()
    protocol=json.loads((HERE/"config/protocol.json").read_text())
    manifest=json.loads((HERE/"config/case_manifest.json").read_text())
    jobs=[(case,model,seed) for extra in (False,True) for case in manifest["cases"]
          for seed in case["seeds"] if (seed>0)==extra for model in ("official","sft_nodyn")]
    assert len(jobs)==protocol["model_rollout_budget"]
    args.output_root.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    environment=dict(os.environ, PYTHONPATH=str(HERE),OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
    def execute(job):
        case,model,seed=job
        directory=args.output_root/f"{case['case_id']}_{model}_seed{seed}"
        status_path=directory/"status.json"
        record={"case_id":case["case_id"],"model":model,"seed":seed,"directory":str(directory)}
        if time.monotonic()-start>protocol["budget_wall_seconds"]:
            return {**record,"state":"budget_not_started"}
        if status_path.exists():
            status=json.loads(status_path.read_text())
            if not status["completed"]:
                return {**record,"state":"previous_failure_preserved"}
            assert status["checkpoint"]["sha256"]==manifest["checkpoints"][model]["sha256"]
            actual_config=yaml.safe_load((directory/'config.yaml').read_text())
            frozen_config=yaml.safe_load((ROOT/case['config']).read_text())
            for key in ('scenario','simulation','ego_override','obstacle','road'):
                assert actual_config[key]==frozen_config[key]
            assert actual_config['planner']['seed']==seed
            record['reanalysis_protocol_sha256']=manifest['protocol_sha256']
            record["reused_completed_pilot"]=True
        else:
            directory.mkdir(parents=True,exist_ok=True)
            with (directory/"execution.log").open("w") as log:
                process=subprocess.run([sys.executable,"-u","-m","audit.run_case","--case",case["case_id"],
                                        "--model",model,"--seed",str(seed),"--output-root",str(args.output_root)],
                                       cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
            if process.returncode:
                return {**record,"state":"simulation_failed","returncode":process.returncode}
        if (directory/'full_metrics.json').exists() and not (directory/'full_metrics_prior.json').exists():
            shutil.copy2(directory/'full_metrics.json',directory/'full_metrics_prior.json')
        with (directory/"metrics.log").open("w") as log:
            process=subprocess.run([sys.executable,"-m","audit.metrics","--run-dir",str(directory),"--case",case["case_id"]],
                                   cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
        return {**record,"state":"completed" if process.returncode==0 else "metrics_failed","returncode":process.returncode}
    ledger=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Dispatch order is fixed: all seed-0 pairs precede additional seeds.
        for record in pool.map(execute,jobs):
            ledger.append(record)
            payload={"elapsed_seconds":time.monotonic()-start,"planned":len(jobs),"finished_records":len(ledger),"jobs":ledger}
            (args.output_root/"ledger.json").write_text(json.dumps(payload,indent=2)+"\n")
            print(json.dumps(record),flush=True)


if __name__=="__main__":main()
