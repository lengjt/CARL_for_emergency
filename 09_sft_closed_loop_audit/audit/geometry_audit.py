"""Check full-road geometry against the nuPlan public point API and old snapshots."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Point
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer

from . import HERE, ROOT
from .geometry import load_geometry
from .metrics import read_csv


def main():
    cases=json.loads((HERE/"config/case_manifest.json").read_text())["cases"]
    road=load_geometry(cases[0]["episode_path"])
    differences=[]
    checked=0
    c,s=np.cos(road.origin[2]),np.sin(road.origin[2])
    for x in np.linspace(-20,250,19):
        for y in np.linspace(-25,25,21):
            world=road.origin[:2]+[c*x-s*y,s*x+c*y]
            local=road.drivable.contains(Point(x,y))
            official=road.map_api.is_in_layer(Point2D(*world),SemanticMapLayer.DRIVABLE_AREA)
            checked+=1
            if local!=official:differences.append([x,y,local,official])
    result={"public_is_in_layer_comparison_points":checked,"mismatches":differences,"geometry":road.audit,
            "existing_rollout_geometry_audit":[]}
    for index in range(3):
        case=cases[index];geometry=load_geometry(case["episode_path"])
        path=ROOT/f"08_flow_planner_sft/runs/sft_nodyn_v1/closed_loop/case_{index}_sft_nodyn/obstacle/ego_states.csv"
        rows=read_csv(path)
        poses=geometry.local_poses(np.array([[r['rear_axle_x_m'],r['rear_axle_y_m'],r['heading_rad']] for r in rows]))
        checks=[geometry.check(p) for p in poses]
        newly_checked=[i for i,r in enumerate(rows) if not r['three_lane_check_active']]
        result['existing_rollout_geometry_audit'].append({"case_id":case['case_id'],
            "after_old_check_disabled_samples":len(newly_checked),
            "old_finite_corridor_departures_after_disabled":sum(checks[i]['old_corridor_departure'] for i in newly_checked),
            "extended_corridor_departures_after_disabled":sum(checks[i]['corridor_departure'] for i in newly_checked),
            "map_drivable_departures_full":sum(r['drivable_departure'] for r in checks)})
    assert not differences
    (HERE/"reports").mkdir(exist_ok=True)
    (HERE/"reports/geometry_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
