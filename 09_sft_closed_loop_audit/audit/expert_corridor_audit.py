"""Explain evaluation-policy differences using the exact archived expert corridor construction."""
import json
from pathlib import Path
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union
from shapely.prepared import prep
from . import HERE,ROOT,RUN_ROOT
from .geometry import load_geometry,body_polygon
from .metrics import read_csv
from nuplan.common.maps.maps_datatypes import SemanticMapLayer


def main():
    cases=json.loads((HERE/'config/case_manifest.json').read_text())['cases']
    experts=json.loads((HERE/'reports/expert_references.json').read_text())
    results=[]
    for index in (0,7):
        case=cases[index];road=load_geometry(case['episode_path'])
        objects=[]
        for key in road.episode['scenario']['route_roadblock_ids']:
            obj=road.map_api.get_map_object(key,SemanticMapLayer.ROADBLOCK)
            if obj is None:obj=road.map_api.get_map_object(key,SemanticMapLayer.ROADBLOCK_CONNECTOR)
            if obj is not None:objects.append(obj.polygon)
        downstream_start=road.old_corridor.bounds[2]-15.
        full=road.local_polygon(unary_union(objects))
        polygon=unary_union([road.old_corridor,full.intersection(box(downstream_start,-100,1000,100))])
        prepared=prep(polygon.buffer(1e-6))
        for model in ('official','sft_nodyn'):
            source=RUN_ROOT/f"{case['case_id']}_{model}_seed0/obstacle/ego_states.csv"
            rows=read_csv(source);poses=road.local_poses(np.array([[r['rear_axle_x_m'],r['rear_axle_y_m'],r['heading_rad']] for r in rows]))
            flags=[not prepared.covers(body_polygon(p)) for p in poses]
            results.append({'case_id':case['case_id'],'model':model,'first_archived_expert_corridor_departure_s':next((r['time_s'] for r,f in zip(rows,flags) if f),None),
                            'departure_control_samples':sum(flags)})
        for expert in experts:
            if expert['case_id']!=case['case_id']:continue
            source=Path(expert['expert_provenance']['source']);rows=read_csv(source/'ego_states.csv')
            poses=road.local_poses(np.array([[r['rear_axle_x_m'],r['rear_axle_y_m'],r['heading_rad']] for r in rows]))
            flags=[not prepared.covers(body_polygon(p)) for p in poses]
            results.append({'case_id':case['case_id'],'model':expert['model'],'archived_expert_corridor_departure_samples':sum(flags),
                'selected_successor_corridor_departure':expert['actual']['corridor_departure'],
                'map_drivable_departure':expert['actual']['drivable_departure'],
                'max_abs_actual_vy':expert['actual']['max_abs_lateral_velocity_mps'],
                'note':'Archived expert admission starts allowing the full route roadblock 15m before the three-lane strip ends. The new selected corridor uses seed-lane successors/intersections. These are different policies, not a coordinate or dynamics change.'})
    (HERE/'reports/expert_corridor_policy.json').write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
