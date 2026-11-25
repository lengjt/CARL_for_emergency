"""Export inspectable, time-aligned event windows and planner/controller provenance."""
import json
import numpy as np
from . import HERE,ROOT,RUN_ROOT


def main():
    result=[]
    for case in ('case_00','case_07'):
        for model in ('official','sft_nodyn'):
            directory=RUN_ROOT/f'{case}_{model}_seed0'
            full=json.loads((directory/'full_metrics.json').read_text())
            data=json.loads((directory/'aligned_diagnostics.json').read_text())
            profiles=json.loads((directory/'lqr_profiles.json').read_text())
            frames=data['planning_and_actual']
            event=full['first_events_s']['corridor_departure']
            if event is None:event=full['first_events_s']['collision']
            if event is None:event=full['first_events_s']['lateral_speed_gt_1mps']
            targets=sorted(set([0,.2,1.,1.6,1.9,2.2,2.8,3.1]+([max(0,event-1),event,min(14.8,event+1)] if event is not None else [])))
            window=[]
            for target in targets:
                index=min(range(len(frames)-1),key=lambda i:abs(frames[i]['actual']['time_s']-target))
                actual=frames[index]['actual'];ref=frames[index]['reference'];command=data['ocd'][index]
                command_time=(command['timestamp_us']-frames[0]['actual']['timestamp_us'])*1e-6-command['control_period_s']
                assert abs(command_time-actual['time_s'])<1e-6
                window.append({'time_s':actual['time_s'],'actual_vx_mps':actual['rear_axle_vx_mps'],
                    'actual_vy_mps':actual['rear_axle_vy_mps'],'actual_yaw_rate_radps':actual['yaw_rate_radps'],
                    'actual_steering_rad':actual['tire_steering_angle_rad'],'actual_road_margin_m':actual['drivable_margin_m'],
                    'actual_corridor_margin_m':actual['corridor_margin_m'],
                    'reference_first_segment_speed_mps':ref['first_segment_speed_mps'],
                    'reference_near_1s_max_curvature':ref['near_1s_max_abs_curvature_radpm'],
                    'reference_near_1s_max_kinematic_lateral_accel':ref['near_1s_max_abs_kinematic_lateral_accel_mps2'],
                    'reference_first_collision_offset_s':ref['first_collision_offset_s'],
                    'reference_mode':ref['mode'],'aligned_replan_rms_m':ref['aligned_replan_rms_m'],
                    'lqr_target_velocity_mps':profiles[index]['target_velocity_mps'],
                    'lqr_acceleration_request_mps2':command['lqr_acceleration_command_mps2'],
                    'lqr_steering_rate_request_radps':command['lqr_steering_rate_command_radps'],
                    'command_issued_at_s':command_time,'response_observed_at_s':command_time+command['control_period_s'],
                    'next_actual_steering_rad':command['steering_actual_rad'],
                    'clipped_force_request_N':command['force_request_clipped_N'],'executed_force_N':command['force_executed_N']})
            result.append({'case_id':case,'model':model,'first_events_s':full['first_events_s'],'event_window':window,
                'mode_switch_count':full['reference']['mode_switch_count'],'reference_collision_plan_count':full['reference']['collision_plan_count'],
                'actuators':full['actuators'],'source_directory':str(directory)})
    (HERE/'reports/failure_event_windows.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps([{k:v for k,v in row.items() if k not in ('event_window','source_directory')} for row in result],indent=2))


if __name__=='__main__':main()
