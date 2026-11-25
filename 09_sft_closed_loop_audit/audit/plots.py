"""Standalone scientific figures for full trajectories and aligned failure events."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as Patch

from . import HERE,ROOT,RUN_ROOT
from .geometry import load_geometry,body_polygon
from .metrics import read_csv


def polygons(geometry):
    if geometry.geom_type=='Polygon':return [geometry]
    return list(geometry.geoms)


def draw(axes,geometry,**kwargs):
    for p in polygons(geometry):
        if p.geom_type!='Polygon':continue
        axes.add_patch(Patch(np.array(p.exterior.coords),closed=True,**kwargs))
        for ring in p.interiors:axes.add_patch(Patch(np.array(ring.coords),closed=True,facecolor='white',edgecolor='none'))


def plot_case(case,experts):
    road=load_geometry(case['episode_path'])
    fig,ax=plt.subplots(figsize=(11,5))
    draw(ax,road.drivable,facecolor='#eeeeee',edgecolor='#bbbbbb',linewidth=.4)
    draw(ax,road.corridor,facecolor='#e2efff',edgecolor='#87aacc',linewidth=.6,alpha=.8)
    draw(ax,road.old_corridor,facecolor='none',edgecolor='#555555',linewidth=.8,linestyle='--')
    draw(ax,road.obstacle,facecolor='#c93535',edgecolor='black')
    for model,color in [('official','#cc8c2a'),('sft_nodyn','#167855')]:
        directory=RUN_ROOT/f"{case['case_id']}_{model}_seed0"
        rows=read_csv(directory/'obstacle/ego_states.csv')
        pose=road.local_poses(np.array([[r['rear_axle_x_m'],r['rear_axle_y_m'],r['heading_rad']] for r in rows]))
        ax.plot(pose[:,0],pose[:,1],color=color,label=model,lw=1.8)
        for p in pose[::15]:draw(ax,body_polygon(p),facecolor='none',edgecolor=color,linewidth=.6,alpha=.7)
    for expert in experts:
        if expert['case_id']!=case['case_id']:continue
        source=Path(expert['expert_provenance']['source']);rows=read_csv(source/'ego_states.csv')
        pose=road.local_poses(np.array([[r['rear_axle_x_m'],r['rear_axle_y_m'],r['heading_rad']] for r in rows]))
        ax.plot(pose[:,0],pose[:,1],ls='--',lw=1,label=expert['model'])
    ax.set(xlim=(-10,200),ylim=(-35,40),xlabel='Initial rear-axle frame x [m]',ylabel='y [m]',
           title=f"{case['case_id']}: full rollout; map road (gray), connected corridor (blue)")
    ax.set_aspect('equal',adjustable='box');ax.legend(fontsize=8,ncol=2);fig.tight_layout()
    fig.savefig(HERE/f"reports/{case['case_id']}_full_trajectories.png",dpi=160);plt.close(fig)

    directory=RUN_ROOT/f"{case['case_id']}_sft_nodyn_seed0"
    diagnostics=json.loads((directory/'aligned_diagnostics.json').read_text())
    rows=diagnostics['planning_and_actual'];a=[r['actual'] for r in rows];r=[row['reference'] for row in rows]
    t=np.array([row['time_s'] for row in a]);t0=a[0]['timestamp_us']
    ocd=diagnostics['ocd'];ot=np.array([(row['timestamp_us']-t0)*1e-6 for row in ocd])
    command_t=ot-np.array([row['control_period_s'] for row in ocd])
    profiles=json.loads((directory/'lqr_profiles.json').read_text());lt=np.array([(row['timestamp_us']-t0)*1e-6 for row in profiles])
    metrics=json.loads((directory/'full_metrics.json').read_text());event=metrics['first_events_s']['corridor_departure']
    fig,axes=plt.subplots(4,2,figsize=(12,11),sharex=True)
    axes=axes.ravel()
    axes[0].plot(t,[row['rear_axle_vx_mps'] for row in a],label='actual vx')
    axes[0].plot(t,[row['first_segment_speed_mps'] for row in r],label='reference first segment',alpha=.6)
    axes[0].plot(lt,[row['target_velocity_mps'] for row in profiles],label='LQR lookahead target',alpha=.7)
    axes[0].set_ylabel('Speed [m/s]');axes[0].legend(fontsize=7)
    axes[1].plot(command_t,[row['lqr_acceleration_command_mps2'] for row in ocd],label='LQR accel request')
    axes[1].set_ylabel('Accel [m/s²]');axes[1].legend(fontsize=7)
    axes[2].plot(t,[row['rear_axle_vy_mps'] for row in a],label='actual vy')
    axes[2].plot(t,[row['yaw_rate_radps'] for row in a],label='actual yaw rate')
    axes[2].set_ylabel('vy [m/s], yaw rate [rad/s]');axes[2].legend(fontsize=7)
    axes[3].plot(command_t,[row['steering_request_rad'] for row in ocd],label='clipped request')
    axes[3].plot(ot,[row['steering_actual_rad'] for row in ocd],label='actual steering')
    axes[3].axhline(.3,color='gray',ls=':');axes[3].axhline(-.3,color='gray',ls=':')
    axes[3].set_ylabel('Steering [rad]');axes[3].legend(fontsize=7)
    axes[4].plot(command_t,np.array([row['force_request_raw_N'] for row in ocd])/1000,label='raw force request')
    axes[4].plot(ot,np.array([row['force_executed_N'] for row in ocd])/1000,label='executed force')
    axes[4].axhline(4,color='gray',ls=':');axes[4].axhline(-10,color='gray',ls=':')
    axes[4].set_ylabel('Force [kN]');axes[4].legend(fontsize=7)
    axes[5].plot(t[1:],[row.get('tracking_next_position_error_m',np.nan) for row in r[:-1]],label='next-state position error')
    axes[5].plot(t[1:],[abs(row.get('tracking_next_heading_error_rad',np.nan)) for row in r[:-1]],label='heading error [rad]')
    axes[5].set_ylabel('Error [m, rad]');axes[5].legend(fontsize=7)
    axes[6].plot(t,[row['near_1s_max_abs_kinematic_lateral_accel_mps2'] for row in r],label='near 1s max |v² curvature|')
    axes[6].plot(t,[row['aligned_replan_rms_m'] or 0 for row in r],label='3s aligned replan RMS [m]')
    axes[6].set_ylabel('Reference demand / jump');axes[6].legend(fontsize=7)
    axes[7].plot(t,[row['drivable_margin_m'] for row in a],label='map road margin')
    axes[7].plot(t,[row['corridor_margin_m'] for row in a],label='connected corridor margin')
    axes[7].axhline(0,color='gray',ls=':');axes[7].set_ylabel('Body margin [m]');axes[7].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
        if event is not None:ax.axvline(event,color='#bb3333',ls='--',lw=.8)
        ax.set_xlim(0,6 if case['case_id']=='case_00' else 14.8)
    axes[-1].set_xlabel('Elapsed time [s]');axes[-2].set_xlabel('Elapsed time [s]')
    fig.suptitle(f"{case['case_id']} SFT-NoDyn seed 0: aligned timing; red = first corridor departure",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(HERE/f"reports/{case['case_id']}_aligned_states.png",dpi=160);plt.close(fig)


def main():
    cases=json.loads((HERE/'config/case_manifest.json').read_text())['cases']
    experts=json.loads((HERE/'reports/expert_references.json').read_text())
    for index in (0,7):plot_case(cases[index],experts)
    results=json.loads((HERE/'reports/cohort_results.json').read_text())
    fig,ax=plt.subplots(figsize=(10,4))
    colors={'incomplete':'#bb5555','safe_stop':'#67a5cd','completed_pass':'#5aab78'}
    for i,case in enumerate(results['per_case']):
        for offset,model in [(-.18,'official'),(.18,'sft_nodyn')]:
            row=next(r for r in case['models'][model]['seed_results'] if r['seed']==0)
            ax.bar(i+offset,1,width=.32,color=colors[row['completion']])
            text='C' if row['collision'] else ('R' if row['map_drivable_departure'] else ('L' if row['connected_corridor_departure'] else ''))
            ax.text(i+offset,.5,text,ha='center',va='center',color='white',fontsize=9)
    ax.set(xticks=range(12),xticklabels=[f'{i:02d}' for i in range(12)],yticks=[],xlabel='Predeclared validation case',
           title='Seed 0 paired outcomes: official (left), SFT (right); C collision, R map road, L corridor')
    from matplotlib.patches import Patch as LegendPatch
    ax.legend(handles=[LegendPatch(color=color,label=name) for name,color in colors.items()],loc='upper center',ncol=3)
    fig.tight_layout();fig.savefig(HERE/'reports/cohort_seed0.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
