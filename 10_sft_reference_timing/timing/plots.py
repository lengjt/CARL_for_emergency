"""Static scientific figures; use full-rollout geometry with collision-censored states."""
import numpy as np
import matplotlib.pyplot as plt
from . import HERE, RUNS, CONTROLS, read_json
from .analyze import load, first_hazard
from audit.geometry import load_geometry


COLORS = {'original': '#c35635', 'timed': '#1a76aa'}


def main():
    result = read_json(HERE / 'reports/paired_results.json')
    manifest = read_json(HERE / 'config/manifest.json')
    for case in manifest['cases']:
        fig, axes = plt.subplots(6, 3, figsize=(15, 15), sharex='col')
        case_pairs = [p for p in result['pairs'] if p['case_id'] == case['case_id']]
        for column, pair in enumerate(case_pairs):
            for arm in COLORS:
                run = load(CONTROLS / f"{case['case_id']}_sft_nodyn_seed{pair['seed']}" if arm == 'original'
                           else RUNS / f"{case['case_id']}_timed_seed{pair['seed']}")
                color = COLORS[arm]
                collision = first_hazard(run['metric'], ('collision',))
                time = np.asarray([r['time_s'] for r in run['ego']])
                mask = time < collision
                references = [r['reference'] for r in run['aligned']['planning_and_actual']]
                command_t = np.asarray([r['command_time_s'] for r in run['aligned']['actuators']])
                command_mask = command_t < collision
                axes[0, column].plot(time[mask], np.asarray([r['rear_axle_vx_mps'] for r in run['ego']])[mask], color=color, label=arm + ' actual vx')
                axes[0, column].plot(time[mask], np.asarray([r['first_segment_speed_mps'] for r in references])[mask], color=color, ls=':', alpha=.7, label=arm + ' first ref')
                axes[1, column].plot(command_t[command_mask], np.asarray([r['target_velocity_mps'] for r in run['lqr']])[command_mask]
                                     - np.asarray([r['rear_axle_vx_mps'] for r in run['ego'][:-1]])[command_mask], color=color, label=arm)
                acceleration = np.asarray([r['acceleration_mps2'] for r in run['controls']])
                axes[2, column].plot(command_t[command_mask], acceleration[command_mask], color=color)
                clipped = np.asarray([r['force_clipped'] for r in run['aligned']['actuators']]) & command_mask
                axes[2, column].scatter(command_t[clipped], acceleration[clipped], color=color, marker='x', s=14)
                axes[3, column].plot(time[mask], np.asarray([r['rear_axle_vy_mps'] for r in run['ego']])[mask], color=color)
                axes[4, column].plot(time[mask], np.asarray([r['yaw_rate_radps'] for r in run['ego']])[mask], color=color)
                error = np.asarray([r['tracking_next_position_error_m'] for r in references[:-1]])
                response_mask = time[1:] < collision
                axes[5, column].plot(time[1:][response_mask], error[response_mask], color=color)
                hazard = first_hazard(run['metric'])
                if hazard <= time[-1]:
                    for ax in axes[:, column]:
                        ax.axvline(hazard, color=color, ls='--', lw=.8, alpha=.7)
                if collision <= time[-1]:
                    for ax in axes[:, column]:
                        ax.axvline(collision, color=color, ls='-.', lw=.9)
            axes[0, column].set_title(f"seed {pair['seed']}: {pair['outcomes']['original']['actual']['completion']} → {pair['outcomes']['timed']['actual']['completion']}", fontsize=9)
            axes[-1, column].set_xlabel('Elapsed time (s)')
        labels = ['vx / first reference (m/s)', 'LQR target - vx (m/s)', 'Acceleration request (m/s²)\nx = force clipping', 'Lateral velocity (m/s)', 'Yaw rate (rad/s)', 'Next-state position error (m)']
        for i, label in enumerate(labels):
            axes[i, 0].set_ylabel(label)
        for ax in axes.flat:
            ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=7, ncol=2)
        fig.suptitle(case['case_id'] + ': frozen timing v1; dashed = first danger; dash-dot = collision; states censored at collision', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .98))
        fig.savefig(HERE / 'reports' / f"{case['case_id']}_mechanisms.png", dpi=140)
        plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(14, 15))
    progress_fig, progress_axes = plt.subplots(4, 3, figsize=(14, 11), sharex=True)
    for row, case in enumerate(manifest['cases']):
        road = load_geometry(case['episode_path'])
        for seed in range(3):
            ax = axes[row, seed]
            # Show the actual local route policy rather than a finite old strip.
            for polygon in getattr(road.corridor, 'geoms', [road.corridor]):
                x, y = polygon.exterior.xy
                ax.fill(x, y, color='#e8e8e8', zorder=0)
            x, y = road.obstacle.exterior.xy
            ax.fill(x, y, color='black', alpha=.6)
            for arm in COLORS:
                run = load(CONTROLS / f"{case['case_id']}_sft_nodyn_seed{seed}" if arm == 'original'
                           else RUNS / f"{case['case_id']}_timed_seed{seed}")
                poses = road.local_poses(np.asarray([[r['rear_axle_x_m'], r['rear_axle_y_m'], r['heading_rad']] for r in run['ego']]))
                times = np.asarray([r['time_s'] for r in run['ego']])
                collision = first_hazard(run['metric'], ('collision',))
                mask = times < collision
                ax.plot(poses[mask, 0], poses[mask, 1], color=COLORS[arm], label=arm)
                # Full geometry retained for audit, but shown dotted after first collision.
                if not mask.all():
                    ax.plot(poses[~mask, 0], poses[~mask, 1], color=COLORS[arm], ls=':', alpha=.4)
                progress_axes[row, seed].plot(times[mask], poses[mask, 0], color=COLORS[arm], label=arm)
                progress_axes[row, seed].axhline(road.obstacle_pose[0], color='black', ls=':', lw=.8)
            ax.set_title(f"{case['case_id']} seed {seed}")
            ax.set_xlim(-5, 180)
            ax.set_ylim(-20, 20)
            ax.set_xlabel('Initial-frame forward x (m)')
            ax.set_ylabel('Initial-frame left y (m)')
            ax.grid(alpha=.2)
            progress_axes[row, seed].set_title(f"{case['case_id']} seed {seed}")
            progress_axes[row, seed].grid(alpha=.2)
            progress_axes[row, seed].set_ylabel('Forward progress (m)')
    axes[0, 0].legend()
    progress_axes[0, 0].legend()
    for ax in progress_axes[-1]:
        ax.set_xlabel('Elapsed time (s)')
    fig.suptitle('All 12 pairs: actual rear-axle paths; dotted continuation after collision is geometry only')
    fig.tight_layout(rect=(0, 0, 1, .98))
    fig.savefig(HERE / 'reports/paired_paths.png', dpi=140)
    progress_fig.tight_layout()
    progress_fig.savefig(HERE / 'reports/paired_progress.png', dpi=140)
    plt.close('all')


if __name__ == '__main__':
    main()
