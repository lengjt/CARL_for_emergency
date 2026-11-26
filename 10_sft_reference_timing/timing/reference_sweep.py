"""Supplementary event-local reference sampling audit; primary protocol stays frozen."""
import numpy as np
from . import HERE, read_json, write_json
from .analyze import load
from audit.geometry import load_geometry
from audit.metrics import first_time


def interpolate(poses, source, query):
    return np.stack([np.interp(query, source, poses[:, j] if j < 2 else np.unwrap(poses[:, 2]))
                     for j in range(3)], axis=-1)


def main():
    manifest = read_json(HERE / 'config/manifest.json')
    result = read_json(HERE / 'reports/paired_results.json')
    output = []
    for pair in result['pairs']:
        events = pair['outcomes']['timed']['first_events_s']
        danger = [events[k] for k in ('collision', 'drivable_departure', 'corridor_departure') if events[k] is not None]
        if not danger:
            continue
        case = next(c for c in manifest['cases'] if c['case_id'] == pair['case_id'])
        road = load_geometry(case['episode_path'])
        from pathlib import Path
        directory = Path(pair['paths']['timed'])
        run = load(directory)
        aligned = run['aligned']['planning_and_actual']
        times = np.asarray([q['actual']['time_s'] for q in aligned])
        index = max(0, int(np.searchsorted(times, min(danger))) - 1)
        reference = np.load(directory / 'obstacle/reference_trajectories_global.npz')['trajectories'][index]
        poses = road.local_poses(reference[:, 1:4])
        tt = (reference[:, 0] - reference[0, 0]) * 1e-6
        dense_t = np.arange(0., 1.0001, .005)
        checks = [road.check(p, margins=False) for p in interpolate(poses, tt, dense_t)]
        # Check the underlying original spatial XY-heading curve up to the
        # retimed first-second arc progress, at <=1 cm arc spacing. This
        # distinguishes a pre-existing unsafe path from output-grid shortcuts.
        raw = run['raw'][index].astype(float)
        relative = np.r_[np.zeros((1, 3)), np.c_[raw[:, :2], np.arctan2(raw[:, 3], raw[:, 2])]]
        query = run['queries'][index]['query_pose']
        c, s = np.cos(query[2]), np.sin(query[2])
        global_raw = relative.copy()
        global_raw[:, :2] = relative[:, :2] @ np.array([[c, s], [-s, c]]) + query[:2]
        global_raw[:, 2] = relative[:, 2] + query[2]
        local_raw = road.local_poses(global_raw)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(relative[:, :2], axis=0), axis=1))]
        # Same public retimer, same state; no expert or future realized state.
        from .retime import retime_poses
        parameters = read_json(HERE / 'config/protocol.json')['algorithm']
        current = run['ego'][index]
        retimed, _ = retime_poses(relative[1:], current['rear_axle_vx_mps'], current['rear_axle_vy_mps'], parameters)
        prefix_arc = min(arc[-1], np.linalg.norm(np.diff(np.r_[np.zeros((1, 2)), retimed[:10, :2]], axis=0), axis=1).sum())
        sample_arc = np.linspace(0., prefix_arc, max(2, int(np.ceil(prefix_arc / .01)) + 1))
        # Monotone original arc; duplicate coordinates carry no distance.
        keep = np.r_[True, np.diff(arc) > 1e-8]
        raw_spatial = [road.check(p, margins=False) for p in interpolate(local_raw[keep], arc[keep], sample_arc)]
        output.append({'case_id': pair['case_id'], 'seed': pair['seed'], 'actual_first_danger_s': min(danger),
                       'preceding_query_s': float(times[index]), 'supplementary_reference_sampling_s': .005,
                       'next_1s_first_collision_offset_s': first_time(dense_t, [c['collision'] for c in checks]),
                       'next_1s_first_corridor_offset_s': first_time(dense_t, [c['corridor_departure'] for c in checks]),
                       'next_1s_min_clearance_m': min(c['clearance_m'] for c in checks),
                       'original_spatial_curve_prefix_collision': any(c['collision'] for c in raw_spatial),
                       'original_spatial_curve_prefix_corridor_departure': any(c['corridor_departure'] for c in raw_spatial),
                       'original_spatial_curve_prefix_min_clearance_m': min(c['clearance_m'] for c in raw_spatial),
                       'original_spatial_curve_arc_step_at_most_m': .01,
                       'official_0p1s_reference_row': aligned[index]['reference']})
    write_json(HERE / 'reports/event_reference_sweep.json', {
        'scope': 'Supplementary dense event diagnostic only; unchanged primary evaluation protocol. Same emitted reference at 0.005 s over the next second, immediately before first actual danger; original underlying spatial curve at <=1 cm arc spacing. No thresholds, controller, parameters or rollouts changed.',
        'rows': output})
    for row in output:
        print({k: v for k, v in row.items() if k != 'official_0p1s_reference_row'})


if __name__ == '__main__':
    main()
