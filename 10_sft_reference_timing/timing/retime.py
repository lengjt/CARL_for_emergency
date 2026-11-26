"""Deterministic arc-progress intervention; no map, obstacles, noise or hidden parameters."""
import time
import numpy as np


def wrap(value):
    return np.arctan2(np.sin(value), np.cos(value))


def retime_poses(future, vx, vy, parameters, enabled=True):
    """Return 80 local future XY-heading poses and auditable non-safety diagnostics.

    Original knots include the current rear axle (0,0,0). Velocity correction
    is indexed by the original time schedule, not a new optimal-speed planner.
    After the fade its *requested arc speed* matches the original schedule;
    positions retain the accumulated phase offset, and may run out of path.
    """
    start = time.perf_counter()
    original = np.asarray(future, dtype=np.float64)
    if original.shape != (parameters['future_poses'], 3):
        raise ValueError(f'Expected 80 future poses, got {original.shape}')
    if not np.isfinite(original).all() or not np.isfinite([vx, vy]).all():
        raise ValueError('Nonfinite reference/state: fail explicitly, no fabricated fallback')
    dt = parameters['dt_seconds']
    poses = np.concatenate([np.zeros((1, 3)), original])
    edges = np.diff(poses[:, :2], axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    eps = parameters['point_epsilon_m']
    moving = np.flatnonzero(lengths > eps)
    diagnostic = {'enabled': enabled, 'bypass_reason': None,
                  'duplicate_edge_count': int((lengths <= eps).sum()),
                  'original_first_speed_mps': float(lengths[0] / dt),
                  'negative_speed_clamped_intervals': 0, 'endpoint_hold_intervals': 0,
                  'vx_mps': float(vx), 'vy_mps': float(vy),
                  'original_path_length_m': float(arc[-1])}
    new_arc = arc.copy()
    result = original.copy()
    if not enabled:
        diagnostic['bypass_reason'] = 'disabled'
    elif not len(moving):
        diagnostic['bypass_reason'] = 'stationary_path_no_distance_to_retime'
    elif vx < parameters['negative_vx_bypass_mps']:
        diagnostic['bypass_reason'] = 'negative_longitudinal_velocity'
    elif abs(np.arctan2(vy, max(vx, 0.))) > parameters['large_sideslip_bypass_rad']:
        diagnostic['bypass_reason'] = 'large_sideslip'
    else:
        tangent = edges[moving[0]] / lengths[moving[0]]
        tangent_angle = np.arctan2(tangent[1], tangent[0])
        diagnostic['initial_tangent_angle_rad'] = float(tangent_angle)
        if abs(tangent_angle) > parameters['path_tangent_bypass_rad']:
            diagnostic['bypass_reason'] = 'path_not_forward_aligned'
        else:
            measured_progress_speed = max(0., float(np.dot([vx, vy], tangent)))
            diagnostic['measured_path_projection_mps'] = measured_progress_speed
            # First interval exactly matches measured projection (unless path exhausted).
            mid = (np.arange(len(lengths)) + .5) * dt
            phase = np.clip((mid - dt / 2) / (parameters['blend_seconds'] - dt / 2), 0., 1.)
            weight = .5 * (1 + np.cos(np.pi * phase))
            desired_speed = lengths / dt + (measured_progress_speed - lengths[0] / dt) * weight
            diagnostic['negative_speed_clamped_intervals'] = int((desired_speed < 0).sum())
            desired_speed = np.maximum(0., desired_speed)
            new_arc = np.minimum(np.r_[0., np.cumsum(desired_speed) * dt], arc[-1])
            diagnostic['endpoint_hold_intervals'] = int(((new_arc[:-1] >= arc[-1] - eps) &
                                                          (new_arc[1:] >= arc[-1] - eps)).sum())
            # searchsorted skips zero-distance knots; no averaging of maneuver paths.
            right = np.clip(np.searchsorted(arc, new_arc[1:], side='right'), 1, len(arc) - 1)
            left = right - 1
            denominators = arc[right] - arc[left]
            fraction = np.divide(new_arc[1:] - arc[left], denominators,
                                 out=np.zeros(len(original)), where=denominators > eps)
            unwrapped = np.unwrap(poses[:, 2])
            result[:, :2] = poses[left, :2] + fraction[:, None] * (poses[right, :2] - poses[left, :2])
            result[:, 2] = wrap(unwrapped[left] + fraction * (unwrapped[right] - unwrapped[left]))
            # Preserve the true current knot even if the network began with duplicates.
            result[new_arc[1:] <= eps] = 0.
            result[new_arc[1:] >= arc[-1]] = poses[-1]
    diagnostic.update(corrected_first_speed_mps=float(np.linalg.norm(result[0, :2]) / dt),
                      executed_arc_length_m=float(new_arc[-1]),
                      arc_progress_monotone=bool((np.diff(new_arc) >= -eps).all()),
                      terminal_distance_shortfall_m=float(arc[-1] - new_arc[-1]),
                      same_timestamp_max_position_shift_m=float(np.linalg.norm(result[:, :2] - original[:, :2], axis=1).max()),
                      same_timestamp_max_heading_shift_rad=float(np.abs(wrap(result[:, 2] - original[:, 2])).max()),
                      compute_seconds=time.perf_counter() - start)
    return result, diagnostic
