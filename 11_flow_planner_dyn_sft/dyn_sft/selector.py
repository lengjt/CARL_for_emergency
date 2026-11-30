"""Physics-and-geometry candidate selector with strict peak_scale firewall."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from audit.geometry import RoadGeometry, angle, body_polygon


def local_outputs_to_global_poses(
    raw_outputs: np.ndarray,
    current_pose_global: tuple[float, float, float] | np.ndarray,
) -> np.ndarray:
    """Convert (K, 80, 4) local [dx, dy, cos(dh), sin(dh)] to (K, 81, 3) global rear-axle poses."""
    if raw_outputs.ndim != 3 or raw_outputs.shape[1:] != (80, 4):
        raise ValueError(f"Expected (K, 80, 4) raw outputs, got {raw_outputs.shape}")
    k_count = raw_outputs.shape[0]
    x0, y0, h0 = float(current_pose_global[0]), float(current_pose_global[1]), float(current_pose_global[2])
    c0, s0 = math.cos(h0), math.sin(h0)

    dx = raw_outputs[:, :, 0].astype(np.float64)
    dy = raw_outputs[:, :, 1].astype(np.float64)
    dh = np.arctan2(raw_outputs[:, :, 3].astype(np.float64), raw_outputs[:, :, 2].astype(np.float64))

    xg = x0 + c0 * dx - s0 * dy
    yg = y0 + s0 * dx + c0 * dy
    hg = angle(h0 + dh)

    future_global = np.stack([xg, yg, hg], axis=-1)  # (K, 80, 3)
    start_global = np.broadcast_to(np.array([x0, y0, h0], dtype=np.float64), (k_count, 1, 3))
    return np.concatenate([start_global, future_global], axis=1)


@dataclass(frozen=True)
class SelectorConfig:
    dt_s: float = 0.1
    active_dynamics_horizon_s: float = 6.0
    temporal_consistency_horizon_s: float = 3.0
    envelope_safety_factor: float = 0.90
    gravity_mps2: float = 9.81
    near_obstacle_substep_radius_m: float = 12.0
    weight_max_env_excess: float = 4.0
    weight_rms_env_excess: float = 2.0
    weight_speed_mismatch: float = 1.5
    weight_temporal_rms: float = 1.2
    weight_effort_rms: float = 0.05
    weight_clearance_bonus: float = 0.20


class PhysicsCandidateSelector:
    """Evaluates K generated candidates for collision/corridor safety, friction envelope, and mode consistency."""

    def __init__(
        self,
        road: RoadGeometry,
        allow_peak_scale: bool,
        config: SelectorConfig = SelectorConfig(),
    ):
        self.road = road
        self.allow_peak_scale = bool(allow_peak_scale)
        self.config = config

    def _dense_geometry_check(self, poses_scene_local: np.ndarray) -> dict:
        """Check all 81 poses plus 0.05s midpoints near the obstacle."""
        obs_xy = self.road.obstacle_pose[:2]
        dists = np.linalg.norm(poses_scene_local[:, :2] - obs_xy[None, :], axis=-1)

        collision = False
        drivable_dep = False
        corridor_dep = False
        min_clearance = float("inf")
        first_hazard_idx = 81

        # Build sequence of poses (with midpoint refinement near obstacle)
        for i in range(len(poses_scene_local)):
            pose = poses_scene_local[i]
            fp = body_polygon(pose)
            if fp.intersects(self.road.obstacle):
                collision = True
                min_clearance = 0.0
                first_hazard_idx = min(first_hazard_idx, i)
            else:
                min_clearance = min(min_clearance, float(fp.distance(self.road.obstacle)))

            if not self.road.prepared["drivable"].covers(fp):
                drivable_dep = True
                first_hazard_idx = min(first_hazard_idx, i)
            if not self.road.prepared["corridor"].covers(fp):
                corridor_dep = True
                first_hazard_idx = min(first_hazard_idx, i)

            if i + 1 < len(poses_scene_local) and min(dists[i], dists[i + 1]) <= self.config.near_obstacle_substep_radius_m:
                p_next = poses_scene_local[i + 1]
                mid_h = float(angle(pose[2] + 0.5 * angle(p_next[2] - pose[2])))
                mid_pose = np.array([0.5 * (pose[0] + p_next[0]), 0.5 * (pose[1] + p_next[1]), mid_h])
                fp_mid = body_polygon(mid_pose)
                if fp_mid.intersects(self.road.obstacle):
                    collision = True
                    min_clearance = 0.0
                    first_hazard_idx = min(first_hazard_idx, i)
                else:
                    min_clearance = min(min_clearance, float(fp_mid.distance(self.road.obstacle)))
                if not self.road.prepared["drivable"].covers(fp_mid):
                    drivable_dep = True
                    first_hazard_idx = min(first_hazard_idx, i)
                if not self.road.prepared["corridor"].covers(fp_mid):
                    corridor_dep = True
                    first_hazard_idx = min(first_hazard_idx, i)

        return {
            "collision": collision,
            "drivable_departure": drivable_dep,
            "corridor_departure": corridor_dep,
            "geometrically_safe": not (collision or drivable_dep or corridor_dep),
            "min_clearance_m": float(min_clearance),
            "first_hazard_step": int(first_hazard_idx),
        }

    def _kinematic_envelope(
        self,
        poses_scene_local: np.ndarray,
        measured_vx_mps: float,
        a_limit_mps2: float,
    ) -> dict:
        dt = self.config.dt_s
        n_active = min(len(poses_scene_local) - 1, int(round(self.config.active_dynamics_horizon_s / dt)))
        deltas = np.diff(poses_scene_local[:, :2], axis=0)  # (80, 2)
        seg_speeds = np.linalg.norm(deltas, axis=-1) / dt  # (80,)
        first_seg_speed = float(seg_speeds[0])
        speed_mismatch = abs(first_seg_speed - float(measured_vx_mps))

        # Smooth 3-point velocity profile anchored at measured_vx_mps to avoid 0.1s jitter artifacts
        v_nodes = np.concatenate([[max(0.0, float(measured_vx_mps))], seg_speeds])  # (81,)
        v_smooth = v_nodes.copy()
        v_smooth[1:-1] = 0.25 * v_nodes[:-2] + 0.50 * v_nodes[1:-1] + 0.25 * v_nodes[2:]
        ax = np.diff(v_smooth) / dt  # (80,)

        headings = np.unwrap(poses_scene_local[:, 2])
        yaw_rate = np.diff(headings) / dt  # (80,)
        yaw_smooth = yaw_rate.copy()
        yaw_smooth[1:-1] = 0.25 * yaw_rate[:-2] + 0.50 * yaw_rate[1:-1] + 0.25 * yaw_rate[2:]
        ay = v_smooth[1:] * yaw_smooth

        a_comb = np.hypot(ax[:n_active], ay[:n_active])
        excess = np.maximum(0.0, a_comb - a_limit_mps2)
        return {
            "first_segment_speed_mps": first_seg_speed,
            "speed_mismatch_mps": float(speed_mismatch),
            "max_combined_accel_mps2": float(a_comb.max()),
            "rms_combined_accel_mps2": float(np.sqrt(np.mean(a_comb**2))),
            "max_envelope_excess_mps2": float(excess.max()),
            "rms_envelope_excess_mps2": float(np.sqrt(np.mean(excess**2))),
        }

    def _temporal_consistency_rms(
        self,
        poses_global: np.ndarray,
        current_timestamp_us: int,
        prev_reference_global: np.ndarray | None,
    ) -> float:
        if prev_reference_global is None:
            return 0.0
        dt_us = int(round(self.config.dt_s * 1e6))
        timestamps = current_timestamp_us + np.arange(len(poses_global), dtype=np.int64) * dt_us
        horizon_us = int(round(self.config.temporal_consistency_horizon_s * 1e6))
        valid = (timestamps <= current_timestamp_us + horizon_us) & (timestamps <= prev_reference_global[-1, 0])
        if not np.any(valid):
            return 0.0
        q_ts = timestamps[valid].astype(np.float64)
        prev_ts = prev_reference_global[:, 0].astype(np.float64)
        prev_x = np.interp(q_ts, prev_ts, prev_reference_global[:, 1])
        prev_y = np.interp(q_ts, prev_ts, prev_reference_global[:, 2])
        cand_xy = poses_global[valid, :2]
        prev_xy = np.stack([prev_x, prev_y], axis=-1)
        return float(np.sqrt(np.mean(np.sum((cand_xy - prev_xy) ** 2, axis=-1))))

    def _classify_mode(self, poses_scene_local: np.ndarray) -> str:
        center_x = poses_scene_local[:, 0] + 1.461 * np.cos(poses_scene_local[:, 2])
        center_y = poses_scene_local[:, 1] + 1.461 * np.sin(poses_scene_local[:, 2])
        if center_x.max() < self.road.obstacle_pose[0]:
            return "stop_short"
        closest = int(np.argmin(np.abs(center_x - self.road.obstacle_pose[0])))
        offset = float(center_y[closest] - self.road.obstacle_pose[1])
        lat_clear = 0.5 * (2.297 + float(self.road.episode["obstacles"][0]["width_m"]))
        if offset > lat_clear:
            return "left"
        if offset < -lat_clear:
            return "right"
        return "center_ambiguous"

    def select(
        self,
        raw_outputs: np.ndarray,
        current_pose_global: tuple[float, float, float] | np.ndarray,
        current_timestamp_us: int,
        measured_vx_mps: float,
        prev_reference_global: np.ndarray | None = None,
        peak_scale: float | None = None,
    ) -> tuple[int, dict]:
        t0 = time.perf_counter()
        if not self.allow_peak_scale:
            if peak_scale is not None:
                raise ValueError("Firewall violation: peak_scale passed to selector with allow_peak_scale=False!")
            effective_scale = 1.0
        else:
            if peak_scale is None:
                raise ValueError("peak_scale must be provided when allow_peak_scale=True")
            effective_scale = float(peak_scale)

        a_limit = self.config.gravity_mps2 * effective_scale * self.config.envelope_safety_factor
        poses_global_all = local_outputs_to_global_poses(raw_outputs, current_pose_global)
        cfg = self.config

        candidate_summaries = []
        ranking_keys = []
        for k in range(len(poses_global_all)):
            p_glob = poses_global_all[k]
            p_scene = self.road.local_poses(p_glob)
            geom = self._dense_geometry_check(p_scene)
            kin = self._kinematic_envelope(p_scene, measured_vx_mps, a_limit)
            temp_rms = self._temporal_consistency_rms(p_glob, current_timestamp_us, prev_reference_global)
            mode = self._classify_mode(p_scene)

            soft_cost = (
                cfg.weight_max_env_excess * kin["max_envelope_excess_mps2"]
                + cfg.weight_rms_env_excess * kin["rms_envelope_excess_mps2"]
                + cfg.weight_speed_mismatch * kin["speed_mismatch_mps"]
                + cfg.weight_temporal_rms * temp_rms
                + cfg.weight_effort_rms * kin["rms_combined_accel_mps2"]
                - cfg.weight_clearance_bonus * min(geom["min_clearance_m"], 1.5)
            )
            # Lexicographic priority:
            # Tier 0: geometrically_safe (0 is safe, 1 is unsafe)
            # Tier 1 (only relevant when unsafe): collision > drivable > corridor, then -first_hazard_step
            tier = 0 if geom["geometrically_safe"] else 1
            unsafe_severity = (
                (4 if geom["collision"] else 0)
                + (2 if geom["drivable_departure"] else 0)
                + (1 if geom["corridor_departure"] else 0)
            )
            key = (
                tier,
                unsafe_severity,
                -geom["first_hazard_step"] if tier == 1 else 0,
                soft_cost,
                k,
            )
            ranking_keys.append(key)
            candidate_summaries.append(
                {
                    "index": k,
                    "mode": mode,
                    "soft_cost": float(soft_cost),
                    "temporal_rms_m": float(temp_rms),
                    **geom,
                    **kin,
                }
            )

        best_idx = min(range(len(ranking_keys)), key=lambda i: ranking_keys[i])
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        safe_count = sum(1 for c in candidate_summaries if c["geometrically_safe"])
        diagnostics = {
            "candidate_count": len(candidate_summaries),
            "safe_candidate_count": int(safe_count),
            "chosen_index": int(best_idx),
            "chosen_mode": candidate_summaries[best_idx]["mode"],
            "chosen_geometrically_safe": candidate_summaries[best_idx]["geometrically_safe"],
            "chosen_soft_cost": candidate_summaries[best_idx]["soft_cost"],
            "chosen_first_segment_speed_mps": candidate_summaries[best_idx]["first_segment_speed_mps"],
            "chosen_max_combined_accel_mps2": candidate_summaries[best_idx]["max_combined_accel_mps2"],
            "a_limit_mps2": float(a_limit),
            "selection_elapsed_ms": float(elapsed_ms),
        }
        return int(best_idx), diagnostics
