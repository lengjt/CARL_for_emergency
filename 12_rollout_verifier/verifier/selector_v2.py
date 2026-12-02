"""Batch Nonlinear Dynamics Rollout Candidate Verifier & Balanced Progress-Safety Selector."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np
from shapely.ops import clip_by_rect
from shapely.prepared import prep

from .rollout_model import RolloutVehicleParams, rollout_candidates_batch, wrap_angle
from audit.geometry import RoadGeometry, angle, body_polygon
from dyn_sft.selector import local_outputs_to_global_poses


@dataclass(frozen=True)
class RolloutSelectorConfig:
    rollout_horizon_s: float = 8.0
    recovery_tail_s: float = 1.0
    temporal_consistency_horizon_s: float = 3.0
    corridor_inner_margin_m: float = 0.22
    max_allowed_vy_mps: float = 0.80
    max_allowed_yaw_rate_radps: float = 0.55
    max_allowed_lateral_error_m: float = 1.15
    max_allowed_heading_error_rad: float = 0.35
    max_recovery_vy_mps: float = 0.35
    max_recovery_yaw_rate_radps: float = 0.40
    near_obstacle_substep_radius_m: float = 12.0
    post_obstacle_progress_horizon_m: float = 25.0
    # Balanced soft objective weights among Tier-0 feasible candidates
    weight_progress_reward: float = 0.08
    weight_mode_switch: float = 3.20
    weight_temporal_rms: float = 1.60
    weight_speed_mismatch: float = 0.80
    weight_dynamic_slip_ratio: float = 0.60
    weight_lateral_rmse: float = 0.80
    weight_clearance_bonus: float = 0.15


def query_local_to_global_poses(
    poses_query_local: np.ndarray,
    current_pose_global: tuple[float, float, float] | np.ndarray,
) -> np.ndarray:
    """Transform (..., 3) query-local rear-axle poses into global coordinates."""
    x0, y0, h0 = float(current_pose_global[0]), float(current_pose_global[1]), float(current_pose_global[2])
    c0, s0 = math.cos(h0), math.sin(h0)
    dx = poses_query_local[..., 0]
    dy = poses_query_local[..., 1]
    dh = poses_query_local[..., 2]
    xg = x0 + c0 * dx - s0 * dy
    yg = y0 + s0 * dx + c0 * dy
    hg = wrap_angle(h0 + dh)
    return np.stack([xg, yg, hg], axis=-1)


class RolloutCandidateSelector:
    """Verifies K candidates via batch 8.0s LQR + nonlinear bicycle rollout and selects progress-optimal safe branch."""

    def __init__(
        self,
        road: RoadGeometry,
        allow_peak_scale: bool,
        config: RolloutSelectorConfig = RolloutSelectorConfig(),
        vehicle_params: RolloutVehicleParams = RolloutVehicleParams(),
    ):
        self.road = road
        self.allow_peak_scale = bool(allow_peak_scale)
        self.config = config
        self.vehicle_params = vehicle_params

        # Match RoadGeometry's 500m coverage window so downstream 8s plans never hit an artificial clip boundary
        clipped_driv = clip_by_rect(road.drivable.buffer(1e-6), -60.0, -240.0, 490.0, 240.0)
        clipped_corr_exact = clip_by_rect(road.corridor.buffer(1e-6), -60.0, -240.0, 490.0, 240.0)
        eroded_corr = clipped_corr_exact.buffer(-float(config.corridor_inner_margin_m))
        if eroded_corr.is_empty:
            eroded_corr = clipped_corr_exact

        self._prep_drivable = prep(clipped_driv)
        self._prep_corridor_exact = prep(clipped_corr_exact)
        self._prep_corridor_buffered = prep(eroded_corr)

    def _check_path_geometry(
        self,
        poses_scene_local: np.ndarray,
        base_stride: int = 2,
        use_buffered_corridor: bool = True,
    ) -> dict:
        """Fast footprint check with 0.05s midpoint interpolation near obstacle and inner corridor safety margin."""
        obs_xy = self.road.obstacle_pose[:2]
        dists = np.linalg.norm(poses_scene_local[:, :2] - obs_xy[None, :], axis=-1)

        collision = False
        drivable_dep = False
        corridor_dep = False
        corridor_margin_dep = False
        min_clearance = float("inf")
        first_hazard_idx = len(poses_scene_local)

        n = len(poses_scene_local)
        closest_idx = int(np.argmin(dists)) if n > 0 else 0
        intersect_radius_m = 7.8

        for i in range(n):
            near_obs = dists[i] <= self.config.near_obstacle_substep_radius_m
            if not (near_obs or i % base_stride == 0 or i == n - 1):
                continue
            pose = poses_scene_local[i]
            fp = body_polygon(pose)
            if dists[i] <= intersect_radius_m:
                if fp.intersects(self.road.obstacle):
                    collision = True
                    min_clearance = 0.0
                    first_hazard_idx = min(first_hazard_idx, i)
                else:
                    min_clearance = min(min_clearance, float(fp.distance(self.road.obstacle)))
            elif i == closest_idx or min_clearance == float("inf"):
                min_clearance = min(min_clearance, float(fp.distance(self.road.obstacle)))

            if not self._prep_drivable.covers(fp):
                drivable_dep = True
                first_hazard_idx = min(first_hazard_idx, i)
            if not self._prep_corridor_exact.covers(fp):
                corridor_dep = True
                corridor_margin_dep = True
                first_hazard_idx = min(first_hazard_idx, i)
            elif use_buffered_corridor and i >= 3 and not self._prep_corridor_buffered.covers(fp):
                corridor_margin_dep = True
                first_hazard_idx = min(first_hazard_idx, i)

            if i + 1 < n and min(dists[i], dists[i + 1]) <= intersect_radius_m:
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
                if not self._prep_drivable.covers(fp_mid):
                    drivable_dep = True
                    first_hazard_idx = min(first_hazard_idx, i)
                if not self._prep_corridor_exact.covers(fp_mid):
                    corridor_dep = True
                    corridor_margin_dep = True
                    first_hazard_idx = min(first_hazard_idx, i)
                elif use_buffered_corridor and not self._prep_corridor_buffered.covers(fp_mid):
                    corridor_margin_dep = True
                    first_hazard_idx = min(first_hazard_idx, i)

        strict_safe = not (collision or drivable_dep or corridor_dep or corridor_margin_dep)
        return {
            "collision": collision,
            "drivable_departure": drivable_dep,
            "corridor_departure": corridor_dep,
            "corridor_margin_departure": corridor_margin_dep,
            "safe": strict_safe,
            "min_clearance_m": float(min_clearance),
            "first_hazard_step": int(first_hazard_idx),
        }

    def _temporal_consistency_rms(
        self,
        ref_poses_global: np.ndarray,
        current_timestamp_us: int,
        prev_reference_global: np.ndarray | None,
    ) -> float:
        if prev_reference_global is None:
            return 0.0
        dt_us = 100_000
        timestamps = current_timestamp_us + np.arange(len(ref_poses_global), dtype=np.int64) * dt_us
        horizon_us = int(round(self.config.temporal_consistency_horizon_s * 1e6))
        valid = (timestamps <= current_timestamp_us + horizon_us) & (timestamps <= prev_reference_global[-1, 0])
        if not np.any(valid):
            return 0.0
        q_ts = timestamps[valid].astype(np.float64)
        prev_ts = prev_reference_global[:, 0].astype(np.float64)
        prev_x = np.interp(q_ts, prev_ts, prev_reference_global[:, 1])
        prev_y = np.interp(q_ts, prev_ts, prev_reference_global[:, 2])
        cand_xy = ref_poses_global[valid, :2]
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
        initial_ego_state: dict,
        prev_reference_global: np.ndarray | None = None,
        peak_scale: float | None = None,
    ) -> tuple[int, dict]:
        t0 = time.perf_counter()
        if not self.allow_peak_scale:
            if peak_scale is not None:
                raise ValueError("Firewall violation: peak_scale passed to RolloutCandidateSelector with allow_peak_scale=False!")
            effective_scale = 1.0
        else:
            if peak_scale is None:
                raise ValueError("peak_scale must be provided when allow_peak_scale=True")
            effective_scale = float(peak_scale)

        k_count = raw_outputs.shape[0]
        dh = np.arctan2(raw_outputs[:, :, 3].astype(np.float64), raw_outputs[:, :, 2].astype(np.float64))
        future_local = np.stack(
            [raw_outputs[:, :, 0].astype(np.float64), raw_outputs[:, :, 1].astype(np.float64), dh], axis=-1
        )
        origin_local = np.zeros((k_count, 1, 3), dtype=np.float64)
        ref_poses_local = np.concatenate([origin_local, future_local], axis=1)  # (K, 81, 3)

        t_roll0 = time.perf_counter()
        rollout = rollout_candidates_batch(
            ref_poses_local=ref_poses_local,
            initial_ego_state=initial_ego_state,
            effective_scale=effective_scale,
            horizon_s=self.config.rollout_horizon_s,
            params=self.vehicle_params,
        )
        rollout_ms = (time.perf_counter() - t_roll0) * 1e3

        ref_poses_global = local_outputs_to_global_poses(raw_outputs, current_pose_global)  # (K, 81, 3)
        roll_poses_global = query_local_to_global_poses(rollout["rear_poses_local"], current_pose_global)  # (K, 81, 3)

        cfg = self.config
        n_roll = roll_poses_global.shape[1]
        tail_steps = max(1, int(round(cfg.recovery_tail_s / 0.1)))
        meas_vx = float(initial_ego_state["vx_mps"])
        obs_x = float(self.road.obstacle_pose[0])
        target_cap_x = obs_x + cfg.post_obstacle_progress_horizon_m

        prev_mode: str | None = None
        ego_x_scene = float(self.road.local_poses(np.asarray([current_pose_global], dtype=np.float64))[0, 0])
        if prev_reference_global is not None and ego_x_scene < obs_x + 4.0:
            prev_scene = self.road.local_poses(prev_reference_global[:, 1:4])
            prev_mode = self._classify_mode(prev_scene)

        ranking_keys = []
        summaries = []

        for k in range(k_count):
            ref_scene = self.road.local_poses(ref_poses_global[k])
            roll_scene = self.road.local_poses(roll_poses_global[k])

            # Check geometry on full 8s simulated rollout (with inner corridor margin) and reference curve
            roll_geom = self._check_path_geometry(roll_scene, base_stride=2, use_buffered_corridor=True)
            ref_geom = self._check_path_geometry(ref_scene, base_stride=4, use_buffered_corridor=False)

            vy_arr = np.abs(rollout["vy_rear_mps"][k])
            yr_arr = np.abs(rollout["yaw_rate_radps"][k])
            lat_err_arr = rollout["lateral_error_m"][k]
            head_err_arr = rollout["heading_error_rad"][k]

            max_vy = float(vy_arr.max())
            max_yr = float(yr_arr.max())
            max_lat_err = float(lat_err_arr.max())
            max_head_err = float(head_err_arr.max())
            rmse_lat_err = float(np.sqrt(np.mean(lat_err_arr**2)))
            tail_vy = float(vy_arr[-tail_steps:].max())
            tail_yr = float(yr_arr[-tail_steps:].max())

            dyn_stable = (
                max_vy <= cfg.max_allowed_vy_mps
                and max_yr <= cfg.max_allowed_yaw_rate_radps
                and max_lat_err <= cfg.max_allowed_lateral_error_m
                and max_head_err <= cfg.max_allowed_heading_error_rad
                and tail_vy <= cfg.max_recovery_vy_mps
                and tail_yr <= cfg.max_recovery_yaw_rate_radps
            )
            both_geom_safe = roll_geom["safe"] and ref_geom["safe"]
            is_tier0_feasible = both_geom_safe and dyn_stable

            # Scene-anchored obstacle-passage progress so stopping cars are not penalized as ego approaches stop point
            if ego_x_scene < obs_x + 4.0:
                x0_capped = min(float(roll_scene[0, 0]), target_cap_x)
                x1_capped = min(float(roll_scene[-1, 0]), target_cap_x)
                progress_m = max(0.0, x1_capped - x0_capped)
            else:
                progress_m = float(np.clip(roll_scene[-1, 0] - roll_scene[0, 0], 0.0, 75.0))

            mode = self._classify_mode(roll_scene)
            mode_switched = (prev_mode is not None) and (mode != prev_mode)
            temp_rms = self._temporal_consistency_rms(ref_poses_global[k], current_timestamp_us, prev_reference_global)
            v0_fitted = float(rollout["fitted_velocity_mps"][k, 0])
            speed_mismatch = abs(v0_fitted - meas_vx)
            slip_ratio = max_vy / cfg.max_allowed_vy_mps + max_yr / cfg.max_allowed_yaw_rate_radps
            min_clear = min(roll_geom["min_clearance_m"], ref_geom["min_clearance_m"])

            soft_cost = (
                -cfg.weight_progress_reward * progress_m
                + (cfg.weight_mode_switch if mode_switched else 0.0)
                + cfg.weight_temporal_rms * temp_rms
                + cfg.weight_speed_mismatch * speed_mismatch
                + cfg.weight_dynamic_slip_ratio * slip_ratio
                + cfg.weight_lateral_rmse * rmse_lat_err
                - cfg.weight_clearance_bonus * min(min_clear, 1.2)
            )

            if is_tier0_feasible:
                tier = 0
                infeasible_penalty = 0.0
                first_hazard = n_roll
            else:
                exact_geom_safe = (
                    not roll_geom["collision"]
                    and not roll_geom["drivable_departure"]
                    and not roll_geom["corridor_departure"]
                    and ref_geom["safe"]
                )
                tier = 1 if (exact_geom_safe and dyn_stable) else (2 if exact_geom_safe else 3)
                collision_any = roll_geom["collision"] or ref_geom["collision"]
                driv_any = roll_geom["drivable_departure"] or ref_geom["drivable_departure"]
                corr_any = roll_geom["corridor_departure"] or ref_geom["corridor_departure"]
                corr_margin_any = roll_geom["corridor_margin_departure"]
                infeasible_penalty = (
                    (100.0 if collision_any else 0.0)
                    + (40.0 if driv_any else 0.0)
                    + (20.0 if corr_any else 0.0)
                    + (6.0 if corr_margin_any else 0.0)
                    + 5.0 * max(0.0, max_vy - cfg.max_allowed_vy_mps)
                    + 5.0 * max(0.0, max_yr - cfg.max_allowed_yaw_rate_radps)
                    + 4.0 * max(0.0, max_lat_err - cfg.max_allowed_lateral_error_m)
                    + 4.0 * max(0.0, max_head_err - cfg.max_allowed_heading_error_rad)
                )
                first_hazard = min(roll_geom["first_hazard_step"], ref_geom["first_hazard_step"])

            key = (
                tier,
                infeasible_penalty,
                -first_hazard if tier >= 3 else 0,
                soft_cost,
                k,
            )
            ranking_keys.append(key)
            summaries.append(
                {
                    "index": k,
                    "mode": mode,
                    "tier": tier,
                    "feasible": is_tier0_feasible,
                    "rollout_geom_safe": roll_geom["safe"],
                    "ref_geom_safe": ref_geom["safe"],
                    "dyn_stable": dyn_stable,
                    "progress_m": progress_m,
                    "max_vy_mps": max_vy,
                    "max_yaw_rate_radps": max_yr,
                    "max_lateral_err_m": max_lat_err,
                    "max_heading_err_rad": max_head_err,
                    "speed_mismatch_mps": speed_mismatch,
                    "temporal_rms_m": temp_rms,
                    "min_clearance_m": min_clear,
                    "soft_cost": float(soft_cost),
                }
            )

        best_idx = min(range(k_count), key=lambda i: ranking_keys[i])
        total_sel_ms = (time.perf_counter() - t0) * 1e3
        chosen = summaries[best_idx]
        diagnostics = {
            "candidate_count": k_count,
            "feasible_candidate_count": int(sum(1 for s in summaries if s["feasible"])),
            "geom_safe_candidate_count": int(sum(1 for s in summaries if s["rollout_geom_safe"] and s["ref_geom_safe"])),
            "chosen_index": int(best_idx),
            "chosen_mode": chosen["mode"],
            "chosen_tier": chosen["tier"],
            "chosen_feasible": chosen["feasible"],
            "chosen_progress_m": chosen["progress_m"],
            "chosen_max_pred_vy_mps": chosen["max_vy_mps"],
            "chosen_soft_cost": chosen["soft_cost"],
            "effective_scale_used": float(effective_scale),
            "rollout_physics_ms": float(rollout_ms),
            "selection_elapsed_ms": float(total_sel_ms),
        }
        return int(best_idx), diagnostics
