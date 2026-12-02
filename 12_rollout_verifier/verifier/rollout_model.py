"""Vectorized batch LQR + calibrated nonlinear single-track bicycle rollout predictor (C99 accelerated)."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import numpy as np


def wrap_angle(rad: np.ndarray | float) -> np.ndarray | float:
    return np.arctan2(np.sin(rad), np.cos(rad))


@dataclass(frozen=True)
class RolloutVehicleParams:
    """Frozen Stage-02/05 research vehicle & LQR parameters (no ground-truth OCD C++ calls)."""

    body_mass_kg: float = 800.0
    effective_mass_kg: float = 860.0  # 800 kg body + 4 * 15 kg wheels (matches ocd_motion_model.py)
    iz_kgm2: float = 1000.0
    lf_m: float = 1.724
    lr_m: float = 1.476
    cg_height_m: float = 0.30
    cornering_front_nprad: float = 85000.0
    cornering_rear_nprad: float = 100000.0
    effective_mu_x_at_scale_1: float = 1.46
    effective_mu_y_at_scale_1: float = 1.18
    brake_bias_front: float = 0.60
    rolling_resistance_coeff: float = 0.025
    aero_drag_coeff_half_rho_cd_a: float = 0.6125  # 0.5 * 1.225 * 1.0 * 1.0
    steer_tau_s: float = 0.06
    force_tau_s: float = 0.08
    steer_max_rad: float = 0.30
    steer_rate_max_radps: float = 0.50
    force_rate_max_nps: float = 80000.0
    max_brake_force_n: float = 10000.0
    max_drive_force_n: float = 4000.0
    command_delay_s: float = 0.04
    # Official nuPlan LQR tracker parameters
    lqr_wheelbase_m: float = 3.089
    lqr_dt_s: float = 0.10
    lqr_horizon_steps: int = 10
    lqr_q_long: float = 10.0
    lqr_r_long: float = 1.0
    lqr_q_lat_y: float = 1.0
    lqr_q_lat_psi: float = 10.0
    lqr_r_lat: float = 1.0
    jerk_penalty: float = 1e-4
    curvature_rate_penalty: float = 1e-2
    stopping_gain: float = 0.50
    stopping_velocity_mps: float = 0.20

    def to_c_array(self) -> np.ndarray:
        return np.array(
            [
                self.body_mass_kg,
                self.effective_mass_kg,
                self.iz_kgm2,
                self.lf_m,
                self.lr_m,
                self.cg_height_m,
                self.cornering_front_nprad,
                self.cornering_rear_nprad,
                self.brake_bias_front,
                self.rolling_resistance_coeff,
                self.aero_drag_coeff_half_rho_cd_a,
                self.steer_tau_s,
                self.force_tau_s,
                self.steer_max_rad,
                self.steer_rate_max_radps,
                self.force_rate_max_nps,
                self.max_brake_force_n,
                self.max_drive_force_n,
                self.lqr_wheelbase_m,
                self.lqr_dt_s,
                self.lqr_q_long,
                self.lqr_r_long,
                self.lqr_q_lat_y,
                self.lqr_q_lat_psi,
                self.lqr_r_lat,
                self.stopping_gain,
                self.stopping_velocity_mps,
            ],
            dtype=np.float64,
        )


_C_LIB: ctypes.CDLL | None = None


def _load_c_rollout_kernel() -> ctypes.CDLL:
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB

    c_src = Path(__file__).with_name("_rollout_kernel.c")
    src_hash = hashlib.sha256(c_src.read_bytes()).hexdigest()[:12]
    cache_dir = Path(__file__).resolve().parents[1] / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"_rollout_kernel_{src_hash}.so"

    if not so_path.exists():
        tmp_so = cache_dir / f"_rollout_kernel_{src_hash}_{os.getpid()}.so.tmp"
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", str(c_src), "-lm", "-o", str(tmp_so)],
            check=True,
        )
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    dbl_ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.rollout_batch_c.argtypes = [
        ctypes.c_int,     # k_count
        ctypes.c_int,     # m_prof
        ctypes.c_int,     # n_ctrl_steps
        ctypes.c_int,     # substeps
        ctypes.c_double,  # substep_dt_s
        ctypes.c_int,     # delay_substeps
        ctypes.c_int,     # lqr_horizon_steps
        dbl_ptr,          # ref_poses
        dbl_ptr,          # vel_prof
        dbl_ptr,          # curv_prof
        dbl_ptr,          # init_states
        ctypes.c_double,  # mu_x
        ctypes.c_double,  # mu_y
        dbl_ptr,          # vp
        dbl_ptr,          # rear_poses_out
        dbl_ptr,          # vx_out
        dbl_ptr,          # vy_rear_out
        dbl_ptr,          # r_out
        dbl_ptr,          # steer_out
        dbl_ptr,          # track_err_out
        dbl_ptr,          # lat_err_out
        dbl_ptr,          # head_err_out
    ]
    lib.rollout_batch_c.restype = None
    _C_LIB = lib
    return lib


def _build_jerk_reg_matrix(num_displacements: int, jerk_penalty: float) -> np.ndarray:
    m = num_displacements
    diff = -np.eye(m - 1, dtype=np.float64)[:-1, :]
    for i in range(len(diff)):
        diff[i, i + 1] = 1.0
    r_mat = np.block([np.zeros((len(diff), 1)), diff])
    reg = jerk_penalty * (r_mat.T @ r_mat)
    reg[0, 0] += 1e-10
    return reg


_JERK_REG_CACHE: dict[tuple[int, float], np.ndarray] = {}


def fit_reference_profiles_batch(
    poses_batch: np.ndarray,
    params: RolloutVehicleParams = RolloutVehicleParams(),
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-vectorized exact replica of nuPlan's jerk/curvature-rate regularized profile fitter."""
    k_count, n_pts, _ = poses_batch.shape
    m = n_pts - 1
    dt = params.lqr_dt_s

    pose_diffs = np.diff(poses_batch, axis=1)
    xy_disp = pose_diffs[:, :, :2]
    h_disp = wrap_angle(pose_diffs[:, :, 2])
    headings = poses_batch[:, :-1, 2]

    cos_h = np.cos(headings)
    sin_h = np.sin(headings)

    a_vel = np.zeros((k_count, 2 * m, m), dtype=np.float64)
    even_rows = np.arange(0, 2 * m, 2)
    odd_rows = even_rows + 1
    a_vel[:, even_rows, 0] = cos_h * dt
    a_vel[:, odd_rows, 0] = sin_h * dt

    tril_mask = np.tril(np.ones((m, m - 1), dtype=np.float64), k=-1)
    a_vel[:, even_rows, 1:] = (cos_h * (dt**2))[:, :, None] * tril_mask[None, :, :]
    a_vel[:, odd_rows, 1:] = (sin_h * (dt**2))[:, :, None] * tril_mask[None, :, :]

    reg_key = (m, params.jerk_penalty)
    if reg_key not in _JERK_REG_CACHE:
        _JERK_REG_CACHE[reg_key] = _build_jerk_reg_matrix(m, params.jerk_penalty)
    reg_vel = _JERK_REG_CACHE[reg_key]

    y_vel = xy_disp.reshape(k_count, 2 * m, 1)
    ata_vel = np.matmul(a_vel.transpose(0, 2, 1), a_vel) + reg_vel[None, :, :]
    aty_vel = np.matmul(a_vel.transpose(0, 2, 1), y_vel)
    sol_vel = np.linalg.solve(ata_vel, aty_vel)[..., 0]

    v0 = sol_vel[:, 0:1]
    acc = sol_vel[:, 1:]
    vel_prof = np.concatenate([v0, v0 + np.cumsum(acc * dt, axis=1)], axis=1)

    tri_full = np.tri(m, dtype=np.float64)
    a_curv = np.zeros((k_count, m, m), dtype=np.float64)
    a_curv[:, :, 0] = vel_prof * dt
    a_curv[:, :, 1:] = (vel_prof * (dt**2))[:, :, None] * tri_full[None, :, 1:]

    q_curv = params.curvature_rate_penalty * np.eye(m, dtype=np.float64)
    q_curv[0, 0] = 1e-10
    ata_curv = np.matmul(a_curv.transpose(0, 2, 1), a_curv) + q_curv[None, :, :]
    aty_curv = np.matmul(a_curv.transpose(0, 2, 1), h_disp[:, :, None])
    sol_curv = np.linalg.solve(ata_curv, aty_curv)[..., 0]

    k0 = sol_curv[:, 0:1]
    k_rate = sol_curv[:, 1:]
    curv_prof = np.concatenate([k0, k0 + np.cumsum(k_rate * dt, axis=1)], axis=1)
    return vel_prof, curv_prof


def rollout_candidates_batch(
    ref_poses_local: np.ndarray,
    initial_ego_state: dict,
    effective_scale: float = 1.0,
    horizon_s: float = 7.0,
    substep_dt_s: float = 0.01,
    params: RolloutVehicleParams = RolloutVehicleParams(),
) -> dict[str, np.ndarray]:
    """Closed-loop batch rollout of K candidate trajectories in query-local rear-axle frame."""
    k_count = ref_poses_local.shape[0]
    n_ctrl_steps = int(round(horizon_s / params.lqr_dt_s))
    substeps = int(round(params.lqr_dt_s / substep_dt_s))
    delay_substeps = max(1, int(round(params.command_delay_s / substep_dt_s)))

    ref_c = np.ascontiguousarray(ref_poses_local, dtype=np.float64)
    vel_prof, curv_prof = fit_reference_profiles_batch(ref_c, params)
    vel_c = np.ascontiguousarray(vel_prof, dtype=np.float64)
    curv_c = np.ascontiguousarray(curv_prof, dtype=np.float64)
    m_prof = vel_c.shape[1]

    vx0 = max(0.0, float(initial_ego_state["vx_mps"]))
    vy_rear0 = float(initial_ego_state["vy_rear_mps"])
    r0 = float(initial_ego_state["yaw_rate_radps"])
    delta0 = float(initial_ego_state["steering_rad"])
    vy_cg0 = vy_rear0 + r0 * params.lr_m

    init_single = np.array([params.lr_m, 0.0, 0.0, vx0, vy_cg0, r0, delta0, 0.0], dtype=np.float64)
    init_c = np.ascontiguousarray(np.broadcast_to(init_single, (k_count, 8)).copy(), dtype=np.float64)

    mu_x = params.effective_mu_x_at_scale_1 * float(effective_scale)
    mu_y = params.effective_mu_y_at_scale_1 * float(effective_scale)
    vp_c = params.to_c_array()

    n_out = n_ctrl_steps + 1
    rear_poses_out = np.empty((k_count, n_out, 3), dtype=np.float64)
    vx_out = np.empty((k_count, n_out), dtype=np.float64)
    vy_rear_out = np.empty((k_count, n_out), dtype=np.float64)
    r_out = np.empty((k_count, n_out), dtype=np.float64)
    steer_out = np.empty((k_count, n_out), dtype=np.float64)
    track_err_out = np.empty((k_count, n_out), dtype=np.float64)
    lat_err_out = np.empty((k_count, n_out), dtype=np.float64)
    head_err_out = np.empty((k_count, n_out), dtype=np.float64)

    lib = _load_c_rollout_kernel()
    lib.rollout_batch_c(
        k_count,
        m_prof,
        n_ctrl_steps,
        substeps,
        float(substep_dt_s),
        delay_substeps,
        params.lqr_horizon_steps,
        ref_c,
        vel_c,
        curv_c,
        init_c,
        mu_x,
        mu_y,
        vp_c,
        rear_poses_out,
        vx_out,
        vy_rear_out,
        r_out,
        steer_out,
        track_err_out,
        lat_err_out,
        head_err_out,
    )

    return {
        "rear_poses_local": rear_poses_out,
        "vx_mps": vx_out,
        "vy_rear_mps": vy_rear_out,
        "yaw_rate_radps": r_out,
        "steering_rad": steer_out,
        "tracking_error_m": track_err_out,
        "lateral_error_m": lat_err_out,
        "heading_error_rad": head_err_out,
        "fitted_velocity_mps": vel_c,
        "fitted_curvature_radpm": curv_c,
    }
