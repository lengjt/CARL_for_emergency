"""Unit tests for Stage 12: fast map cache exactness, LQR profile exactness, firewall, and dry-pass vs ice-stop."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

STAGE12_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE12_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE12_ROOT))

from verifier.bootstrap import STAGE11_ROOT  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from verifier.fast_adapter import CachedMapObservationAdapter  # noqa: E402
from verifier.rollout_model import fit_reference_profiles_batch, rollout_candidates_batch  # noqa: E402
from verifier.selector_v2 import RolloutCandidateSelector  # noqa: E402

from audit.geometry import load_geometry  # noqa: E402
from dyn_sft.bootstrap import STAGE08_CACHE_DIR  # noqa: E402
from dyn_sft.data import DynExpertFlowDataset, load_accepted_records, load_dynamics_lookup  # noqa: E402
from dyn_sft.model import load_dyn_inference_checkpoint  # noqa: E402
from flow_sft.adapter import _ego, _map_api, _observation, _planning_input, _traffic_lights  # noqa: E402
from flow_planner.data.data_process.data_processor import DataProcessor  # noqa: E402
from nuplan.common.actor_state.state_representation import Point2D  # noqa: E402
from nuplan.planning.simulation.controller.tracker.tracker_utils import (  # noqa: E402
    get_velocity_curvature_profiles_with_derivatives_from_poses,
)
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer  # noqa: E402


def test_cached_map_adapter_matches_official_tensors_and_accelerates():
    records = [r for r in load_accepted_records() if r.dataset != "scale_v1"]
    # Pick 3 distinct slices from the same episode (t=0 and downstream t>0 poses)
    ep_id = records[0].episode_id
    ep_records = [r for r in records if r.episode_id == ep_id][:3]
    ep_json = json.loads(Path(ep_records[0].episode_path).read_text())
    map_api = _map_api(ep_json["scenario"]["map_name"])
    init = ep_json["initial_ego_state"]

    fast_adapter = CachedMapObservationAdapter(
        map_api=map_api,
        initial_point=Point2D(float(init["rear_axle_x_m"]), float(init["rear_axle_y_m"])),
        patch_radius_m=400.0,
        query_radius_m=100.0,
    )
    official_proc = DataProcessor(None)

    for rec in ep_records:
        item = _planning_input(rec)
        ctx = item["context"]
        ego_states = [_ego(row) for row in ctx["ego_history"]]
        obs = [_observation(rows, e.time_point.time_us) for rows, e in zip(ctx["tracked_object_history"], ego_states)]
        history = SimulationHistoryBuffer.initialize_from_list(
            buffer_size=len(ego_states),
            ego_states=ego_states,
            observations=obs,
            sample_interval=float(ctx["history_sample_interval_s"]),
        )
        tls = _traffic_lights(ctx["traffic_light_data"])
        rbs = list(ep_json["scenario"]["route_roadblock_ids"])

        t0 = time.perf_counter()
        off_dict = official_proc.observation_adapter(history, tls, map_api, rbs, device="cpu")
        off_ms = (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        fast_sample = fast_adapter.adapt_to_sample(history, tls, rbs, device="cpu")
        fast_ms = (time.perf_counter() - t1) * 1e3

        assert torch.max(torch.abs(fast_sample.lanes - off_dict["lanes"])).item() < 1e-5
        assert torch.max(torch.abs(fast_sample.routes - off_dict["route_lanes"])).item() < 1e-5
        assert torch.equal(fast_sample.lanes_has_speedlimit, off_dict["lanes_has_speed_limit"])
        assert torch.max(torch.abs(fast_sample.lanes_speedlimit - off_dict["lanes_speed_limit"])).item() < 1e-5
        assert torch.max(torch.abs(fast_sample.neighbor_past - off_dict["neighbor_agents_past"])).item() < 1e-5
        assert torch.max(torch.abs(fast_sample.map_objects - off_dict["static_objects"])).item() < 1e-5
        assert fast_ms < off_ms * 0.35, f"Expected fast_ms << off_ms, got {fast_ms:.2f}ms vs {off_ms:.2f}ms"


def test_vectorized_lqr_profile_fitter_matches_nuplan_upstream():
    rng = np.random.default_rng(42)
    t = np.arange(81) * 0.1
    poses_list = []
    for k in range(4):
        v = 8.0 + 2.0 * k
        x = v * t + 0.15 * np.sin(0.7 * t)
        y = 1.8 * np.tanh(0.4 * (t - 3.0)) + rng.normal(0, 0.01, size=len(t))
        h = np.arctan2(np.gradient(y, t), np.gradient(x, t))
        poses_list.append(np.stack([x, y, h], axis=-1))
    batch = np.stack(poses_list, axis=0)

    v_batch, c_batch = fit_reference_profiles_batch(batch)
    for k in range(4):
        v_up, _, c_up, _ = get_velocity_curvature_profiles_with_derivatives_from_poses(
            discretization_time=0.1,
            poses=batch[k],
            jerk_penalty=1e-4,
            curvature_rate_penalty=1e-2,
        )
        assert np.max(np.abs(v_batch[k] - v_up)) < 1e-6
        assert np.max(np.abs(c_batch[k] - c_up)) < 1e-6


def test_rollout_selector_firewall_and_dry_pass_vs_ice_stop():
    cohort = json.loads((STAGE11_ROOT / "config" / "cohort_manifest.json").read_text())
    m2_ckpt = STAGE11_ROOT / "runs" / "m2_fulldyn" / "checkpoints" / "ema.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m2, _ = load_dyn_inference_checkpoint(m2_ckpt, device=device)

    # 1. Firewall check
    case11 = next(c for c in cohort["cases"] if c["case_id"] == "val_case_11")
    road11 = load_geometry(case11["episode_path"])
    sel_firewall = RolloutCandidateSelector(road=road11, allow_peak_scale=False)
    with pytest.raises(ValueError, match="Firewall violation"):
        sel_firewall.select(
            raw_outputs=np.zeros((2, 80, 4)),
            current_pose_global=(0.0, 0.0, 0.0),
            current_timestamp_us=1_000_000,
            initial_ego_state={"vx_mps": 10.0, "vy_rear_mps": 0.0, "yaw_rate_radps": 0.0, "steering_rad": 0.0},
            peak_scale=0.3,
        )

    # 2. On val_case_11 (10 m/s, scale=1.0 dry asphalt, d=60m), Stage 11 selector suffered stop-bias (progress~42m),
    # whereas Stage 12 RolloutCandidateSelector should pick a smooth passing candidate (progress > 62m)!
    recs11 = [r for r in load_accepted_records() if r.episode_id == case11["episode_id"]]
    ds11 = DynExpertFlowDataset(recs11[:1], load_dynamics_lookup(recs11[:1]), STAGE08_CACHE_DIR)
    s0, _ = ds11[0]
    ep11 = json.loads(Path(case11["episode_path"]).read_text())
    init11 = ep11["initial_ego_state"]
    gen = torch.Generator(device=device).manual_seed(17)
    x_init = torch.randn((8, 7, 20, 4), generator=gen, device=device)
    d11 = torch.tensor([[10.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
    with torch.no_grad():
        raw11 = m2.forward_inference(
            s0.repeat(8).to(device), d11.repeat(8, 1), use_cfg=False, cfg_weight=1.0, x_init=x_init
        )[:, 0].cpu().numpy()

    sel11 = RolloutCandidateSelector(road=road11, allow_peak_scale=True)
    _, diag11 = sel11.select(
        raw_outputs=raw11,
        current_pose_global=(init11["rear_axle_x_m"], init11["rear_axle_y_m"], init11["heading_rad"]),
        current_timestamp_us=int(init11["timestamp_us"]),
        initial_ego_state={"vx_mps": 10.0, "vy_rear_mps": 0.0, "yaw_rate_radps": 0.0, "steering_rad": 0.0},
        peak_scale=1.0,
    )
    assert diag11["chosen_feasible"] is True
    assert diag11["chosen_mode"] == "left", f"Expected dry-road passing mode 'left', got {diag11}"
    assert diag11["chosen_progress_m"] > 58.0

    # 3. Counterfactual late S-dodge at 15 m/s around 60m obstacle vs gentle straight stop:
    # In val_case_00 (ego starts in left lane), valid passing corridor is on the right (y = -3.5 m).
    # On dry asphalt (peak_scale=1.0), the late S-dodge is dynamically trackable -> picks pass (index 0, 'right').
    # On ice (peak_scale=0.30), tires saturate & understeer into obstacle/off-path -> rejects dodge and picks stop (index 1)!
    case00 = next(c for c in cohort["cases"] if c["case_id"] == "val_case_00")
    road00 = load_geometry(case00["episode_path"])
    ep00 = json.loads(Path(case00["episode_path"]).read_text())
    init00 = ep00["initial_ego_state"]
    t = np.arange(1, 81) * 0.1
    # Candidate 0: 15 m/s right S-dodge starting at t=2.2..3.45s around x=60m obstacle + return (t=4.8..6.1s)
    up = 0.5 * (1.0 - np.cos(np.pi * np.clip((t - 2.2) / 1.25, 0.0, 1.0)))
    down = 0.8 * 0.5 * (1.0 - np.cos(np.pi * np.clip((t - 4.8) / 1.30, 0.0, 1.0)))
    x_swerve = 15.0 * t
    y_swerve = -3.4 * (up - down)
    h_swerve = np.arctan2(np.gradient(y_swerve, t), np.gradient(x_swerve, t))
    c_swerve = np.stack([x_swerve, y_swerve, np.cos(h_swerve), np.sin(h_swerve)], axis=-1)

    # Candidate 1: gentle 2.35 m/s^2 straight stop before 60m obstacle (stops cleanly around 49m)
    v_stop = np.maximum(0.0, 15.0 - 2.35 * t)
    x_stop = np.cumsum(v_stop * 0.1)
    c_stop = np.stack([x_stop, np.zeros_like(t), np.ones_like(t), np.zeros_like(t)], axis=-1)
    pair = np.stack([c_swerve, c_stop], axis=0)

    sel00 = RolloutCandidateSelector(road=road00, allow_peak_scale=True)
    best_dry, diag_dry = sel00.select(
        raw_outputs=pair,
        current_pose_global=(init00["rear_axle_x_m"], init00["rear_axle_y_m"], init00["heading_rad"]),
        current_timestamp_us=int(init00["timestamp_us"]),
        initial_ego_state={"vx_mps": 15.0, "vy_rear_mps": 0.0, "yaw_rate_radps": 0.0, "steering_rad": 0.0},
        peak_scale=1.0,
    )
    best_ice, diag_ice = sel00.select(
        raw_outputs=pair,
        current_pose_global=(init00["rear_axle_x_m"], init00["rear_axle_y_m"], init00["heading_rad"]),
        current_timestamp_us=int(init00["timestamp_us"]),
        initial_ego_state={"vx_mps": 15.0, "vy_rear_mps": 0.0, "yaw_rate_radps": 0.0, "steering_rad": 0.0},
        peak_scale=0.30,
    )
    assert best_dry == 0 and diag_dry["chosen_mode"] == "right", f"Expected dry road to pass right, got {diag_dry}"
    assert best_ice == 1 and diag_ice["chosen_mode"] == "stop_short", (
        f"Expected ice rollout verifier to reject 15 m/s late S-dodge and pick stop, got {diag_ice}"
    )
    assert diag_ice["rollout_physics_ms"] < 8.0, f"Expected C rollout < 8ms, got {diag_ice['rollout_physics_ms']:.2f}ms"
