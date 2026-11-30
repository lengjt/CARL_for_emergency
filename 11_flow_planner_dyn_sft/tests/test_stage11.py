"""Unit tests for Stage 11: zero-init equivalence, peak_scale firewall, split leakage, and selector."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

STAGE_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE_ROOT))

from dyn_sft.bootstrap import RELEASED_CHECKPOINT, STAGE08_CACHE_DIR  # noqa: E402
from dyn_sft.data import (  # noqa: E402
    DynExpertFlowDataset,
    collect_dyn_batch,
    load_accepted_records,
    load_dynamics_lookup,
    validate_physical_group_split,
)
from dyn_sft.model import build_dynamics_model  # noqa: E402
from dyn_sft.selector import PhysicsCandidateSelector, local_outputs_to_global_poses  # noqa: E402
from audit.geometry import load_geometry  # noqa: E402
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states  # noqa: E402
from flow_sft.adapter import _ego  # noqa: E402


@pytest.fixture(scope="module")
def sample_batch():
    records = load_accepted_records()[:4]
    lookup = load_dynamics_lookup(records)
    ds = DynExpertFlowDataset(records, lookup, cache_dir=STAGE08_CACHE_DIR)
    batch_data, batch_dyn = collect_dyn_batch([ds[0], ds[1]])
    return records, batch_data, batch_dyn


def test_group_split_zero_cross_adhesion_leakage():
    records = load_accepted_records()
    split = json.loads((STAGE_ROOT / "manifests" / "group_split_seed3402.json").read_text())
    leak = validate_physical_group_split(records, split)
    assert leak["episode_overlap"] == 0
    assert leak["planning_sample_overlap"] == 0
    assert leak["physical_group_cross_adhesion_overlap"] == 0
    assert sum(leak["physical_group_counts"].values()) == 96
    assert sum(leak["episode_counts"].values()) == 528


def test_strict_338_pretrained_load_and_zero_init_equivalence(sample_batch):
    _, batch_data, batch_dyn = sample_batch
    m_official, preload = build_dynamics_model(
        device="cpu", conditioning_mode="none", cond_drop_prob=0.0, pretrained_checkpoint=RELEASED_CHECKPOINT
    )
    m_fulldyn, preload2 = build_dynamics_model(
        device="cpu", conditioning_mode="full_dyn", cond_drop_prob=0.0, pretrained_checkpoint=RELEASED_CHECKPOINT
    )
    assert preload["tensor_count"] == 338
    assert preload2["tensor_count"] == 338
    assert preload["missing_keys"] == [] and preload["unexpected_keys"] == []

    m_official.eval()
    m_fulldyn.eval()
    torch.manual_seed(123)
    x_init = torch.randn((2, 7, 20, 4))
    with torch.no_grad():
        out_off = m_official.forward_inference(
            batch_data.copy("cpu"), dynamics_condition=batch_dyn, use_cfg=True, cfg_weight=1.0, x_init=x_init.clone()
        )
        out_dyn = m_fulldyn.forward_inference(
            batch_data.copy("cpu"), dynamics_condition=batch_dyn, use_cfg=True, cfg_weight=1.0, x_init=x_init.clone()
        )
    max_diff = float(torch.max(torch.abs(out_off - out_dyn)))
    assert max_diff < 1e-6, f"Zero-init should match official output at step 0, got diff={max_diff}"


def test_m0_and_m1_peak_scale_firewall_zero_sensitivity(sample_batch):
    _, batch_data, batch_dyn = sample_batch
    m1, _ = build_dynamics_model(
        device="cpu", conditioning_mode="ego", cond_drop_prob=0.0, pretrained_checkpoint=RELEASED_CHECKPOINT
    )
    # Randomize dynamics_embedder weights so it is actively non-zero!
    for p in m1.dynamics_embedder.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.2)
    m1.eval()

    x_init = torch.randn((2, 7, 20, 4))
    dyn_low = batch_dyn.clone()
    dyn_high = batch_dyn.clone()
    dyn_low[:, 4] = 0.30
    dyn_high[:, 4] = 1.00

    with torch.no_grad():
        out_low = m1.forward_inference(
            batch_data.copy("cpu"), dynamics_condition=dyn_low, use_cfg=True, cfg_weight=1.0, x_init=x_init.clone()
        )
        out_high = m1.forward_inference(
            batch_data.copy("cpu"), dynamics_condition=dyn_high, use_cfg=True, cfg_weight=1.0, x_init=x_init.clone()
        )
    # M1 MUST have strictly 0.0 sensitivity to peak_scale even with non-zero embedder weights!
    assert float(torch.max(torch.abs(out_low - out_high))) == 0.0

    # Meanwhile changing vx MUST change M1's output!
    dyn_fast = dyn_low.clone()
    dyn_fast[:, 0] += 5.0
    with torch.no_grad():
        out_fast = m1.forward_inference(
            batch_data.copy("cpu"), dynamics_condition=dyn_fast, use_cfg=True, cfg_weight=1.0, x_init=x_init.clone()
        )
    assert float(torch.max(torch.abs(out_low - out_fast))) > 1e-3


def test_vectorized_global_pose_matches_nuplan_transform():
    ego_hist = [
        _ego(
            {
                "rear_axle_x_m": 664480.0 + i * 0.8,
                "rear_axle_y_m": 3996510.0 + i * 0.6,
                "heading_rad": 0.6435,
                "rear_axle_vx_mps": 10.0,
                "rear_axle_vy_mps": 0.0,
                "tire_steering_angle_rad": 0.01,
                "timestamp_us": 1_000_000 + i * 100_000,
                "yaw_rate_radps": 0.0,
            }
        )
        for i in range(22)
    ]
    t = np.arange(1, 81) * 0.1
    dx = 10.0 * t
    dy = 0.5 * np.sin(0.5 * t)
    dh = 0.05 * np.cos(0.5 * t)
    raw = np.stack([dx, dy, np.cos(dh), np.sin(dh)], axis=-1)[None, :, :]  # (1, 80, 4)

    curr = ego_hist[-1].rear_axle
    vec_poses = local_outputs_to_global_poses(raw, (curr.x, curr.y, curr.heading))[0]  # (81, 3)

    preds = np.stack([dx, dy, dh], axis=-1)
    states = transform_predictions_to_states(preds, ego_hist, 8.0, 0.1)
    nuplan_poses = np.array([[s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading] for s in states])
    assert np.max(np.abs(vec_poses[:, :2] - nuplan_poses[:, :2])) < 1e-5
    ang_diff = np.arctan2(np.sin(vec_poses[:, 2] - nuplan_poses[:, 2]), np.cos(vec_poses[:, 2] - nuplan_poses[:, 2]))
    assert np.max(np.abs(ang_diff)) < 1e-5


def test_selector_firewall_and_safety_preference():
    cohort = json.loads((STAGE_ROOT / "config" / "cohort_manifest.json").read_text())
    case = cohort["cases"][0]
    road = load_geometry(case["episode_path"])
    ep = json.loads(Path(case["episode_path"]).read_text())
    init = ep["initial_ego_state"]
    curr_pose = (init["rear_axle_x_m"], init["rear_axle_y_m"], init["heading_rad"])

    sel_no_scale = PhysicsCandidateSelector(road=road, allow_peak_scale=False)
    with pytest.raises(ValueError, match="Firewall violation"):
        sel_no_scale.select(
            raw_outputs=np.zeros((2, 80, 4)),
            current_pose_global=curr_pose,
            current_timestamp_us=int(init["timestamp_us"]),
            measured_vx_mps=float(init["longitudinal_velocity_mps"]),
            peak_scale=0.3,
        )

    # Candidate 0: drives straight through obstacle at 60m (15 m/s * 8s = 120m -> collides!)
    t = np.arange(1, 81) * 0.1
    c_collide = np.stack([15.0 * t, np.zeros_like(t), np.ones_like(t), np.zeros_like(t)], axis=-1)
    # Candidate 1: smooth braking stop before obstacle (15 m/s -> 0 in 6s => 45m < 60m -> safe!)
    v_stop = np.maximum(0.0, 15.0 - 2.5 * t)
    x_stop = np.cumsum(v_stop * 0.1)
    c_safe_stop = np.stack([x_stop, np.zeros_like(t), np.ones_like(t), np.zeros_like(t)], axis=-1)

    idx, diag = sel_no_scale.select(
        raw_outputs=np.stack([c_collide, c_safe_stop], axis=0),
        current_pose_global=curr_pose,
        current_timestamp_us=int(init["timestamp_us"]),
        measured_vx_mps=15.0,
        peak_scale=None,
    )
    assert idx == 1
    assert diag["safe_candidate_count"] == 1
    assert diag["chosen_geometrically_safe"] is True


def test_cfg_weight_one_single_vs_multiquery_equivalence(sample_batch):
    _, batch_data, batch_dyn = sample_batch
    m2, _ = build_dynamics_model(
        device="cpu", conditioning_mode="full_dyn", cond_drop_prob=0.0, pretrained_checkpoint=RELEASED_CHECKPOINT
    )
    m2.eval()
    x_init = torch.randn((2, 7, 20, 4))
    with torch.no_grad():
        # Batched distinct queries with use_cfg=False (exact when cfg_weight=1.0)
        out_batched = m2.forward_inference(
            batch_data.copy("cpu"), dynamics_condition=batch_dyn, use_cfg=False, cfg_weight=1.0, x_init=x_init.clone()
        )
        # Per-query single-sample inference with use_cfg=True, cfg_weight=1.0
        records = load_accepted_records()[:2]
        lookup = load_dynamics_lookup(records)
        ds = DynExpertFlowDataset(records, lookup, cache_dir=STAGE08_CACHE_DIR)
        per_q = []
        for idx in range(2):
            s_i, d_i = ds[idx]
            s_b = s_i.repeat(1)
            out_i = m2.forward_inference(
                s_b, dynamics_condition=d_i.unsqueeze(0), use_cfg=True, cfg_weight=1.0, x_init=x_init[idx : idx + 1].clone()
            )
            per_q.append(out_i)
        out_per_query = torch.cat(per_q, dim=0)
    # At 60m coordinates, float32 batched vs unbatched BLAS rounding is ~3e-5 m (0.03 mm)
    assert float(torch.max(torch.abs(out_batched - out_per_query))) < 1e-4

