"""Closed-loop LQR + OCD runner for DynamicsFlowPlanner supporting K=1 Raw and K=8 Physics-Screened modes."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

from .bootstrap import REPO_ROOT, STAGE09_ROOT, STAGE_ROOT
from .model import load_dyn_inference_checkpoint
from .selector import PhysicsCandidateSelector

for _p in (REPO_ROOT / "04_nuplan_static_obstacle", REPO_ROOT / "05_nuplan_ocd_comparison"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_three_lane_flow_ocd as runner  # noqa: E402
from run_comparison import apply_initial_speed_override  # noqa: E402
from run_experiment import AuditedFlowPlanner, InterpolatedTrajectory, trajectory_array  # noqa: E402
from nuplan.common.actor_state.state_representation import StateSE2  # noqa: E402
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput  # noqa: E402
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling  # noqa: E402
from audit.geometry import load_geometry  # noqa: E402
from audit.metrics import evaluate_run  # noqa: E402
from flow_sft.index import sha256  # noqa: E402


class AuditedDynamicsClosedLoopPlanner(AuditedFlowPlanner):
    """Replaces official checkpoint loading & inference with DynamicsFlowPlanner + optional K-candidate selector."""

    def __init__(
        self,
        *args,
        dyn_ckpt_path: Path,
        num_candidates: int = 1,
        selector: PhysicsCandidateSelector | None = None,
        sim_peak_scale: float = 1.0,
        base_seed: int = 0,
        **kwargs,
    ):
        # Pass ckpt_path=None to parent so parent does not fail loading format_version=2 into vanilla FlowPlanner
        kwargs["ckpt_path"] = None
        super().__init__(*args, **kwargs)
        self._dyn_ckpt_path = Path(dyn_ckpt_path)
        self.num_candidates = int(num_candidates)
        self.selector = selector
        self._sim_peak_scale = float(sim_peak_scale)
        self._base_seed = int(base_seed)
        self._step_counter = 0
        self._prev_reference_global: np.ndarray | None = None
        self.step_diagnostics: list[dict] = []
        self._dyn_model = None
        self._conditioning_mode = "none"

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._map_api = initialization.map_api
        self._route_roadblock_ids = initialization.route_roadblock_ids
        self._initialization = initialization
        self._dyn_model, meta = load_dyn_inference_checkpoint(self._dyn_ckpt_path, device=self._device)
        self._conditioning_mode = meta["conditioning_mode"]
        self._step_counter = 0
        self._prev_reference_global = None
        self.step_diagnostics = []

    def _build_live_dynamics_vector(self, ego) -> torch.Tensor:
        vx = float(ego.dynamic_car_state.rear_axle_velocity_2d.x)
        vy = float(ego.dynamic_car_state.rear_axle_velocity_2d.y)
        yaw_rate = float(ego.dynamic_car_state.angular_velocity)
        steer = float(ego.tire_steering_angle)
        # Strict firewall: only `full_dyn` receives `sim_peak_scale`; `none` and `ego` receive 0.0.
        scale_val = self._sim_peak_scale if self._conditioning_mode == "full_dyn" else 0.0
        return torch.tensor([[vx, vy, yaw_rate, steer, scale_val]], dtype=torch.float32, device=self._device)

    def compute_planner_trajectory(self, current_input: PlannerInput):
        t_call0 = time.perf_counter()
        inputs = self.planner_input_to_model_inputs(current_input)
        ego = current_input.history.ego_states[-1]
        dyn_single = self._build_live_dynamics_vector(ego)

        fp = self._dyn_model.base
        k = self.num_candidates
        gen = torch.Generator(device=self._device)
        gen.manual_seed(self._base_seed * 100003 + self._step_counter * 997 + 17)
        x_init = torch.randn(
            (k, fp.action_num, fp.planner_params["action_len"], fp.planner_params["state_dim"]),
            generator=gen,
            device=self._device,
        )

        if k > 1:
            batch_inputs = inputs.repeat(k)
            batch_dyn = dyn_single.repeat(k, 1)
        else:
            batch_inputs = inputs
            batch_dyn = dyn_single

        t_net0 = time.perf_counter()
        # At cfg_weight == 1.0, u = 1.0 * u_cond + 0.0 * u_uncond = u_cond; skipping the unused unconditioned half
        # avoids wasted 2x batch compute while staying within float32 precision (<3e-5 m).
        effective_use_cfg = bool(self.use_cfg and abs(self.cfg_weight - 1.0) > 1e-6)
        outputs = self._dyn_model.forward_inference(
            batch_inputs,
            dynamics_condition=batch_dyn,
            use_cfg=effective_use_cfg,
            cfg_weight=self.cfg_weight,
            x_init=x_init,
        )  # (K, 1, 80, 4)
        if self._device == "cuda":
            torch.cuda.synchronize()
        net_ms = (time.perf_counter() - t_net0) * 1e3

        raw_np = outputs[:, 0].detach().cpu().numpy()  # (K, 80, 4)
        meas_vx = float(ego.dynamic_car_state.rear_axle_velocity_2d.x)

        if k == 1 or self.selector is None:
            chosen_idx = 0
            sel_diag = {
                "candidate_count": k,
                "chosen_index": 0,
                "selection_elapsed_ms": 0.0,
            }
        else:
            # Strict firewall: selector only gets peak_scale when conditioning_mode == "full_dyn"
            selector_scale = self._sim_peak_scale if self._conditioning_mode == "full_dyn" else None
            chosen_idx, sel_diag = self.selector.select(
                raw_outputs=raw_np,
                current_pose_global=(ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading),
                current_timestamp_us=int(ego.time_point.time_us),
                measured_vx_mps=meas_vx,
                prev_reference_global=self._prev_reference_global,
                peak_scale=selector_scale,
            )

        chosen_out = outputs[chosen_idx : chosen_idx + 1]  # (1, 1, 80, 4)
        states = self.outputs_to_trajectory(chosen_out, current_input.history.ego_states)
        traj = InterpolatedTrajectory(trajectory=states)
        self._prev_reference_global = trajectory_array(traj)

        total_ms = (time.perf_counter() - t_call0) * 1e3
        sel_diag.update(
            {
                "step_index": self._step_counter,
                "timestamp_us": int(ego.time_point.time_us),
                "measured_vx_mps": meas_vx,
                "measured_vy_mps": float(ego.dynamic_car_state.rear_axle_velocity_2d.y),
                "measured_yaw_rate_radps": float(ego.dynamic_car_state.angular_velocity),
                "network_inference_ms": float(net_ms),
                "total_planning_call_ms": float(total_ms),
            }
        )
        self.step_diagnostics.append(sel_diag)
        self._step_counter += 1
        return traj


def run_single_closed_loop_job(
    case_id: str,
    model_name: str,
    checkpoint_path: Path,
    num_candidates: int,
    seed: int,
    output_root: Path,
    cohort_manifest_path: Path | None = None,
) -> dict:
    cohort_manifest_path = cohort_manifest_path or (STAGE_ROOT / "config" / "cohort_manifest.json")
    manifest = json.loads(cohort_manifest_path.read_text())
    case = next(row for row in manifest["cases"] if row["case_id"] == case_id)
    assert sha256(REPO_ROOT / case["config"]) == case["config_sha256"]

    arm_name = f"{model_name}_k{num_candidates}"
    run_id = f"{case_id}_{arm_name}_seed{seed}"
    out = output_root / run_id
    if (out / "full_metrics.json").exists():
        return json.loads((out / "full_metrics.json").read_text())
    out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((REPO_ROOT / case["config"]).read_text())
    cfg["planner"]["seed"] = int(seed)
    cfg["project"]["checkpoint"] = str(checkpoint_path)
    cfg["project"]["results_dir"] = str(out)
    cfg_path = out / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    # Inspect conditioning_mode from checkpoint header to configure selector firewall
    ckpt_header = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cond_mode = ckpt_header.get("conditioning_mode", ckpt_header.get("config", {}).get("conditioning_mode", "none"))
    allow_scale = cond_mode == "full_dyn"

    road = load_geometry(case["episode_path"])
    selector = PhysicsCandidateSelector(road=road, allow_peak_scale=allow_scale) if num_candidates > 1 else None

    original_builder = runner.build_scenario
    original_planner_fn = runner.build_planner
    planner_holder: dict[str, AuditedDynamicsClosedLoopPlanner] = {}

    def build_scenario_hook(c):
        scenario, upstream = original_builder(c)
        override = c["ego_override"]
        apply_initial_speed_override(
            scenario,
            float(override["speed_mps"]),
            StateSE2(override["rear_axle_x_m"], override["rear_axle_y_m"], override["heading_rad"]),
        )
        return scenario, upstream

    def build_planner_hook(c, obstacle_enabled):
        p = c["planner"]
        pl = AuditedDynamicsClosedLoopPlanner(
            config_path=c["project"]["inference_config"],
            ckpt_path=None,
            dyn_ckpt_path=checkpoint_path,
            num_candidates=num_candidates,
            selector=selector,
            sim_peak_scale=float(c["simulation"]["ocd_internal_peak_scale"]),
            base_seed=int(p["seed"]),
            past_trajectory_sampling=TrajectorySampling(
                num_poses=int(p["past_poses"]), time_horizon=float(p["past_horizon_seconds"])
            ),
            future_trajectory_sampling=TrajectorySampling(
                num_poses=int(p["future_poses"]), time_horizon=float(p["future_horizon_seconds"])
            ),
            enable_ema=True,
            device=str(p["device"]),
            use_cfg=True,
            cfg_weight=float(p["cfg_weight"]),
            expected_obstacle=c["obstacle"] if obstacle_enabled else None,
        )
        planner_holder["planner"] = pl
        return pl

    runner.build_scenario = build_scenario_hook
    runner.build_planner = build_planner_fn = build_planner_hook
    start = time.monotonic()
    status = {
        "case_id": case_id,
        "model": arm_name,
        "base_model": model_name,
        "conditioning_mode": cond_mode,
        "num_candidates": num_candidates,
        "seed": seed,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "episode_id": case["episode_id"],
        "completed": False,
        "termination_reason": "exception",
    }
    try:
        runner.run(cfg_path)
        status.update(completed=True, termination_reason="nuPlan scenario time controller exhausted")
    finally:
        runner.build_scenario = original_builder
        runner.build_planner = original_planner_fn
        status["wall_seconds"] = time.monotonic() - start
        (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        if "planner" in planner_holder:
            (out / "step_diagnostics.json").write_text(
                json.dumps(planner_holder["planner"].step_diagnostics, indent=2) + "\n"
            )

    metrics = evaluate_run(out, case, output=False)
    diags = planner_holder["planner"].step_diagnostics if "planner" in planner_holder else []
    call_ms = [d["total_planning_call_ms"] for d in diags]
    net_ms = [d["network_inference_ms"] for d in diags]
    sel_ms = [d["selection_elapsed_ms"] for d in diags]
    metrics["timing_ms"] = {
        "mean_total_call_ms": float(np.mean(call_ms)) if call_ms else None,
        "p95_total_call_ms": float(np.percentile(call_ms, 95)) if call_ms else None,
        "mean_network_ms": float(np.mean(net_ms)) if net_ms else None,
        "mean_selection_ms": float(np.mean(sel_ms)) if sel_ms else None,
        "mean_safe_candidates": float(np.mean([d.get("safe_candidate_count", 0) for d in diags]))
        if num_candidates > 1 and diags
        else None,
    }
    metrics["case_metadata"] = case["metadata"]
    metrics["admitted_expert_maneuvers"] = case["admitted_expert_maneuvers"]
    (out / "full_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-candidates", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=STAGE_ROOT / "runs" / "closed_loop_v1")
    args = parser.parse_args()
    res = run_single_closed_loop_job(
        case_id=args.case,
        model_name=args.model_name,
        checkpoint_path=args.checkpoint,
        num_candidates=args.num_candidates,
        seed=args.seed,
        output_root=args.output_root,
    )
    print(
        json.dumps(
            {
                "case": args.case,
                "arm": f"{args.model_name}_k{args.num_candidates}",
                "seed": args.seed,
                "completion": res["actual"]["completion"],
                "collision": res["actual"]["collision"],
                "corridor_departure": res["actual"]["corridor_departure"],
                "drivable_departure": res["actual"]["drivable_departure"],
                "min_clearance_m": round(res["actual"]["minimum_body_clearance_m"], 3),
                "mean_call_ms": round(res["timing_ms"]["mean_total_call_ms"] or 0.0, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
