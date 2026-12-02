"""Stage 12 Closed-Loop Runner combining Fast Map Cache + DynamicsFlowPlanner + Batch Nonlinear Rollout Verifier."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

from .bootstrap import REPO_ROOT, STAGE11_ROOT, STAGE12_ROOT

import numpy as np
import torch
import yaml
from .fast_adapter import CachedMapObservationAdapter
from .selector_v2 import RolloutCandidateSelector

for _p in (REPO_ROOT / "04_nuplan_static_obstacle", REPO_ROOT / "05_nuplan_ocd_comparison"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_three_lane_flow_ocd as runner  # noqa: E402
from run_comparison import apply_initial_speed_override  # noqa: E402
from run_experiment import AuditedFlowPlanner, InterpolatedTrajectory, trajectory_array  # noqa: E402
from flow_planner.model.model_utils.traj_tool import assemble_actions  # noqa: E402
from nuplan.common.actor_state.state_representation import Point2D, StateSE2  # noqa: E402
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput  # noqa: E402
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling  # noqa: E402
from audit.geometry import load_geometry  # noqa: E402
from audit.metrics import evaluate_run  # noqa: E402
from dyn_sft.model import load_dyn_inference_checkpoint  # noqa: E402
from flow_sft.index import sha256  # noqa: E402


class FastRolloutVerifiedFlowPlanner(AuditedFlowPlanner):
    """Real-time capable planner with CachedMapObservationAdapter + K=8 Nonlinear Rollout Verifier."""

    def __init__(
        self,
        *args,
        dyn_ckpt_path: Path,
        num_candidates: int = 8,
        selector: RolloutCandidateSelector | None = None,
        sim_peak_scale: float = 1.0,
        base_seed: int = 0,
        initial_xy: tuple[float, float] = (0.0, 0.0),
        use_fast_map_cache: bool = True,
        **kwargs,
    ):
        kwargs["ckpt_path"] = None
        super().__init__(*args, **kwargs)
        self._dyn_ckpt_path = Path(dyn_ckpt_path)
        self.num_candidates = int(num_candidates)
        self.selector = selector
        self._sim_peak_scale = float(sim_peak_scale)
        self._base_seed = int(base_seed)
        self._initial_xy = initial_xy
        self._use_fast_map_cache = bool(use_fast_map_cache)
        self._fast_adapter: CachedMapObservationAdapter | None = None
        self._dyn_model = None
        self._conditioning_mode = "none"
        self._step_counter = 0
        self._prev_reference_global: np.ndarray | None = None
        self.step_diagnostics: list[dict] = []

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._map_api = initialization.map_api
        self._route_roadblock_ids = initialization.route_roadblock_ids
        self._initialization = initialization
        self._dyn_model, meta = load_dyn_inference_checkpoint(self._dyn_ckpt_path, device=self._device)
        self._conditioning_mode = meta["conditioning_mode"]
        if self._use_fast_map_cache:
            self._fast_adapter = CachedMapObservationAdapter(
                map_api=self._map_api,
                initial_point=Point2D(float(self._initial_xy[0]), float(self._initial_xy[1])),
                patch_radius_m=400.0,
                query_radius_m=100.0,
            )
        self._step_counter = 0
        self._prev_reference_global = None
        self.step_diagnostics = []

    def _build_live_dynamics_vector(self, ego) -> tuple[torch.Tensor, dict]:
        vx = float(ego.dynamic_car_state.rear_axle_velocity_2d.x)
        vy = float(ego.dynamic_car_state.rear_axle_velocity_2d.y)
        yaw_rate = float(ego.dynamic_car_state.angular_velocity)
        steer = float(ego.tire_steering_angle)
        scale_val = self._sim_peak_scale if self._conditioning_mode == "full_dyn" else 0.0
        tensor = torch.tensor([[vx, vy, yaw_rate, steer, scale_val]], dtype=torch.float32, device=self._device)
        state_dict = {
            "vx_mps": vx,
            "vy_rear_mps": vy,
            "yaw_rate_radps": yaw_rate,
            "steering_rad": steer,
        }
        return tensor, state_dict

    def compute_planner_trajectory(self, current_input: PlannerInput):
        t_call0 = time.perf_counter()

        t_adap0 = time.perf_counter()
        if self._fast_adapter is not None:
            inputs = self._fast_adapter.adapt_to_sample(
                current_input.history,
                list(current_input.traffic_light_data),
                self._route_roadblock_ids,
                device=self._device,
            )
        else:
            inputs = self.planner_input_to_model_inputs(current_input)
        adapter_ms = (time.perf_counter() - t_adap0) * 1e3

        ego = current_input.history.ego_states[-1]
        dyn_single, live_state = self._build_live_dynamics_vector(ego)

        fp = self._dyn_model.base
        k = self.num_candidates
        gen = torch.Generator(device=self._device)
        gen.manual_seed(self._base_seed * 100003 + self._step_counter * 997 + 17)
        x_init = torch.randn(
            (k, fp.action_num, fp.planner_params["action_len"], fp.planner_params["state_dim"]),
            generator=gen,
            device=self._device,
        )

        t_net0 = time.perf_counter()
        effective_use_cfg = bool(self.use_cfg and abs(self.cfg_weight - 1.0) > 1e-6)
        with torch.inference_mode():
            if k > 1 and not effective_use_cfg:
                # Encode identical scene observation once (B=1) and expand context to K candidates
                cfg_flags1 = torch.ones((1,), dtype=torch.int32, device=fp.device)
                model_inputs, _ = fp.prepare_model_input(cfg_flags1, inputs, False, is_training=False)
                enc_out = fp.encoder(**fp.extract_encoder_inputs(model_inputs))
                dec1 = fp.extract_decoder_inputs(enc_out, model_inputs)

                def _expand_k(val):
                    if val is None:
                        return None
                    if isinstance(val, torch.Tensor):
                        return val.expand(k, *([-1] * (val.ndim - 1))).contiguous()
                    if isinstance(val, (list, tuple)):
                        return type(val)(_expand_k(v) for v in val)
                    return val

                deck = {key: _expand_k(v) for key, v in dec1.items()}
                dynk = dyn_single.expand(k, -1).contiguous()

                def _dec_fn(x, t, **extra):
                    return self._dyn_model.decode_with_dynamics(
                        x, t, raw_dyn=dynk, is_training=False, use_cfg_doubled=False, **extra
                    )

                sample = fp.flow_ode.generate(x_init, _dec_fn, fp._model_type, use_cfg=False, **deck)
                sample = assemble_actions(
                    sample,
                    fp.planner_params["future_len"],
                    fp.planner_params["action_len"],
                    fp.planner_params["action_overlap"],
                    fp.planner_params["state_dim"],
                    fp.assemble_method,
                )
                outputs = fp.data_processor.state_postprocess(sample)
            else:
                batch_inputs = inputs.repeat(k) if k > 1 else inputs
                batch_dyn = dyn_single.repeat(k, 1) if k > 1 else dyn_single
                outputs = self._dyn_model.forward_inference(
                    batch_inputs,
                    dynamics_condition=batch_dyn,
                    use_cfg=effective_use_cfg,
                    cfg_weight=self.cfg_weight,
                    x_init=x_init,
                )
            if self._device == "cuda":
                torch.cuda.synchronize()
        net_ms = (time.perf_counter() - t_net0) * 1e3

        raw_np = outputs[:, 0].detach().cpu().numpy()
        if k == 1 or self.selector is None:
            chosen_idx = 0
            sel_diag = {"candidate_count": k, "chosen_index": 0, "selection_elapsed_ms": 0.0, "rollout_physics_ms": 0.0}
        else:
            selector_scale = self._sim_peak_scale if self._conditioning_mode == "full_dyn" else None
            chosen_idx, sel_diag = self.selector.select(
                raw_outputs=raw_np,
                current_pose_global=(ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading),
                current_timestamp_us=int(ego.time_point.time_us),
                initial_ego_state=live_state,
                prev_reference_global=self._prev_reference_global,
                peak_scale=selector_scale,
            )

        chosen_out = outputs[chosen_idx : chosen_idx + 1]
        states = self.outputs_to_trajectory(chosen_out, current_input.history.ego_states)
        traj = InterpolatedTrajectory(trajectory=states)
        self._prev_reference_global = trajectory_array(traj)

        # Populate `input_audit` compatibility record expected by `run_three_lane_flow_ocd.py`
        self.input_audit.append(
            {
                "iteration": current_input.iteration.index,
                "timestamp_us": current_input.iteration.time_point.time_us,
                "obstacle_agent_slot": 0,
            }
        )

        total_ms = (time.perf_counter() - t_call0) * 1e3
        sel_diag.update(
            {
                "step_index": self._step_counter,
                "timestamp_us": int(ego.time_point.time_us),
                "adapter_ms": float(adapter_ms),
                "network_inference_ms": float(net_ms),
                "total_planning_call_ms": float(total_ms),
            }
        )
        self.step_diagnostics.append(sel_diag)
        self._step_counter += 1
        return traj


def run_stage12_job(
    case_id: str,
    model_name: str,
    checkpoint_path: Path,
    num_candidates: int,
    seed: int,
    output_root: Path,
    cohort_manifest_path: Path | None = None,
) -> dict:
    cohort_manifest_path = cohort_manifest_path or (STAGE11_ROOT / "config" / "cohort_manifest.json")
    manifest = json.loads(cohort_manifest_path.read_text())
    case = next(row for row in manifest["cases"] if row["case_id"] == case_id)
    assert sha256(REPO_ROOT / case["config"]) == case["config_sha256"]

    arm_name = f"{model_name}_rollout_k{num_candidates}"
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

    ckpt_header = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cond_mode = ckpt_header.get("conditioning_mode", ckpt_header.get("config", {}).get("conditioning_mode", "none"))
    allow_scale = cond_mode == "full_dyn"

    road = load_geometry(case["episode_path"])
    selector = RolloutCandidateSelector(road=road, allow_peak_scale=allow_scale) if num_candidates > 1 else None
    init_xy = (float(cfg["ego_override"]["rear_axle_x_m"]), float(cfg["ego_override"]["rear_axle_y_m"]))

    original_builder = runner.build_scenario
    original_planner_fn = runner.build_planner
    planner_holder: dict[str, FastRolloutVerifiedFlowPlanner] = {}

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
        pl = FastRolloutVerifiedFlowPlanner(
            config_path=c["project"]["inference_config"],
            ckpt_path=None,
            dyn_ckpt_path=checkpoint_path,
            num_candidates=num_candidates,
            selector=selector,
            sim_peak_scale=float(c["simulation"]["ocd_internal_peak_scale"]),
            base_seed=int(p["seed"]),
            initial_xy=init_xy,
            use_fast_map_cache=True,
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
    runner.build_planner = build_planner_hook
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
    # Drop step 0 CUDA kernel warmup spike when reporting steady-state online median/P95 alongside full mean
    steady = diags[2:] if len(diags) > 2 else diags
    metrics["timing_ms"] = {
        "mean_total_call_ms": float(np.mean([d["total_planning_call_ms"] for d in diags])) if diags else None,
        "steady_median_call_ms": float(np.median([d["total_planning_call_ms"] for d in steady])) if steady else None,
        "steady_p95_call_ms": float(np.percentile([d["total_planning_call_ms"] for d in steady], 95)) if steady else None,
        "mean_adapter_ms": float(np.mean([d["adapter_ms"] for d in steady])) if steady else None,
        "mean_network_ms": float(np.mean([d["network_inference_ms"] for d in steady])) if steady else None,
        "mean_rollout_physics_ms": float(np.mean([d.get("rollout_physics_ms", 0.0) for d in steady])) if steady else None,
        "mean_selection_ms": float(np.mean([d["selection_elapsed_ms"] for d in steady])) if steady else None,
        "mean_feasible_candidates": float(np.mean([d.get("feasible_candidate_count", 0) for d in diags])) if diags else None,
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
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=STAGE12_ROOT / "runs" / "closed_loop_v2")
    args = parser.parse_args()
    res = run_stage12_job(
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
                "arm": f"{args.model_name}_rollout_k{args.num_candidates}",
                "seed": args.seed,
                "completion": res["actual"]["completion"],
                "collision": res["actual"]["collision"],
                "corridor_departure": res["actual"]["corridor_departure"],
                "drivable_departure": res["actual"]["drivable_departure"],
                "final_speed_mps": round(res["actual"]["final_speed_mps"], 2),
                "steady_median_ms": round(res["timing_ms"]["steady_median_call_ms"] or 0.0, 2),
                "steady_p95_ms": round(res["timing_ms"]["steady_p95_call_ms"] or 0.0, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
