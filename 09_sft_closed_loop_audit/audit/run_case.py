"""Unchanged stage-4 simulation with read-only planner/LQR diagnostic hooks."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

from . import ROOT, HERE, RUN_ROOT
sys.path[:0] = [str(ROOT / "04_nuplan_static_obstacle"), str(ROOT / "05_nuplan_ocd_comparison")]
import run_three_lane_flow_ocd as runner
from run_comparison import apply_initial_speed_override
from nuplan.common.actor_state.state_representation import StateSE2
from flow_sft.index import sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--model", choices=("official", "sft_nodyn"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=RUN_ROOT)
    args = parser.parse_args()
    manifest = json.loads((HERE / "config/case_manifest.json").read_text())
    case = next(row for row in manifest["cases"] if row["case_id"] == args.case)
    checkpoint = manifest["checkpoints"][args.model]
    assert sha256(ROOT / checkpoint["path"]) == checkpoint["sha256"]
    assert sha256(ROOT / case["config"]) == case["config_sha256"]
    run_id = f"{args.case}_{args.model}_seed{args.seed}"
    out = args.output_root / run_id
    if (out / "status.json").exists():
        raise RuntimeError(f"Preserving existing run; choose a fresh directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / case["config"]).read_text())
    config["planner"]["seed"] = args.seed
    config["project"]["checkpoint"] = str(ROOT / checkpoint["path"])
    config["project"]["results_dir"] = str(out)
    config_path = out / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    records, raw_outputs, neighbors, lqr_profiles = [], [], [], []
    original_builder = runner.build_scenario
    original_planner = runner.build_planner
    original_controller = runner.build_controller

    def build_scenario(config):
        scenario, upstream = original_builder(config)
        override = config["ego_override"]
        apply_initial_speed_override(scenario, override["speed_mps"], StateSE2(
            override["rear_axle_x_m"], override["rear_axle_y_m"], override["heading_rad"]))
        return scenario, upstream

    def build_planner(config, obstacle_enabled):
        planner = original_planner(config, obstacle_enabled)
        adapter = planner.planner_input_to_model_inputs
        convert = planner.outputs_to_trajectory

        def observe_input(planner_input):
            data = adapter(planner_input)
            ego = planner_input.history.current_state[0]
            fingerprints = {}
            for name, tensor in data.__dict__.items():
                if isinstance(tensor, torch.Tensor):
                    fingerprints[name] = hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()
            records.append({"timestamp_us": ego.time_point.time_us,
                            "query_pose": [ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading],
                            "query_vx": ego.dynamic_car_state.rear_axle_velocity_2d.x,
                            "input_fingerprints": fingerprints})
            neighbors.append(data.neighbor_past.detach().cpu().numpy()[0])
            return data

        def observe_output(outputs, history):
            raw_outputs.append(outputs.detach().cpu().numpy()[0, 0])
            return convert(outputs, history)

        planner.planner_input_to_model_inputs = observe_input
        planner.outputs_to_trajectory = observe_output
        return planner

    def build_controller(scenario, upstream):
        controller = original_controller(scenario, upstream)
        profile = controller._tracker._compute_reference_velocity_and_curvature_profile

        def observe_profile(iteration, trajectory):
            velocity, curvature = profile(iteration, trajectory)
            lqr_profiles.append({"timestamp_us": iteration.time_point.time_us,
                                 "target_velocity_mps": float(velocity), "curvature_radpm": curvature.tolist()})
            return velocity, curvature

        controller._tracker._compute_reference_velocity_and_curvature_profile = observe_profile
        return controller

    runner.build_scenario, runner.build_planner, runner.build_controller = build_scenario, build_planner, build_controller
    start = time.monotonic()
    status = {"case_id": args.case, "model": args.model, "seed": args.seed,
              "checkpoint": checkpoint, "episode_id": case["episode_id"], "completed": False,
              "termination_reason": "exception", "protocol_sha256": manifest["protocol_sha256"]}
    try:
        runner.run(config_path)
        status.update(completed=True, termination_reason="nuPlan scenario time controller exhausted")
    except Exception as error:
        status["error"] = repr(error)
        raise
    finally:
        status["wall_seconds"] = time.monotonic() - start
        (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        (out / "planner_queries.json").write_text(json.dumps(records) + "\n")
        (out / "lqr_profiles.json").write_text(json.dumps(lqr_profiles) + "\n")
        if raw_outputs:
            np.savez_compressed(out / "planner_outputs.npz", local_xy_cos_sin=np.stack(raw_outputs),
                                neighbor_past=np.stack(neighbors))


if __name__ == "__main__":
    main()
