"""Run exactly the old chain, with an optional local pose time reparameterization."""
import argparse
import hashlib
import time
import numpy as np
import torch
import yaml
from . import ROOT, HERE, RUNS, read_json, write_json
from .prepare import check_manifest
from .bridge import convert
from .random_stream import OrdinalNoise
from audit.run_case import runner, apply_initial_speed_override, StateSE2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--disabled', action='store_true')
    args = parser.parse_args()
    manifest = check_manifest()
    protocol = read_json(HERE / 'config/protocol.json')
    case = next(c for c in manifest['cases'] if c['case_id'] == args.case)
    assert args.seed in protocol['seeds']
    arm = 'disabled' if args.disabled else 'timed'
    out = RUNS / f'{args.case}_{arm}_seed{args.seed}'
    if (out / 'status.json').exists():
        raise RuntimeError(f'Preserving existing run: {out}')
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / case['config']).read_text())
    config['project']['checkpoint'] = str(ROOT / manifest['checkpoint']['path'])
    config['project']['results_dir'] = str(out)
    config['planner']['seed'] = args.seed
    path = out / 'config.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    original_scenario, original_planner, original_controller = runner.build_scenario, runner.build_planner, runner.build_controller
    records, raw_outputs, modified_outputs, lqr_profiles, timings, stream_records = [], [], [], [], [], []

    def build_scenario(config):
        scenario, upstream = original_scenario(config)
        override = config['ego_override']
        apply_initial_speed_override(scenario, override['speed_mps'], StateSE2(
            override['rear_axle_x_m'], override['rear_axle_y_m'], override['heading_rad']))
        return scenario, upstream

    def build_planner(config, obstacle_enabled):
        planner = original_planner(config, obstacle_enabled)
        adapter, infer = planner.planner_input_to_model_inputs, planner.core.inference
        private_stream = None

        def observe_input(planner_input):
            data = adapter(planner_input)
            ego = planner_input.history.current_state[0]
            fingerprints = {name: hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()
                            for name, tensor in data.__dict__.items() if isinstance(tensor, torch.Tensor)}
            records.append({'timestamp_us': ego.time_point.time_us,
                            'query_pose': [ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading],
                            'query_vx': ego.dynamic_car_state.rear_axle_velocity_2d.x,
                            'input_fingerprints': fingerprints})
            return data

        def isolated_inference(model, *values, **kwargs):
            nonlocal private_stream
            if private_stream is None:
                private_stream = OrdinalNoise(model)
            ordinal = len(raw_outputs)
            output = private_stream.call(ordinal, infer, model, *values, **kwargs)
            stream_records.append(private_stream.records[-1])
            return output

        def output_boundary(outputs, history):
            raw = outputs.detach().cpu().numpy()[0, 0]
            raw_outputs.append(raw)
            states, diagnostic, modified = convert(raw, history, protocol['algorithm'], not args.disabled)
            diagnostic.update(ordinal=len(raw_outputs) - 1, timestamp_us=history[-1].time_point.time_us)
            timings.append(diagnostic)
            modified_outputs.append(modified)
            return states

        planner.planner_input_to_model_inputs = observe_input
        planner.core.inference = isolated_inference
        planner.outputs_to_trajectory = output_boundary
        return planner

    def build_controller(scenario, upstream):
        controller = original_controller(scenario, upstream)
        profile = controller._tracker._compute_reference_velocity_and_curvature_profile

        def observe_profile(iteration, trajectory):
            velocity, curvature = profile(iteration, trajectory)
            lqr_profiles.append({'timestamp_us': iteration.time_point.time_us,
                                 'target_velocity_mps': float(velocity), 'curvature_radpm': curvature.tolist()})
            return velocity, curvature

        controller._tracker._compute_reference_velocity_and_curvature_profile = observe_profile
        return controller

    runner.build_scenario, runner.build_planner, runner.build_controller = build_scenario, build_planner, build_controller
    start = time.monotonic()
    status = {'case_id': args.case, 'model': 'sft_nodyn_' + arm, 'seed': args.seed,
              'checkpoint': manifest['checkpoint'], 'episode_id': case['episode_id'],
              'completed': False, 'termination_reason': 'exception',
              'evaluation_protocol_sha256': manifest['evaluation_protocol_sha256'],
              'intervention_protocol_sha256': manifest['frozen_files_sha256']['10_sft_reference_timing/config/protocol.json'],
              'intervention': not args.disabled}
    try:
        runner.run(path)
        status.update(completed=True, termination_reason='nuPlan scenario time controller exhausted')
    except Exception as error:
        status['error'] = repr(error)
        raise
    finally:
        status['wall_seconds'] = time.monotonic() - start
        write_json(out / 'status.json', status)
        write_json(out / 'planner_queries.json', records)
        write_json(out / 'lqr_profiles.json', lqr_profiles)
        write_json(out / 'timing_diagnostics.json', timings)
        write_json(out / 'ordinal_noise.json', stream_records)
        if raw_outputs:
            np.savez_compressed(out / 'planner_outputs.npz', local_xy_cos_sin=np.stack(raw_outputs),
                                corrected_local_xy_heading=np.stack(modified_outputs))


if __name__ == '__main__':
    main()
