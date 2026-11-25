"""Apply frozen episode initial state, then reuse the stage-4 LQR/OCD runner."""
import argparse
import sys
from pathlib import Path

from flow_sft.bootstrap import REPO_ROOT

sys.path[:0] = [str(REPO_ROOT / "04_nuplan_static_obstacle"), str(REPO_ROOT / "05_nuplan_ocd_comparison")]
import run_three_lane_flow_ocd as runner
from run_comparison import apply_initial_speed_override
from nuplan.common.actor_state.state_representation import StateSE2

original_builder = runner.build_scenario


def build_episode_scenario(config):
    scenario, upstream = original_builder(config)
    override = config.get("ego_override")
    if override:
        pose = StateSE2(override["rear_axle_x_m"], override["rear_axle_y_m"], override["heading_rad"])
        apply_initial_speed_override(scenario, float(override["speed_mps"]), target_rear_axle_pose=pose)
    return scenario, upstream


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    runner.build_scenario = build_episode_scenario
    runner.run(args.config)
