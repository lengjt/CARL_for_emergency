"""Use the original nuPlan conversion for both arms; modify only local poses."""
import numpy as np
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from .retime import retime_poses


def convert(raw, history, parameters, enabled):
    raw = np.asarray(raw, dtype=np.float64)
    poses = np.c_[raw[:, :2], np.arctan2(raw[:, 3], raw[:, 2])]
    velocity = history[-1].dynamic_car_state.rear_axle_velocity_2d
    modified, diagnostic = retime_poses(poses, velocity.x, velocity.y, parameters, enabled)
    states = transform_predictions_to_states(modified, history, parameters['horizon_seconds'], parameters['dt_seconds'])
    return states, diagnostic, modified
