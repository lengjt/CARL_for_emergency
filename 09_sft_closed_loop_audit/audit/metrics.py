"""Whole-rollout body geometry and time-aligned reference/execution diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import HERE, ROOT
from .geometry import angle, load_geometry


def read_csv(path):
    with Path(path).open() as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def first_time(times, mask):
    indices = np.flatnonzero(mask)
    return float(times[indices[0]]) if len(indices) else None


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values)**2))) if len(values) else None


def command_elapsed_time(row, initial_timestamp_us):
    return float((row['timestamp_us']-initial_timestamp_us)*1e-6-row['control_period_s'])


def trajectory_kinematics(poses, times):
    xy_velocity = np.gradient(poses[:, :2], times, axis=0)
    speed = np.linalg.norm(xy_velocity, axis=-1)
    yaw_rate = np.gradient(np.unwrap(poses[:, 2]), times)
    curvature = np.divide(yaw_rate, speed, out=np.zeros_like(speed), where=speed > .2)
    return speed, curvature, speed**2 * curvature


def classify_completion(times, speeds, final_progress, obstacle_progress, pass_threshold, safe, rules):
    settled=speeds[times >= times[-1]-rules['stop_final_window_s']]
    stop=bool(speeds.min()<rules['stop_min_speed_mps'] and settled.max()<rules['stop_final_speed_mps']
              and final_progress<obstacle_progress)
    passed=bool(final_progress>=pass_threshold)
    label='safe_stop' if safe and stop else ('completed_pass' if safe and passed else 'incomplete')
    return label,stop,passed


def evaluate_run(run_dir, case, output=True):
    run_dir = Path(run_dir)
    raw = run_dir / "obstacle"
    ego = read_csv(raw / "ego_states.csv")
    ocd = read_csv(raw / "ocd_states_controls.csv")
    refs = np.load(raw / "reference_trajectories_global.npz")["trajectories"]
    status = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {}
    old = json.loads((raw / "summary.json").read_text())
    road = load_geometry(case["episode_path"])
    protocol = json.loads((HERE / "config/protocol.json").read_text())
    times = np.array([r["time_s"] for r in ego])
    poses_global = np.array([[r["rear_axle_x_m"], r["rear_axle_y_m"], r["heading_rad"]] for r in ego])
    poses = road.local_poses(poses_global)
    checks = [road.check(pose) for pose in poses]
    dense_time = np.unique(np.r_[np.arange(times[0], times[-1], protocol["geometry"]["actual_interpolation_dt_s"]), times])
    dense_pose = np.stack([np.interp(dense_time, times, poses[:, 0]), np.interp(dense_time, times, poses[:, 1]),
                           np.interp(dense_time, times, np.unwrap(poses[:, 2]))], axis=-1)
    dense = [road.check(pose, margins=False) for pose in dense_pose]
    mask = lambda name: np.array([r[name] for r in dense], dtype=bool)
    unsafe = {name: bool(mask(name).any()) for name in ("collision", "drivable_departure", "corridor_departure")}
    unknown = int((~mask("coverage_known")).sum())
    speeds = np.array([r["speed_mps"] for r in ego])
    stop = protocol["completion"]
    pass_threshold = road.obstacle_pose[0] + (5.176 + road.episode["obstacles"][0]["length_m"]) / 2 + stop["pass_extra_buffer_m"]
    finite_count = int(sum(not np.isfinite(v) for rows in (ego, ocd) for row in rows for v in row.values()))
    finite_count += int((~np.isfinite(refs)).sum())
    safe = not any(unsafe.values()) and unknown == 0 and finite_count == 0
    completion,stop_candidate,pass_candidate=classify_completion(times,speeds,poses[-1,0],road.obstacle_pose[0],pass_threshold,safe,stop)
    reference_rows, track_position, track_heading = [], [], []
    local_refs = road.local_poses(refs[..., 1:4])
    previous = None
    # Reference evaluation is kept separate from actually executed body geometry.
    for index, reference in enumerate(refs):
        t = (reference[:, 0] - reference[0, 0]) * 1e-6
        geometry = [road.check(pose, margins=False) for pose in local_refs[index]]
        velocity, curvature, lat_acc = trajectory_kinematics(local_refs[index], t)
        row = {
            "time_s": float(times[index]), "timestamp_us": int(reference[0, 0]),
            "collision": any(r["collision"] for r in geometry),
            "drivable_departure": any(r["drivable_departure"] for r in geometry),
            "corridor_departure": any(r["corridor_departure"] for r in geometry),
            "coverage_unknown_points": sum(not r["coverage_known"] for r in geometry),
            "min_clearance_m": min(r["clearance_m"] for r in geometry),
            "first_segment_speed_mps": float(np.linalg.norm(local_refs[index, 1, :2]-local_refs[index, 0, :2]) / (t[1]-t[0])),
            "near_1s_max_speed_mps": float(velocity[t <= 1.0].max()),
            "near_1s_max_abs_curvature_radpm": float(np.abs(curvature[t <= 1.0]).max()),
            "near_1s_max_abs_kinematic_lateral_accel_mps2": float(np.abs(lat_acc[t <= 1.0]).max()),
            "near_1s_min_clearance_m": min(r["clearance_m"] for r, offset in zip(geometry,t) if offset <= 1.0),
            "reference_start_speed_mps": float(reference[0,4]),
            "stored_speed_first_future_mps": float(reference[1,4]),
            "end_lateral_position_m": float(local_refs[index,-1,1]),
            "aligned_replan_rms_m": None, "aligned_replan_heading_rms_rad": None,
        }
        row['first_collision_offset_s']=first_time(t,[r['collision'] for r in geometry])
        row['first_drivable_departure_offset_s']=first_time(t,[r['drivable_departure'] for r in geometry])
        row['first_corridor_departure_offset_s']=first_time(t,[r['corridor_departure'] for r in geometry])
        center_x=local_refs[index,:,0]+1.461*np.cos(local_refs[index,:,2])
        center_y=local_refs[index,:,1]+1.461*np.sin(local_refs[index,:,2])
        closest=int(np.argmin(np.abs(center_x-road.obstacle_pose[0])))
        offset=float(center_y[closest]-road.obstacle_pose[1])
        lateral_clearance=(2.297+road.episode['obstacles'][0]['width_m'])/2
        row['offset_at_obstacle_m']=offset
        row['mode']='stop_short' if center_x.max()<road.obstacle_pose[0] else ('left' if offset>lateral_clearance else ('right' if offset < -lateral_clearance else 'center_ambiguous'))
        row['max_abs_curvature_radpm']=float(np.abs(curvature).max())
        row['min_speed_mps']=float(velocity.min())
        row['max_speed_mps']=float(velocity.max())
        row['near_3s_collision']=any(r['collision'] for r,offset in zip(geometry,t) if offset<=3.)
        if previous is not None:
            # Compare plans at identical absolute future timestamps, not at index-relative times.
            query = reference[reference[:,0] <= reference[0,0] + 3e6]
            query = query[query[:,0] <= previous[-1,0]]
            old_xy = np.stack([np.interp(query[:,0], previous[:,0], previous[:,axis]) for axis in (1,2)],axis=-1)
            old_h = np.interp(query[:,0], previous[:,0], np.unwrap(previous[:,3]))
            row["aligned_replan_rms_m"] = rms(np.linalg.norm(query[:,1:3]-old_xy,axis=-1))
            row["aligned_replan_heading_rms_rad"] = rms(angle(query[:,3]-old_h))
        previous = reference
        if index + 1 < len(ego):
            next_timestamp = ego[index+1]["timestamp_us"]
            target_xy = np.array([np.interp(next_timestamp, reference[:,0], reference[:,axis]) for axis in (1,2)])
            target_h = np.interp(next_timestamp, reference[:,0], np.unwrap(reference[:,3]))
            position_error = float(np.linalg.norm(poses_global[index+1,:2] - target_xy))
            heading_error = float(angle(poses_global[index+1,2]-target_h))
            track_position.append(position_error);track_heading.append(heading_error)
            row.update(tracking_next_position_error_m=position_error, tracking_next_heading_error_rad=heading_error)
        reference_rows.append(row)

    vehicle = json.loads((ROOT / "02_extreme_avoidance/configs/vehicle.json").read_text())
    angle_max = vehicle["ocd_parameters"]["steering_actuator.angle_max_rad"]
    tol = protocol["diagnostic_markers"]["saturation_relative_tolerance"]
    saturation, aligned = [], []
    for index, row in enumerate(ego):
        aligned.append({"actual": {**row, **checks[index]}, "reference": reference_rows[index]})
    for index, row in enumerate(ocd):
        current = ego[index]
        period = row["control_period_s"]
        unbounded_steering = current["tire_steering_angle_rad"] + row["lqr_steering_rate_command_radps"]*period
        steer_clipped = abs(unbounded_steering-row["steering_request_rad"]) > 1e-6
        force_clipped = abs(row["force_request_raw_N"]-row["force_request_clipped_N"]) > 1e-3
        at_steer_limit = abs(row["steering_actual_rad"]) >= angle_max*(1-tol)
        force_bound = vehicle["execution"]["max_brake_force_N"] if row["force_executed_N"] < 0 else vehicle["execution"]["max_drive_force_N"]
        saturation.append({"timestamp_us": int(row["timestamp_us"]), "time_s": float((row["timestamp_us"]-ego[0]["timestamp_us"])*1e-6),
                           "command_time_s":command_elapsed_time(row,ego[0]['timestamp_us']),
                           "unbounded_steering_request_rad": unbounded_steering, "steering_clipped": steer_clipped,
                           "force_clipped": force_clipped, "steering_at_limit": at_steer_limit,
                           "force_at_limit": abs(row["force_executed_N"]) >= force_bound*(1-tol),
                           "steering_tracking_gap_rad": row["steering_actual_rad"]-row["steering_applied_request_rad"],
                           "force_tracking_gap_N": row["force_executed_N"]-row["force_applied_request_N"]})

    markers = protocol["diagnostic_markers"]
    event_times = {name: first_time(dense_time, mask(name)) for name in unsafe}
    event_times.update({
        "lateral_speed_gt_1mps": first_time(times, np.abs([r["rear_axle_vy_mps"] for r in ego])>markers["lateral_speed_mps"]),
        "yaw_rate_gt_0p5radps": first_time(times,np.abs([r["yaw_rate_radps"] for r in ego])>markers["yaw_rate_radps"]),
        "tracking_error_gt_1m": first_time(times[1:],np.asarray(track_position)>markers["tracking_position_error_m"]),
        "steering_clipped": next((r["command_time_s"] for r in saturation if r["steering_clipped"]),None),
        "force_clipped": next((r["command_time_s"] for r in saturation if r["force_clipped"]),None),
        "steering_clipped_response_observed": next((r["time_s"] for r in saturation if r["steering_clipped"]),None),
        "force_clipped_response_observed": next((r["time_s"] for r in saturation if r["force_clipped"]),None),
        "reference_collision": next((r["time_s"] for r in reference_rows if r["collision"]),None),
        "reference_drivable_departure": next((r["time_s"] for r in reference_rows if r["drivable_departure"]),None),
        "replan_jump_gt_2m": next((r["time_s"] for r in reference_rows if r["aligned_replan_rms_m"] is not None and r["aligned_replan_rms_m"]>markers["plan_change_rms_m"]),None),
    })
    result = {
        "protocol": protocol["version"], "metrics_schema":3, "case_id": case["case_id"], "episode_id": case["episode_id"],
        "model": status.get("model", "legacy"), "seed": status.get("seed",0),
        "actual": {**unsafe, "completion": completion, "stop_candidate": stop_candidate, "pass_candidate": pass_candidate,
                   "coverage_unknown_samples": unknown, "minimum_body_clearance_m": min(r["clearance_m"] for r in dense),
                   "final_speed_mps": float(speeds[-1]), "final_pose_local": poses[-1].tolist(),
                   "max_abs_lateral_velocity_mps": max(abs(r["rear_axle_vy_mps"]) for r in ego),
                   "max_abs_yaw_rate_radps": max(abs(r["yaw_rate_radps"]) for r in ego),
                   "max_abs_steering_rad": max(abs(r["tire_steering_angle_rad"]) for r in ego),
                   "final_state": ego[-1], "tracking_position_rmse_m": rms(track_position), "tracking_heading_rmse_rad": rms(track_heading),
                   "collision_observed_at_control_samples": any(r["collision"] for r in checks),
                   "drivable_departure_observed_at_control_samples": any(r["drivable_departure"] for r in checks),
                   "corridor_departure_observed_at_control_samples": any(r["corridor_departure"] for r in checks)},
        "actuators": {key+"_count": sum(r[key] for r in saturation) for key in ("steering_clipped", "force_clipped", "steering_at_limit", "force_at_limit")},
        "reference": {"planner_calls": len(refs), "collision_plan_count": sum(r["collision"] for r in reference_rows),
                      "drivable_departure_plan_count": sum(r["drivable_departure"] for r in reference_rows),
                      "corridor_departure_plan_count": sum(r["corridor_departure"] for r in reference_rows),
                      "coverage_unknown_point_count": sum(r["coverage_unknown_points"] for r in reference_rows),
                      "first_plan": reference_rows[0], "max_replan_rms_m": max(r["aligned_replan_rms_m"] or 0 for r in reference_rows),
                      "mode_switch_count":sum(a['mode']!=b['mode'] for a,b in zip(reference_rows[:-1],reference_rows[1:]))},
        "first_events_s": event_times,
        "rollout": {"duration_s": float(times[-1]), "frames": len(ego), "control_steps": len(ocd),
                    "wall_seconds": status.get("wall_seconds",old["wall_seconds"]), "termination_reason": status.get("termination_reason","legacy scenario exhaustion"),
                    "nonfinite_values": finite_count, "timestamp_order_errors": int((np.diff(times)<=0).sum()),
                    "max_abs_physics_time_quantization_error_s": max(abs(r["time_quantization_error_s"]) for r in ocd)},
        "geometry_audit": road.audit,
        "legacy": {key: old.get(key) for key in ("first_obstacle_collision_time_s", "first_three_lane_departure_before_pass_time_s",
                   "minimum_three_lane_margin_before_pass_m", "minimum_speed_mps", "final_speed_mps")},
        "result_directory": str(run_dir),
    }
    result["actuators"]["control_steps_denominator"] = len(ocd)
    if output:
        (run_dir / "full_metrics.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        (run_dir / "aligned_diagnostics.json").write_text(json.dumps({"planning_and_actual":aligned,"actuators":saturation,"ocd":ocd})+"\n")
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--case",required=True)
    args=parser.parse_args()
    cases=json.loads((HERE/"config/case_manifest.json").read_text())["cases"]
    result=evaluate_run(args.run_dir,next(c for c in cases if c["case_id"]==args.case))
    print(json.dumps({"actual":result["actual"],"events":result["first_events_s"]},indent=2))


if __name__=="__main__":main()
