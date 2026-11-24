# Expert dataset contract v2

## Hierarchy

```text
episode_id
  planning_sample_id
    solution_id
```

- `episode_id` identifies one scene, obstacle configuration, initial state,
  vehicle, OCD environment, and closed-loop execution configuration. Dataset
  train/validation/test splits must be grouped by this identifier.
- `planning_sample_id` identifies one complete planner input: timestamped ego
  history, tracked-object history, traffic lights, map, route, current measured
  dynamic state, and environment parameters. It is independent of maneuver.
- `solution_id` identifies one future expert reference for that exact planning
  input. Thus safe stop and passing can coexist under one planning sample.
- `rollout_id` is an audit container for one maneuver executed through LQR+OCD;
  it is not a training-sample identity.

## Planner input and dynamics

Each retained planning sample stores the full 2 s nuPlan history used to
reconstruct Flow Planner inputs, including ego states, tracked objects, traffic
lights, map name, and route roadblocks. The current dynamics condition contains
longitudinal velocity, lateral velocity, yaw rate, tire steering angle, and the
OCD MF5.2 internal peak scale. The latter is not called a calibrated friction
coefficient.

Coordinates use the rear axle as reference. Global values use the nuPlan map
frame. Local trajectory values use the query rear-axle frame with `x` forward,
`y` left, radians, metres, seconds, and SI derivatives.

## Expert reference solution

`reference_solutions.npz` stores an 8 s future reference at 0.1 s spacing. Each
point contains:

1. relative time;
2. rear-axle x and y;
3. heading;
4. speed;
5. reference longitudinal acceleration;
6. reference tire steering angle;
7. reference yaw rate.

Acceleration, steering, and yaw rate are expert prediction/reference values,
not measured closed-loop states. Global and query-local copies are retained.

## Validation and admission

The actual LQR+OCD trajectory is stored separately in
`executed_trajectory.npz`. A rollout is admitted only when it is collision-free,
remains on road, completes its declared stop/pass behavior, and passes actual
side classification. Optimizer feasibility alone is insufficient.

Only fresh successful solves create solutions. Failed-solve reference reuse is
not duplicated. Successful replans are retained at 0.5 s spacing, with the first
and last successful solve always kept. Within the same planning input,
near-identical references are deduplicated using position, heading, and speed
RMS thresholds; rejected and duplicate records remain auditable.

## Provenance

Episode and rollout manifests record source scenario, obstacle override, vehicle
and environment configuration, code revision, solver configuration and timing,
interface chain, sampling policy, closed-loop metrics, and rejection reasons.
