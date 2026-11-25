# Expert dataset collection baseline

This report freezes the expert-data collection stage before supervised
fine-tuning work starts. Generated trajectory arrays and raw closed-loop logs
remain under `outputs/` and are intentionally excluded from normal Git. Their
identities and selection policy are fixed by `DATASET_BASELINE.json`.

## Validated three-lane collections

| Dataset | MF52 peak scales | Episodes | Rollouts | Admitted rollouts | Accepted references |
|---|---|---:|---:|---:|---:|
| `three_lane_scale_v1` | 0.7, 0.85, 1.0 | 180 | 540 | 372 | 6722 |
| `three_lane_low_adhesion_v1` | 0.3, 0.4, 0.5, 0.6 | 240 | 720 | 437 | 7620 |

The scale is the relative OCD MF52 peak-scaling parameter and is not presented
as a calibrated physical friction coefficient. Together the two collections
cover 0.3 through 0.7 at 0.1 increments, plus 0.85 and 1.0.

Both scans contain the same four initial speeds (8, 10, 12.5 and 15 m/s), three
initial lanes, three core obstacle distances, six center-lane lateral offsets,
and independent safe-stop, left-pass and right-pass candidates. Every admitted
label was executed through the unchanged nuPlan LQR and OCD chain.

## Low-adhesion audit

- Contract verification: 4092 checks passed, zero failed.
- Duplicate accepted solutions: zero.
- Safe stop: 195/240 rollouts admitted, 1839 references retained.
- Left pass: 121/240 rollouts admitted, 3117 references retained.
- Right pass: 121/240 rollouts admitted, 2664 references retained.
- Core grid: 267/432 rollouts admitted.
- Lateral expansion: 170/288 rollouts admitted.

Admission by MF52 peak scale:

| Scale | Admitted rollouts | Accepted references |
|---:|---:|---:|
| 0.3 | 71/180 | 1078 |
| 0.4 | 121/180 | 2121 |
| 0.5 | 121/180 | 2187 |
| 0.6 | 124/180 | 2234 |

Rejection reasons are non-exclusive: collision 38, road departure 42, failure
to pass 203, failure to reach a safe stop 24, and no successful expert solution
134. Rejected rollouts remain audit evidence and are excluded from supervised
trajectory labels.

## Default curated selection

The default selection contains `scale_v1`, `three_lane_scale_v1`, and
`three_lane_low_adhesion_v1`: 528 episodes and 16247 accepted reference
solutions before any future cross-dataset deduplication. `scale_v2_left` is
preserved as geometry-biased audit data, and `three_lane_pilot` is preserved as
pilot evidence; neither is selected by default.

Training and evaluation splits must keep every `episode_id` intact. Reference
trajectories and actual closed-loop execution trajectories remain separate.
