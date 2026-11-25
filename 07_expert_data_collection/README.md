# Small-scale expert data collector

This stage implements expert dataset contract v2 and a resumable, shardable
collector. It does not modify Flow Planner tokens, inject dynamics conditions,
or train a model.

The pilot evaluates `safe_stop`, `pass_left`, and `pass_right` independently.
Every candidate produces timestamped nuPlan references and is executed through
the same official LQR and OCD chain. A candidate is admitted only after the OCD
closed loop is collision-free, remains within the route polygon, and completes
its declared behavior (stop or pass).

The legacy `scale_v1` grid collects safe-stop and right-pass solutions. The
geometry-biased `scale_v2_left` collection is retained for audit but excluded
from the default training selection.

The validated three-lane collectors scan three initial lanes and independently
solve safe-stop, left-pass, and right-pass candidates. `three_lane_scale_v1`
covers MF52 peak scales 0.7, 0.85, and 1.0;
`three_lane_low_adhesion_v1` adds 0.3, 0.4, 0.5, and 0.6. These values are
relative OCD scaling parameters, not calibrated friction coefficients.

Generated output lives under `outputs/` and is intentionally excluded from Git.
The fixed schema is documented in `DATA_CONTRACT.md`; the frozen lightweight
dataset identity, hashes, selection policy, and audit are recorded in
`DATASET_BASELINE.json` and `REPORT.md`.

```bash
cd /home/ljt23/research_ca
01_flow_planner/.venv/bin/python 07_expert_data_collection/collect_pilot.py --force
01_flow_planner/.venv/bin/python 07_expert_data_collection/collect_scale.py --max-episodes 3
01_flow_planner/.venv/bin/python 07_expert_data_collection/collect_scale.py \
  --config 07_expert_data_collection/config/scale_v2_left.json \
  --output-root 07_expert_data_collection/outputs/scale_v2_left
01_flow_planner/.venv/bin/python 07_expert_data_collection/verify_dataset.py \
  --dataset 07_expert_data_collection/outputs/scale_v1/dataset
01_flow_planner/.venv/bin/python 07_expert_data_collection/summarize_pilot.py
01_flow_planner/.venv/bin/python 07_expert_data_collection/collect_three_lane_scale.py \
  --config 07_expert_data_collection/config/three_lane_low_adhesion_v1.json \
  --output-root 07_expert_data_collection/outputs/three_lane_low_adhesion_v1
01_flow_planner/.venv/bin/python 07_expert_data_collection/build_dataset_catalog.py
```
