# Small-scale expert data collector

This stage implements expert dataset contract v2 and a resumable, shardable
collector. It does not modify Flow Planner tokens, inject dynamics conditions,
or train a model.

The pilot evaluates `safe_stop`, `pass_left`, and `pass_right` independently.
Every candidate produces timestamped nuPlan references and is executed through
the same official LQR and OCD chain. A candidate is admitted only after the OCD
closed loop is collision-free, remains within the route polygon, and completes
its declared behavior (stop or pass).

The current `scale_v1` grid collects safe-stop and right-pass solutions. Left
pass remains in the pilot audit but is deferred for scale collection until a
hard side constraint and suitable road geometry are available.

The `scale_v2_left` grid adds a hard smooth pass-side constraint and moves the
injected obstacle from -4 m through 0 m laterally.  It collects safe-stop and
left-pass alternatives for every condition, while retaining the same speed,
MF5.2 peak-scale and longitudinal-offset grid as `scale_v1`.

Generated output lives under `outputs/` and is intentionally excluded from Git.
The fixed schema is documented in `DATA_CONTRACT.md`.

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
```
