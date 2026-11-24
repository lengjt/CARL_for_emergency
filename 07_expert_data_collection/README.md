# Small-scale expert data collector

This stage implements expert dataset contract v2 and a resumable, shardable
collector. It does not modify Flow Planner tokens, inject dynamics conditions,
or train a model.

The pilot evaluates `safe_stop`, `pass_left`, and `pass_right` independently.
Every candidate produces timestamped nuPlan references and is executed through
the same official LQR and OCD chain. A candidate is admitted only after the OCD
closed loop is collision-free, remains within the route polygon, and completes
its declared behavior (stop or pass).

Generated output lives under `outputs/` and is intentionally excluded from Git.
The fixed schema is documented in `DATA_CONTRACT.md`.

```bash
cd /home/ljt23/research_ca
01_flow_planner/.venv/bin/python 07_expert_data_collection/collect_pilot.py --force
01_flow_planner/.venv/bin/python 07_expert_data_collection/collect_scale.py --max-episodes 3
01_flow_planner/.venv/bin/python 07_expert_data_collection/verify_dataset.py \
  --dataset 07_expert_data_collection/outputs/scale_v1/dataset
01_flow_planner/.venv/bin/python 07_expert_data_collection/summarize_pilot.py
```
