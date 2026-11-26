"""Frozen-model, single-factor reference timing experiment."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / '10_sft_reference_timing'
sys.path.insert(0, str(ROOT / '09_sft_closed_loop_audit'))
os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.cache/matplotlib'))
import audit  # noqa: E402,F401; read-only bootstrap of stage 08/upstream

RUNS = Path(os.environ.get('SFT_TIMING_RUN_ROOT', HERE / 'runs/v1')).resolve()
CONTROLS = ROOT / '09_sft_closed_loop_audit/runs/cohort_v1'


def read_json(path):
    import json
    return json.loads(Path(path).read_text())


def write_json(path, value):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
