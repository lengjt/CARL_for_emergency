from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "09_sft_closed_loop_audit"
RUN_ROOT = Path(os.environ.get("SFT_AUDIT_RUN_ROOT", str(HERE / "runs/cohort_v1"))).resolve()
sys.path.insert(0, str(ROOT / "08_flow_planner_sft"))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache/matplotlib"))
import flow_sft  # read-only imports of the frozen upstream dependencies
