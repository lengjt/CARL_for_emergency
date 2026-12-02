"""Path bootstrap for Stage 12 reusing Stage 11 checkpoints & Stage 09 evaluation without modifying prior stages."""
from __future__ import annotations

import os
import sys
from pathlib import Path

STAGE12_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STAGE12_ROOT.parent
STAGE11_ROOT = REPO_ROOT / "11_flow_planner_dyn_sft"
STAGE09_ROOT = REPO_ROOT / "09_sft_closed_loop_audit"
STAGE08_ROOT = REPO_ROOT / "08_flow_planner_sft"
FLOW_ROOT = REPO_ROOT / "01_flow_planner"
UPSTREAM_FLOW = FLOW_ROOT / "upstream" / "Flow-Planner"
UPSTREAM_NUPLAN = FLOW_ROOT / "upstream" / "nuplan-devkit"

for path in (STAGE11_ROOT, STAGE09_ROOT, STAGE08_ROOT, UPSTREAM_FLOW, UPSTREAM_NUPLAN):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NUPLAN_MAPS_ROOT", str(FLOW_ROOT / "data" / "maps"))
os.environ.setdefault("NUPLAN_DATA_ROOT", str(FLOW_ROOT / "data"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(STAGE12_ROOT / ".cache" / "matplotlib"))
