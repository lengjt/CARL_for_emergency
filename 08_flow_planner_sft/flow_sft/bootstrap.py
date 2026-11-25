"""Repository paths and imports for ignored, unmodified upstream sources."""
from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
FLOW_ROOT = REPO_ROOT / "01_flow_planner"
EXPERT_ROOT = REPO_ROOT / "07_expert_data_collection"
UPSTREAM_FLOW = FLOW_ROOT / "upstream" / "Flow-Planner"
UPSTREAM_NUPLAN = FLOW_ROOT / "upstream" / "nuplan-devkit"

for path in (UPSTREAM_FLOW, UPSTREAM_NUPLAN):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ.setdefault("NUPLAN_MAPS_ROOT", str(FLOW_ROOT / "data" / "maps"))
os.environ.setdefault("NUPLAN_DATA_ROOT", str(FLOW_ROOT / "data"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(PACKAGE_ROOT / ".cache" / "matplotlib"))

MODEL_CONFIG = FLOW_ROOT / "checkpoints" / "model_config.yaml"
RELEASED_CHECKPOINT = FLOW_ROOT / "checkpoints" / "model.pth"
DATASET_BASELINE = EXPERT_ROOT / "DATASET_BASELINE.json"
DEFAULT_SELECTION = EXPERT_ROOT / "outputs" / "catalog" / "default_training_selection.json"
