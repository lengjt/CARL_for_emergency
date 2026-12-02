"""Dedicated single-process real-time latency benchmark (no multi-worker contention)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
STAGE12_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE12_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE12_ROOT))

from verifier.bootstrap import STAGE11_ROOT  # noqa: E402
import numpy as np  # noqa: E402
from verifier.closed_loop_v2 import run_stage12_job  # noqa: E402


def main() -> None:
    ckpt = STAGE11_ROOT / "runs" / "m2_fulldyn" / "checkpoints" / "ema.pth"
    out_root = STAGE12_ROOT / "runs" / "latency_single_process"
    # Clean any old latency run so we measure fresh live execution
    target = out_root / "val_case_11_m2_fulldyn_rollout_k8_seed0"
    if target.exists():
        import shutil
        shutil.rmtree(target)

    metrics = run_stage12_job(
        case_id="val_case_11",
        model_name="m2_fulldyn",
        checkpoint_path=ckpt,
        num_candidates=8,
        seed=0,
        output_root=out_root,
    )
    diags = json.loads((target / "step_diagnostics.json").read_text())
    # Drop step 0-1 warmup frames to measure steady-state 10 Hz online control loop latency
    steady = diags[2:]

    def stats(key: str) -> dict:
        arr = np.array([d[key] for d in steady], dtype=np.float64)
        return {
            "mean_ms": float(arr.mean()),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "max_ms": float(arr.max()),
        }

    report = {
        "case_id": "val_case_11",
        "model": "m2_fulldyn_rollout_k8",
        "num_candidates": 8,
        "steady_frames_evaluated": len(steady),
        "completion": metrics["actual"]["completion"],
        "final_speed_mps": metrics["actual"]["final_speed_mps"],
        "collision": metrics["actual"]["collision"],
        "corridor_departure": metrics["actual"]["corridor_departure"],
        "adapter_cached_map": stats("adapter_ms"),
        "network_ode_4step_k8": stats("network_inference_ms"),
        "rollout_physics_7s_k8": stats("rollout_physics_ms"),
        "selector_total_k8": stats("selection_elapsed_ms"),
        "end_to_end_planning_call": stats("total_planning_call_ms"),
        "under_100ms_deadline_rate": float(
            np.mean([d["total_planning_call_ms"] <= 100.0 for d in steady])
        ),
        "under_80ms_deadline_rate": float(
            np.mean([d["total_planning_call_ms"] <= 80.0 for d in steady])
        ),
    }
    out_file = STAGE12_ROOT / "reports" / "realtime_latency_single_process.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
