"""Run Stage 12 closed-loop cohort ({M0, M1, M2} x K=8 Rollout-Verified) and compare with Stage 11."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import subprocess
import time
from pathlib import Path

STAGE12_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STAGE12_ROOT.parent
STAGE11_ROOT = REPO_ROOT / "11_flow_planner_dyn_sft"
PYTHON_BIN = REPO_ROOT / "01_flow_planner" / ".venv" / "bin" / "python"


def _run_job_subprocess(job: dict) -> dict:
    cmd = [
        str(PYTHON_BIN),
        "-m",
        "verifier.closed_loop_v2",
        "--case",
        job["case_id"],
        "--model-name",
        job["model_name"],
        "--checkpoint",
        str(job["checkpoint"]),
        "--num-candidates",
        str(job["num_candidates"]),
        "--seed",
        str(job["seed"]),
        "--output-root",
        str(job["output_root"]),
    ]
    env = dict(**__import__("os").environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = f"{STAGE12_ROOT}:{STAGE11_ROOT}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Job failed {job}: rc={proc.returncode}\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    return json.loads(lines[-1]) if lines else {"status": "ok"}


def _agg_runs(subset: list[dict]) -> dict:
    n = len(subset)
    if n == 0:
        return {}
    safe_stops = sum(1 for r in subset if r["actual"]["completion"] == "safe_stop")
    passes = sum(1 for r in subset if r["actual"]["completion"] == "completed_pass")
    incompletes = sum(1 for r in subset if r["actual"]["completion"] == "incomplete")
    collisions = sum(1 for r in subset if r["actual"]["collision"])
    driv_deps = sum(1 for r in subset if r["actual"]["drivable_departure"])
    corr_deps = sum(1 for r in subset if r["actual"]["corridor_departure"])
    hazard_free = sum(
        1
        for r in subset
        if not (r["actual"]["collision"] or r["actual"]["drivable_departure"] or r["actual"]["corridor_departure"])
    )
    seg0_err = [
        abs(r["reference"]["first_plan"]["first_segment_speed_mps"] - r["case_metadata"]["initial_speed_mps"])
        for r in subset
    ]
    return {
        "denominator": n,
        "safe_completed": safe_stops + passes,
        "hazard_free": hazard_free,
        "safe_stop": safe_stops,
        "completed_pass": passes,
        "incomplete": incompletes,
        "collision": collisions,
        "drivable_departure": driv_deps,
        "corridor_departure": corr_deps,
        "initial_first_seg_speed_mae_mps": float(sum(seg0_err) / n),
        "mean_force_clipped_steps": float(sum(r["actuators"]["force_clipped_count"] for r in subset) / n),
        "mean_mode_switches": float(sum(r["reference"]["mode_switch_count"] for r in subset) / n),
        "mean_max_abs_vy_mps": float(sum(r["actual"]["max_abs_lateral_velocity_mps"] for r in subset) / n),
        "mean_steady_median_ms": float(
            sum(r["timing_ms"].get("steady_median_call_ms", r["timing_ms"]["mean_total_call_ms"]) for r in subset) / n
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--models", nargs="*", default=["m0_nodyn", "m1_ego", "m2_fulldyn"])
    parser.add_argument("--output-root", type=Path, default=STAGE12_ROOT / "runs" / "closed_loop_v2")
    args = parser.parse_args()

    cohort = json.loads((STAGE11_ROOT / "config" / "cohort_manifest.json").read_text())
    jobs = []
    for case in cohort["cases"]:
        for m in args.models:
            ckpt = STAGE11_ROOT / "runs" / m / "checkpoints" / "ema.pth"
            for seed in case["seeds"]:
                run_id = f"{case['case_id']}_{m}_rollout_k8_seed{seed}"
                if (args.output_root / run_id / "full_metrics.json").exists():
                    continue
                jobs.append(
                    {
                        "case_id": case["case_id"],
                        "model_name": m,
                        "checkpoint": ckpt,
                        "num_candidates": 8,
                        "seed": seed,
                        "output_root": args.output_root,
                    }
                )

    print(f"Pending Stage 12 closed-loop jobs: {len(jobs)} (workers={args.workers})", flush=True)
    started = time.monotonic()
    if jobs:
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_job_subprocess, j): j for j in jobs}
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                print(f"[{done}/{len(jobs)}] {json.dumps(res)}", flush=True)
    wall_s = time.monotonic() - started

    runs = []
    for case in cohort["cases"]:
        cid = case["case_id"]
        for m in args.models:
            arm = f"{m}_rollout_k8"
            for seed in case["seeds"]:
                mpath = args.output_root / f"{cid}_{arm}_seed{seed}" / "full_metrics.json"
                data = json.loads(mpath.read_text())
                data["arm"] = arm
                data["base_model"] = m
                data["num_candidates"] = 8
                runs.append(data)

    arm_summaries = {}
    for m in args.models:
        arm = f"{m}_rollout_k8"
        sub = [r for r in runs if r["arm"] == arm]
        s0 = [r for r in sub if r["seed"] == 0]
        low = [r for r in sub if r["case_metadata"]["peak_scale"] <= 0.4]
        mid_high = [r for r in sub if r["case_metadata"]["peak_scale"] >= 0.5]
        s03 = [r for r in sub if abs(r["case_metadata"]["peak_scale"] - 0.3) < 1e-6]
        arm_summaries[arm] = {
            "seed0_12_cases": _agg_runs(s0),
            "all_20_rollouts": _agg_runs(sub),
            "low_grip_0p3_0p4_all_14": _agg_runs(low),
            "mid_high_grip_0p5_1p0_all_6": _agg_runs(mid_high),
            "scale_0p3_all_7": _agg_runs(s03),
        }

    reports_dir = STAGE12_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "batch_execution_wall_seconds": wall_s,
        "arm_summaries": arm_summaries,
        "runs": runs,
    }
    (reports_dir / "closed_loop_v2_results.json").write_text(json.dumps(summary_payload, indent=2) + "\n")

    csv_path = reports_dir / "closed_loop_v2_table.csv"
    fields = [
        "case_id",
        "arm",
        "seed",
        "initial_lane",
        "initial_speed_mps",
        "peak_scale",
        "obstacle_position",
        "completion",
        "collision",
        "drivable_departure",
        "corridor_departure",
        "final_speed_mps",
        "min_clearance_m",
        "max_abs_vy_mps",
        "force_clipped_count",
        "mode_switch_count",
        "steady_median_ms",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in runs:
            md = r["case_metadata"]
            w.writerow(
                {
                    "case_id": r["case_id"],
                    "arm": r["arm"],
                    "seed": r["seed"],
                    "initial_lane": md["initial_lane"],
                    "initial_speed_mps": md["initial_speed_mps"],
                    "peak_scale": md["peak_scale"],
                    "obstacle_position": md["obstacle_position"],
                    "completion": r["actual"]["completion"],
                    "collision": r["actual"]["collision"],
                    "drivable_departure": r["actual"]["drivable_departure"],
                    "corridor_departure": r["actual"]["corridor_departure"],
                    "final_speed_mps": round(r["actual"]["final_speed_mps"], 3),
                    "min_clearance_m": round(r["actual"]["minimum_body_clearance_m"], 4),
                    "max_abs_vy_mps": round(r["actual"]["max_abs_lateral_velocity_mps"], 4),
                    "force_clipped_count": r["actuators"]["force_clipped_count"],
                    "mode_switch_count": r["reference"]["mode_switch_count"],
                    "steady_median_ms": round(r["timing_ms"]["steady_median_call_ms"] or 0.0, 2),
                }
            )

    for arm, st in arm_summaries.items():
        all20 = st["all_20_rollouts"]
        low14 = st["low_grip_0p3_0p4_all_14"]
        mh6 = st["mid_high_grip_0p5_1p0_all_6"]
        print(
            f"  {arm:22s}: all={all20['safe_completed']}/20 "
            f"(pass={all20['completed_pass']}, stop={all20['safe_stop']}, coll={all20['collision']}), "
            f"low_grip={low14['safe_completed']}/14, mid_high_pass={mh6['completed_pass']}/6",
            flush=True,
        )


if __name__ == "__main__":
    main()
