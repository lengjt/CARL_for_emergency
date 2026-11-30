"""Parallel orchestrator for the 3x2 closed-loop LQR+OCD benchmark ({M0, M1, M2} x {K=1, K=8})."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

STAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STAGE_ROOT.parent
PYTHON_BIN = REPO_ROOT / "01_flow_planner" / ".venv" / "bin" / "python"


def _run_job_subprocess(job: dict) -> dict:
    cmd = [
        str(PYTHON_BIN),
        "-m",
        "dyn_sft.closed_loop",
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
    env["PYTHONPATH"] = f"{STAGE_ROOT}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Job failed {job}: rc={proc.returncode}\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    return json.loads(lines[-1]) if lines else {"status": "ok"}


def summarize_closed_loop(cohort_manifest: dict, output_root: Path, models: list[str], ks: list[int]) -> dict:
    arms = [f"{m}_k{k}" for m in models for k in ks]
    all_runs = []
    for case in cohort_manifest["cases"]:
        cid = case["case_id"]
        for m in models:
            for k in ks:
                arm = f"{m}_k{k}"
                for seed in case["seeds"]:
                    mpath = output_root / f"{cid}_{arm}_seed{seed}" / "full_metrics.json"
                    if not mpath.exists():
                        raise RuntimeError(f"Missing closed-loop metrics file: {mpath}")
                    data = json.loads(mpath.read_text())
                    data["arm"] = arm
                    data["base_model"] = m
                    data["num_candidates"] = k
                    all_runs.append(data)

    # Aggregate both seed-0 (12 cases) and all-runs (20 runs, plus low-scale 0.3/0.4 subset)
    arm_summaries = {}
    for arm in arms:
        arm_runs = [r for r in all_runs if r["arm"] == arm]
        seed0_runs = [r for r in arm_runs if r["seed"] == 0]
        low_seed0 = [r for r in seed0_runs if r["case_metadata"]["peak_scale"] <= 0.4]
        low_all = [r for r in arm_runs if r["case_metadata"]["peak_scale"] <= 0.4]
        very_low_all = [r for r in arm_runs if abs(r["case_metadata"]["peak_scale"] - 0.3) < 1e-6]

        def _agg(subset: list[dict]) -> dict:
            n = len(subset)
            if n == 0:
                return {}
            safe_stops = sum(1 for r in subset if r["actual"]["completion"] == "safe_stop")
            passes = sum(1 for r in subset if r["actual"]["completion"] == "completed_pass")
            incompletes = sum(1 for r in subset if r["actual"]["completion"] == "incomplete")
            collisions = sum(1 for r in subset if r["actual"]["collision"])
            drivable_deps = sum(1 for r in subset if r["actual"]["drivable_departure"])
            corridor_deps = sum(1 for r in subset if r["actual"]["corridor_departure"])
            seg0_err = [
                abs(r["reference"]["first_plan"]["first_segment_speed_mps"] - r["case_metadata"]["initial_speed_mps"])
                for r in subset
            ]
            return {
                "denominator": n,
                "safe_completed": safe_stops + passes,
                "safe_stop": safe_stops,
                "completed_pass": passes,
                "incomplete": incompletes,
                "collision": collisions,
                "drivable_departure": drivable_deps,
                "corridor_departure": corridor_deps,
                "initial_first_seg_speed_mae_mps": float(sum(seg0_err) / n),
                "mean_force_clipped_steps": float(sum(r["actuators"]["force_clipped_count"] for r in subset) / n),
                "mean_mode_switches": float(sum(r["reference"]["mode_switch_count"] for r in subset) / n),
                "mean_max_abs_vy_mps": float(sum(r["actual"]["max_abs_lateral_velocity_mps"] for r in subset) / n),
                "mean_planning_call_ms": float(
                    sum(r["timing_ms"]["mean_total_call_ms"] for r in subset) / n
                ),
                "mean_p95_planning_call_ms": float(
                    sum(r["timing_ms"]["p95_total_call_ms"] for r in subset) / n
                ),
            }

        arm_summaries[arm] = {
            "seed0_12_cases": _agg(seed0_runs),
            "all_20_rollouts": _agg(arm_runs),
            "low_grip_0p3_0p4_seed0_6_cases": _agg(low_seed0),
            "low_grip_0p3_0p4_all_14_rollouts": _agg(low_all),
            "scale_0p3_all_7_rollouts": _agg(very_low_all),
        }

    return {"arm_summaries": arm_summaries, "runs": all_runs}


def write_csv_table(runs: list[dict], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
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
        "min_clearance_m",
        "initial_seg0_speed_mps",
        "max_abs_vy_mps",
        "max_abs_yaw_rate_radps",
        "force_clipped_count",
        "mode_switch_count",
        "mean_call_ms",
        "p95_call_ms",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in runs:
            m = r["case_metadata"]
            writer.writerow(
                {
                    "case_id": r["case_id"],
                    "arm": r["arm"],
                    "seed": r["seed"],
                    "initial_lane": m["initial_lane"],
                    "initial_speed_mps": m["initial_speed_mps"],
                    "peak_scale": m["peak_scale"],
                    "obstacle_position": m["obstacle_position"],
                    "completion": r["actual"]["completion"],
                    "collision": r["actual"]["collision"],
                    "drivable_departure": r["actual"]["drivable_departure"],
                    "corridor_departure": r["actual"]["corridor_departure"],
                    "min_clearance_m": round(r["actual"]["minimum_body_clearance_m"], 4),
                    "initial_seg0_speed_mps": round(r["reference"]["first_plan"]["first_segment_speed_mps"], 4),
                    "max_abs_vy_mps": round(r["actual"]["max_abs_lateral_velocity_mps"], 4),
                    "max_abs_yaw_rate_radps": round(r["actual"]["max_abs_yaw_rate_radps"], 4),
                    "force_clipped_count": r["actuators"]["force_clipped_count"],
                    "mode_switch_count": r["reference"]["mode_switch_count"],
                    "mean_call_ms": round(r["timing_ms"]["mean_total_call_ms"] or 0.0, 3),
                    "p95_call_ms": round(r["timing_ms"]["p95_total_call_ms"] or 0.0, 3),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--models", nargs="*", default=["m0_nodyn", "m1_ego", "m2_fulldyn"])
    parser.add_argument("--candidates", nargs="*", type=int, default=[1, 8])
    parser.add_argument("--output-root", type=Path, default=STAGE_ROOT / "runs" / "closed_loop_v1")
    args = parser.parse_args()

    cohort = json.loads((STAGE_ROOT / "config" / "cohort_manifest.json").read_text())
    jobs = []
    for case in cohort["cases"]:
        for m in args.models:
            ckpt = STAGE_ROOT / "runs" / m / "checkpoints" / "ema.pth"
            if not ckpt.exists():
                raise RuntimeError(f"Missing EMA checkpoint for {m}: {ckpt}")
            for k in args.candidates:
                for seed in case["seeds"]:
                    run_id = f"{case['case_id']}_{m}_k{k}_seed{seed}"
                    if (args.output_root / run_id / "full_metrics.json").exists():
                        continue
                    jobs.append(
                        {
                            "case_id": case["case_id"],
                            "model_name": m,
                            "checkpoint": ckpt,
                            "num_candidates": k,
                            "seed": seed,
                            "output_root": args.output_root,
                        }
                    )

    print(f"Pending closed-loop jobs: {len(jobs)} (workers={args.workers})", flush=True)
    started = time.monotonic()
    if jobs:
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run_job_subprocess, job): job for job in jobs}
            for fut in as_completed(futures):
                res = fut.result()
                done += 1
                print(f"[{done}/{len(jobs)}] {json.dumps(res)}", flush=True)
    batch_wall = time.monotonic() - started

    summary = summarize_closed_loop(cohort, args.output_root, args.models, args.candidates)
    summary["batch_execution_wall_seconds"] = batch_wall
    reports_dir = STAGE_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "closed_loop_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv_table(summary["runs"], reports_dir / "closed_loop_table.csv")
    print("Closed-loop arm summaries (seed 0 / 12 cases & all 20 rollouts):")
    for arm, stats in summary["arm_summaries"].items():
        s0 = stats["seed0_12_cases"]
        sall = stats["all_20_rollouts"]
        slow = stats["low_grip_0p3_0p4_all_14_rollouts"]
        print(
            f"  {arm:14s}: seed0={s0['safe_completed']}/{s0['denominator']} "
            f"(coll={s0['collision']}), all={sall['safe_completed']}/{sall['denominator']}, "
            f"low_grip={slow['safe_completed']}/{slow['denominator']}, "
            f"seg0_MAE={s0['initial_first_seg_speed_mae_mps']:.3f}m/s, "
            f"modesw={s0['mean_mode_switches']:.1f}, call={s0['mean_planning_call_ms']:.1f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
