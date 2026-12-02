"""Generate Stage 11 vs Stage 12 comparison tables, plots, case curves, and repository integrity report."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

STAGE12_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE12_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE12_ROOT))

from verifier.bootstrap import STAGE11_ROOT  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from audit.geometry import load_geometry  # noqa: E402
from dyn_sft.bootstrap import (  # noqa: E402
    DATASET_BASELINE,
    MODEL_CONFIG,
    RELEASED_CHECKPOINT,
    STAGE08_MANIFEST,
    STAGE09_ROOT,
)
from flow_sft.index import sha256, validate_frozen_selection  # noqa: E402


def _read_ego_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keys = rows[0].keys()
    return {k: np.array([float(r[k]) for r in rows]) for k in keys}


def _compute_mid_high_stage11(s11_runs: list[dict], arm: str) -> dict:
    sub = [r for r in s11_runs if r["arm"] == arm and r["case_metadata"]["peak_scale"] >= 0.5]
    n = len(sub)
    passes = sum(1 for r in sub if r["actual"]["completion"] == "completed_pass")
    stops = sum(1 for r in sub if r["actual"]["completion"] == "safe_stop")
    colls = sum(1 for r in sub if r["actual"]["collision"])
    return {
        "denominator": n,
        "safe_completed": passes + stops,
        "completed_pass": passes,
        "safe_stop": stops,
        "collision": colls,
    }


def build_stage_comparison(s11: dict, s12: dict, lat: dict) -> dict:
    s11_arms = s11["arm_summaries"]
    s12_arms = s12["arm_summaries"]
    out = {"models": {}, "single_process_latency_m2_k8": lat}

    for base in ("m0_nodyn", "m1_ego", "m2_fulldyn"):
        k1 = s11_arms[f"{base}_k1"]
        k8_alg = s11_arms[f"{base}_k8"]
        k8_roll = s12_arms[f"{base}_rollout_k8"]
        s11_mh_k1 = _compute_mid_high_stage11(s11["runs"], f"{base}_k1")
        s11_mh_k8 = _compute_mid_high_stage11(s11["runs"], f"{base}_k8")

        out["models"][base] = {
            "stage11_k1_raw": {
                "all_20": k1["all_20_rollouts"],
                "low_grip_14": k1["low_grip_0p3_0p4_all_14_rollouts"],
                "mid_high_6": s11_mh_k1,
                "scale_0p3_7": k1["scale_0p3_all_7_rollouts"],
            },
            "stage11_k8_algebraic": {
                "all_20": k8_alg["all_20_rollouts"],
                "low_grip_14": k8_alg["low_grip_0p3_0p4_all_14_rollouts"],
                "mid_high_6": s11_mh_k8,
                "scale_0p3_7": k8_alg["scale_0p3_all_7_rollouts"],
            },
            "stage12_k8_rollout": {
                "all_20": k8_roll["all_20_rollouts"],
                "low_grip_14": k8_roll["low_grip_0p3_0p4_all_14"],
                "mid_high_6": k8_roll["mid_high_grip_0p5_1p0_all_6"],
                "scale_0p3_7": k8_roll["scale_0p3_all_7"],
            },
        }
    return out


def plot_summary_3panel(comp: dict, lat: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=160)

    # Panel A: Overall Safe Completion (/20) across M0, M1, M2 for K=1 Raw, K=8 Alg (S11), K=8 Rollout (S12)
    models = ["m0_nodyn", "m1_ego", "m2_fulldyn"]
    m_labels = ["M0\n(NoDyn)", "M1\n(4D Ego)", "M2\n(5D FullDyn)"]
    x = np.arange(len(models))
    w = 0.25

    r_k1 = [100.0 * comp["models"][m]["stage11_k1_raw"]["all_20"]["safe_completed"] / 20.0 for m in models]
    r_s11 = [100.0 * comp["models"][m]["stage11_k8_algebraic"]["all_20"]["safe_completed"] / 20.0 for m in models]
    r_s12 = [100.0 * comp["models"][m]["stage12_k8_rollout"]["all_20"]["safe_completed"] / 20.0 for m in models]

    b1 = axes[0].bar(x - w, r_k1, width=w, label="S11 K=1 Raw", color="#9ca3af")
    b2 = axes[0].bar(x, r_s11, width=w, label="S11 K=8 Algebraic", color="#3b82f6")
    b3 = axes[0].bar(x + w, r_s12, width=w, label="S12 K=8 Rollout", color="#dc2626")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_labels)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Safe Completion (%)")
    axes[0].set_title("A. Overall Closed-Loop Safe Completion (20 Rollouts)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Panel B: Mode breakdown (Pass vs Safe Stop vs Incomplete/Hazard) across S11 vs S12 for M0, M1, M2
    arms_b = [
        ("M0 S11\nAlg", comp["models"]["m0_nodyn"]["stage11_k8_algebraic"]["all_20"]),
        ("M0 S12\nRoll", comp["models"]["m0_nodyn"]["stage12_k8_rollout"]["all_20"]),
        ("M1 S11\nAlg", comp["models"]["m1_ego"]["stage11_k8_algebraic"]["all_20"]),
        ("M1 S12\nRoll", comp["models"]["m1_ego"]["stage12_k8_rollout"]["all_20"]),
        ("M2 S11\nAlg", comp["models"]["m2_fulldyn"]["stage11_k8_algebraic"]["all_20"]),
        ("M2 S12\nRoll", comp["models"]["m2_fulldyn"]["stage12_k8_rollout"]["all_20"]),
    ]
    xb = np.arange(len(arms_b))
    passes = np.array([row[1]["completed_pass"] for row in arms_b], dtype=float)
    stops = np.array([row[1]["safe_stop"] for row in arms_b], dtype=float)
    fails = np.array([row[1]["incomplete"] for row in arms_b], dtype=float)

    axes[1].bar(xb, passes, width=0.58, label="Completed Pass", color="#16a34a")
    axes[1].bar(xb, stops, width=0.58, bottom=passes, label="Safe Stop", color="#0284c7")
    axes[1].bar(xb, fails, width=0.58, bottom=passes + stops, label="Incomplete / Hazard", color="#ef4444")
    for idx in range(len(xb)):
        if passes[idx] > 0:
            axes[1].text(xb[idx], passes[idx] * 0.5, f"{int(passes[idx])}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if stops[idx] > 0:
            axes[1].text(xb[idx], passes[idx] + stops[idx] * 0.5, f"{int(stops[idx])}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if fails[idx] > 0:
            axes[1].text(xb[idx], passes[idx] + stops[idx] + fails[idx] * 0.5, f"{int(fails[idx])}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([row[0] for row in arms_b], fontsize=8.5)
    axes[1].set_ylim(0, 22.5)
    axes[1].set_ylabel("Rollout Count (out of 20)")
    axes[1].set_title("B. Pass vs Stop Mode Breakdown (K=8)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8)

    # Panel C: Single-process online latency breakdown vs 100 ms (10 Hz) deadline
    s11_m2_ms = comp["models"]["m2_fulldyn"]["stage11_k8_algebraic"]["all_20"]["mean_planning_call_ms"]
    p50_adap = lat["adapter_cached_map"]["p50_ms"]
    p50_net = lat["network_ode_4step_k8"]["p50_ms"]
    p50_roll = lat["rollout_physics_7s_k8"]["p50_ms"]
    p50_geom = max(0.0, lat["selector_total_k8"]["p50_ms"] - p50_roll)
    p95_tot = lat["end_to_end_planning_call"]["p95_ms"]

    xc = np.array([0, 1, 2])
    axes[2].bar([0], [s11_m2_ms], width=0.5, color="#64748b", label="Stage 11 Uncached Total")
    axes[2].bar([1], [p50_adap], width=0.5, color="#0ea5e9", label="Cached Map Adapter")
    axes[2].bar([1], [p50_net], width=0.5, bottom=[p50_adap], color="#6366f1", label="ODE Network (B=1 Enc + K=8 Dec)")
    axes[2].bar([1], [p50_roll], width=0.5, bottom=[p50_adap + p50_net], color="#f59e0b", label="8s C99 LQR+Bicycle Rollout")
    axes[2].bar([1], [p50_geom], width=0.5, bottom=[p50_adap + p50_net + p50_roll], color="#10b981", label="Footprint & Soft Selector")
    axes[2].bar([2], [p95_tot], width=0.5, color="#dc2626", alpha=0.85, label="Stage 12 P95 Total")
    axes[2].axhline(100.0, color="#111827", linestyle="--", linewidth=1.5, label="100 ms (10 Hz) Deadline")

    for bx, val in [(0, s11_m2_ms), (1, lat["end_to_end_planning_call"]["p50_ms"]), (2, p95_tot)]:
        axes[2].text(bx, val + 5.0, f"{val:.1f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(["Stage 11\nMean (Multi-Worker)", "Stage 12\nSingle-Proc P50", "Stage 12\nSingle-Proc P95"], fontsize=8.5)
    axes[2].set_ylim(0, max(s11_m2_ms * 1.15, 140))
    axes[2].set_ylabel("Latency per Planning Step (ms)")
    axes[2].set_title("C. Online K=8 Planning Latency vs 10 Hz Budget")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_case_s11_vs_s12(
    case_id: str,
    seed: int,
    cohort_manifest: dict,
    s11_root: Path,
    s12_root: Path,
    out_path: Path,
) -> None:
    case = next(c for c in cohort_manifest["cases"] if c["case_id"] == case_id)
    road = load_geometry(case["episode_path"])
    traces = [
        (s11_root / f"{case_id}_m2_fulldyn_k8_seed{seed}", "S11 M2 K=8 (Algebraic v1)", "#9ca3af", "--", 2.0),
        (s12_root / f"{case_id}_m0_nodyn_rollout_k8_seed{seed}", "S12 M0-NoDyn K=8 (Rollout v2)", "#374151", "-.", 1.6),
        (s12_root / f"{case_id}_m1_ego_rollout_k8_seed{seed}", "S12 M1-Ego K=8 (Rollout v2)", "#2563eb", ":", 1.8),
        (s12_root / f"{case_id}_m2_fulldyn_rollout_k8_seed{seed}", "S12 M2-FullDyn K=8 (Rollout v2)", "#dc2626", "-", 2.3),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), dpi=160)
    obs_x = road.obstacle_pose[0]
    ox, oy = road.obstacle.exterior.xy
    axes[0].fill(ox, oy, color="#111827", alpha=0.85, label="Static Obstacle")
    if hasattr(road.corridor, "geoms"):
        for idx_g, g in enumerate(road.corridor.geoms):
            cx, cy = g.exterior.xy
            axes[0].plot(cx, cy, color="#d1d5db", linewidth=0.8, label="Corridor Boundary" if idx_g == 0 else None)
    else:
        cx, cy = road.corridor.exterior.xy
        axes[0].plot(cx, cy, color="#d1d5db", linewidth=0.8, label="Corridor Boundary")

    for rdir, label, color, ls, lw in traces:
        ego_csv = rdir / "obstacle" / "ego_states.csv"
        if not ego_csv.exists():
            continue
        ego = _read_ego_csv(ego_csv)
        poses_glob = np.stack([ego["rear_axle_x_m"], ego["rear_axle_y_m"], ego["heading_rad"]], axis=-1)
        poses_loc = road.local_poses(poses_glob)
        axes[0].plot(poses_loc[:, 0], poses_loc[:, 1], label=label, color=color, linestyle=ls, linewidth=lw)
        axes[1].plot(ego["time_s"], ego["rear_axle_vx_mps"], label=label, color=color, linestyle=ls, linewidth=lw)
        axes[2].plot(ego["time_s"], np.abs(ego["rear_axle_vy_mps"]), label=label, color=color, linestyle=ls, linewidth=lw)

    m = case["metadata"]
    axes[0].set_xlim(-5, max(obs_x + 55, 105))
    axes[0].set_ylim(-8.5, 8.5)
    axes[0].set_xlabel("Longitudinal x (m)")
    axes[0].set_ylabel("Lateral y (m)")
    axes[0].set_title(
        f"{case_id} (seed {seed}): lane={m['initial_lane']}, v0={m['initial_speed_mps']} m/s, "
        f"peak_scale={m['peak_scale']}, obs={m['obstacle_position']}"
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=2, fontsize=8)

    axes[1].set_ylabel("Longitudinal vx (m/s)")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("|Lateral vy| (m/s)")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def verify_stage12_integrity() -> dict:
    frozen = validate_frozen_selection()
    s11_integrity = json.loads((STAGE11_ROOT / "reports" / "integrity.json").read_text())
    curr = {
        "frozen_expert_selection_passed": frozen["passed"],
        "dataset_baseline_sha256": sha256(DATASET_BASELINE),
        "stage08_accepted_manifest_sha256": sha256(STAGE08_MANIFEST),
        "stage09_protocol_sha256": sha256(STAGE09_ROOT / "config" / "protocol.json"),
        "official_checkpoint_sha256": sha256(RELEASED_CHECKPOINT),
        "official_model_config_sha256": sha256(MODEL_CONFIG),
        "stage11_cohort_manifest_sha256": sha256(STAGE11_ROOT / "config" / "cohort_manifest.json"),
        "stage11_closed_loop_results_sha256": sha256(STAGE11_ROOT / "reports" / "closed_loop_results.json"),
        "stage11_m0_ema_sha256": sha256(STAGE11_ROOT / "runs" / "m0_nodyn" / "checkpoints" / "ema.pth"),
        "stage11_m1_ema_sha256": sha256(STAGE11_ROOT / "runs" / "m1_ego" / "checkpoints" / "ema.pth"),
        "stage11_m2_ema_sha256": sha256(STAGE11_ROOT / "runs" / "m2_fulldyn" / "checkpoints" / "ema.pth"),
    }
    for k, v in s11_integrity.items():
        if curr.get(k) != v:
            raise RuntimeError(f"Integrity mismatch vs Stage 11 on {k}: {curr.get(k)} != {v}")
    curr["all_prior_stages_unmodified"] = True
    return curr


def main() -> None:
    reports_dir = STAGE12_ROOT / "reports"
    figs_dir = reports_dir / "figures"
    s11 = json.loads((STAGE11_ROOT / "reports" / "closed_loop_results.json").read_text())
    s12 = json.loads((reports_dir / "closed_loop_v2_results.json").read_text())
    lat = json.loads((reports_dir / "realtime_latency_single_process.json").read_text())
    cohort = json.loads((STAGE11_ROOT / "config" / "cohort_manifest.json").read_text())

    comp = build_stage_comparison(s11, s12, lat)
    (reports_dir / "stage11_vs_stage12_comparison.json").write_text(json.dumps(comp, indent=2) + "\n")

    plot_summary_3panel(comp, lat, figs_dir / "stage11_vs_stage12_summary.png")
    for cid in ("val_case_11", "val_case_00", "val_case_04", "val_case_09"):
        plot_case_s11_vs_s12(
            cid,
            0,
            cohort,
            STAGE11_ROOT / "runs" / "closed_loop_v1",
            STAGE12_ROOT / "runs" / "closed_loop_v2",
            figs_dir / f"{cid}_s11_vs_s12_seed0.png",
        )

    integrity = verify_stage12_integrity()
    (reports_dir / "integrity.json").write_text(json.dumps(integrity, indent=2, sort_keys=True) + "\n")
    print("Generated Stage 12 comparison plots and verified integrity:", json.dumps(integrity, indent=2))


if __name__ == "__main__":
    main()
