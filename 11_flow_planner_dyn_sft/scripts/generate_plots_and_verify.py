"""Generate training loss curves, 3x2 closed-loop comparison figures, and integrity checks."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STAGE_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE_ROOT))

from dyn_sft.bootstrap import (  # noqa: E402
    DATASET_BASELINE,
    MODEL_CONFIG,
    RELEASED_CHECKPOINT,
    REPO_ROOT,
    STAGE08_MANIFEST,
    STAGE09_ROOT,
)
from audit.geometry import load_geometry  # noqa: E402
from flow_sft.index import sha256, validate_frozen_selection  # noqa: E402


def plot_training_curves(training_summaries: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    colors = {"m0_nodyn": "#6b7280", "m1_ego": "#2563eb", "m2_fulldyn": "#dc2626"}
    labels = {
        "m0_nodyn": "M0: SFT-NoDyn",
        "m1_ego": "M1: SFT-Ego (4D)",
        "m2_fulldyn": "M2: SFT-FullDyn (5D)",
    }

    for name in ("m0_nodyn", "m1_ego", "m2_fulldyn"):
        if name not in training_summaries:
            continue
        hist = training_summaries[name]["history"]
        epochs = [row["epoch"] + 1 for row in hist]
        tr_loss = [row["train"]["total_loss"] for row in hist]
        val_loss = [row["validation"]["total_loss"] for row in hist]
        axes[0].plot(epochs, tr_loss, label=labels[name], color=colors[name], linewidth=2.0)
        axes[1].plot(epochs, val_loss, label=labels[name], color=colors[name], linewidth=2.0, marker="o", markersize=3.5)

    axes[0].set_title("Training Flow-Matching Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Total FM + Consistency Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation EMA Loss (Leak-Free Group Split)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Total Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_closed_loop_bar_summary(closed_loop_summary: dict, out_path: Path) -> None:
    arms = ["m0_nodyn_k1", "m1_ego_k1", "m2_fulldyn_k1", "m0_nodyn_k8", "m1_ego_k8", "m2_fulldyn_k8"]
    short = ["M0\nK=1", "M1\nK=1", "M2\nK=1", "M0\nK=8", "M1\nK=8", "M2\nK=8"]
    summaries = closed_loop_summary["arm_summaries"]

    all_rate = [
        100.0 * summaries[a]["all_20_rollouts"]["safe_completed"] / summaries[a]["all_20_rollouts"]["denominator"]
        for a in arms
    ]
    low_rate = [
        100.0
        * summaries[a]["low_grip_0p3_0p4_all_14_rollouts"]["safe_completed"]
        / summaries[a]["low_grip_0p3_0p4_all_14_rollouts"]["denominator"]
        for a in arms
    ]
    coll_rate = [
        100.0 * summaries[a]["all_20_rollouts"]["collision"] / summaries[a]["all_20_rollouts"]["denominator"]
        for a in arms
    ]

    x = np.arange(len(arms))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=160)
    b1 = ax.bar(x - w, all_rate, width=w, label="Safe Completion (All 20 Rollouts)", color="#2563eb")
    b2 = ax.bar(x, low_rate, width=w, label="Safe Completion (Low Grip 0.3/0.4, 14 Rollouts)", color="#16a34a")
    b3 = ax.bar(x + w, coll_rate, width=w, label="Collision Rate (All 20 Rollouts)", color="#dc2626")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Stage 11 Closed-Loop LQR + OCD Benchmark (3 Models x 2 Inference Modes)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _read_ego_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keys = rows[0].keys()
    return {k: np.array([float(r[k]) for r in rows]) for k in keys}


def plot_case_comparison(
    case_id: str,
    seed: int,
    cohort_manifest: dict,
    run_root: Path,
    out_path: Path,
) -> None:
    case = next(c for c in cohort_manifest["cases"] if c["case_id"] == case_id)
    road = load_geometry(case["episode_path"])
    arms = [
        ("m0_nodyn_k1", "M0-NoDyn (K=1)", "#9ca3af", "--"),
        ("m1_ego_k1", "M1-Ego (K=1)", "#60a5fa", "--"),
        ("m2_fulldyn_k1", "M2-FullDyn (K=1)", "#f87171", "--"),
        ("m0_nodyn_k8", "M0-NoDyn (K=8)", "#374151", "-"),
        ("m1_ego_k8", "M1-Ego (K=8)", "#1d4ed8", "-"),
        ("m2_fulldyn_k8", "M2-FullDyn (K=8)", "#b91c1c", "-"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), dpi=160)
    # Top subplot: XY trajectory in scene-local coordinates
    obs_x, obs_y = road.obstacle_pose[0], road.obstacle_pose[1]
    ox, oy = road.obstacle.exterior.xy
    axes[0].fill(ox, oy, color="#111827", alpha=0.85, label="Static Obstacle")
    if hasattr(road.corridor, "geoms"):
        for g in road.corridor.geoms:
            cx, cy = g.exterior.xy
            axes[0].plot(cx, cy, color="#d1d5db", linewidth=0.8)
    else:
        cx, cy = road.corridor.exterior.xy
        axes[0].plot(cx, cy, color="#d1d5db", linewidth=0.8, label="Corridor Boundary")

    for arm, label, color, ls in arms:
        ego_csv = run_root / f"{case_id}_{arm}_seed{seed}" / "obstacle" / "ego_states.csv"
        if not ego_csv.exists():
            continue
        ego = _read_ego_csv(ego_csv)
        poses_glob = np.stack([ego["rear_axle_x_m"], ego["rear_axle_y_m"], ego["heading_rad"]], axis=-1)
        poses_loc = road.local_poses(poses_glob)
        axes[0].plot(poses_loc[:, 0], poses_loc[:, 1], label=label, color=color, linestyle=ls, linewidth=1.8)
        axes[1].plot(ego["time_s"], ego["rear_axle_vx_mps"], label=label, color=color, linestyle=ls, linewidth=1.6)
        axes[2].plot(ego["time_s"], np.abs(ego["rear_axle_vy_mps"]), label=label, color=color, linestyle=ls, linewidth=1.6)

    m = case["metadata"]
    axes[0].set_xlim(-5, max(obs_x + 45, 95))
    axes[0].set_ylim(-8.5, 8.5)
    axes[0].set_xlabel("Longitudinal x (m)")
    axes[0].set_ylabel("Lateral y (m)")
    axes[0].set_title(
        f"{case_id} (seed {seed}): lane={m['initial_lane']}, v0={m['initial_speed_mps']} m/s, "
        f"peak_scale={m['peak_scale']}, obs={m['obstacle_position']}"
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)

    axes[1].set_ylabel("Longitudinal vx (m/s)")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("|Lateral vy| (m/s)")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def verify_repository_integrity() -> dict:
    frozen = validate_frozen_selection()
    s08_manifest_sha = sha256(STAGE08_MANIFEST)
    s09_proto_sha = sha256(STAGE09_ROOT / "config" / "protocol.json")
    official_ckpt_sha = sha256(RELEASED_CHECKPOINT)
    model_cfg_sha = sha256(MODEL_CONFIG)
    baseline_sha = sha256(DATASET_BASELINE)
    return {
        "frozen_expert_selection_passed": frozen["passed"],
        "dataset_baseline_sha256": baseline_sha,
        "stage08_accepted_manifest_sha256": s08_manifest_sha,
        "stage09_protocol_sha256": s09_proto_sha,
        "official_checkpoint_sha256": official_ckpt_sha,
        "official_model_config_sha256": model_cfg_sha,
    }


def main() -> None:
    reports_dir = STAGE_ROOT / "reports"
    train_sum = json.loads((reports_dir / "training_summaries.json").read_text())
    cl_sum = json.loads((reports_dir / "closed_loop_results.json").read_text())
    cohort = json.loads((STAGE_ROOT / "config" / "cohort_manifest.json").read_text())

    plot_training_curves(train_sum, reports_dir / "training_curves.png")
    plot_closed_loop_bar_summary(cl_sum, reports_dir / "closed_loop_summary.png")
    for cid in ("val_case_00", "val_case_01", "val_case_03", "val_case_04"):
        plot_case_comparison(cid, 0, cohort, STAGE_ROOT / "runs" / "closed_loop_v1", reports_dir / f"{cid}_seed0.png")

    integrity = verify_repository_integrity()
    (reports_dir / "integrity.json").write_text(json.dumps(integrity, indent=2, sort_keys=True) + "\n")
    print("Generated plots and integrity check:", json.dumps(integrity, indent=2))


if __name__ == "__main__":
    main()
