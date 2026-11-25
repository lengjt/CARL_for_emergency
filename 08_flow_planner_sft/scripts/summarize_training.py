"""Export compact training/evaluation evidence and a training curve from a completed run."""
import argparse
import json
from pathlib import Path

from flow_sft.bootstrap import PACKAGE_ROOT
from flow_sft.index import sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=PACKAGE_ROOT / "runs/sft_nodyn_v1")
    args = parser.parse_args()
    run = args.run_dir
    report = json.loads((run / "training_report.json").read_text())
    best_epoch = min(report["history"], key=lambda row: row["validation"]["total_loss"])["epoch"]
    report["best_epoch_one_based"] = best_epoch + 1
    report["checkpoint_sha256"] = sha256(Path(report["checkpoint"]))
    report["provenance"] = json.loads((run / "provenance.json").read_text())
    report["config"] = json.loads((run / "resolved_config.json").read_text())
    import torch
    payload = torch.load(Path(report["checkpoint"]), map_location="cpu", weights_only=True)
    report["exported_weights"] = {}
    for key, filename in [("model", "model.pth"), ("ema_state_dict", "ema.pth")]:
        target = run / "checkpoints" / filename
        torch.save(payload[key], target)
        report["exported_weights"][key] = {"path": str(target), "sha256": sha256(target)}
    report["evaluation"] = {}
    for variant in ("official", "sft_nodyn"):
        result = json.loads((run / f"offline_{variant}_validation.json").read_text())
        report["evaluation"][variant] = {key: value for key, value in result.items() if key != "rows"}
        test_path = run / f"offline_{variant}_test.json"
        if test_path.exists():
            test = json.loads(test_path.read_text())
            report["evaluation"][f"{variant}_test"] = {key: value for key, value in test.items() if key != "rows"}
    comparison = run / "closed_loop/comparison.json"
    if comparison.exists():
        report["closed_loop"] = json.loads(comparison.read_text())
    earlier = run / "closed_loop_epoch10/comparison.json"
    if earlier.exists():
        report["closed_loop_epoch10"] = json.loads(earlier.read_text())
    report["model_selection"] = {
        "selected_research_baseline_epoch": best_epoch + 1,
        "selected_checkpoint": report["checkpoint"],
        "safety_validated": False,
        "reason": "Epoch 20 improves validation loss over epoch 10 and retains safe stop/pass completion in the same two representative cases. Both candidates fail the low-adhesion road-boundary case; this is a research baseline with an unresolved closed-loop failure.",
    }
    (PACKAGE_ROOT / "reports/sft_nodyn_v1.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    import matplotlib.pyplot as plt
    history = report["history"]
    epochs = [row["epoch"] + 1 for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [row["train"]["total_loss"] for row in history], label="Train")
    ax.plot(epochs, [row["validation"]["total_loss"] for row in history], label="Validation EMA")
    baseline = report["evaluation"]["official"]["flow_matching_loss"]["total_loss"]
    ax.axhline(baseline, ls="--", color="gray", label="Official validation")
    ax.set(xlabel="Epoch", ylabel="Flow Matching loss", yscale="log", title="SFT-NoDyn v1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PACKAGE_ROOT / "reports/sft_nodyn_v1_loss.png", dpi=160)
    plt.close(fig)
    print(json.dumps({"epochs": report["epochs_completed"], "best_epoch": best_epoch + 1,
                      "best_validation_loss": report["best_validation_loss"],
                      "checkpoint_sha256": report["checkpoint_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
