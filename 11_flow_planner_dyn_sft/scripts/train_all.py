"""Train M0, M1, M2 sequentially and run full offline validation & test evaluations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

STAGE_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE_ROOT))

from dyn_sft.bootstrap import RELEASED_CHECKPOINT, REPO_ROOT  # noqa: E402
from dyn_sft.evaluate_offline import evaluate_offline_split  # noqa: E402
from dyn_sft.model import build_dynamics_model  # noqa: E402
from dyn_sft.train import run_training  # noqa: E402


CONFIGS = (
    STAGE_ROOT / "config" / "m0_nodyn.yaml",
    STAGE_ROOT / "config" / "m1_ego.yaml",
    STAGE_ROOT / "config" / "m2_fulldyn.yaml",
)


def ensure_official_wrapped_ckpt(out_path: Path) -> Path:
    if out_path.exists():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model, _ = build_dynamics_model(
        device="cpu",
        conditioning_mode="none",
        cond_drop_prob=0.0,
        pretrained_checkpoint=RELEASED_CHECKPOINT,
    )
    torch.save(
        {
            "format_version": 2,
            "conditioning_mode": "none",
            "ema_state_dict": {f"module.{k}": v for k, v in model.state_dict().items()},
            "epoch": -1,
            "config": {"name": "official", "conditioning_mode": "none", "cond_drop_prob": 0.0},
        },
        out_path,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=["m0_nodyn", "m1_ego", "m2_fulldyn"])
    parser.add_argument("--skip-offline", action="store_true")
    args = parser.parse_args()

    training_summaries = {}
    for cfg_path in CONFIGS:
        cfg = yaml.safe_load(cfg_path.read_text())
        # Resolve relative paths from REPO_ROOT
        for key in ("pretrained_checkpoint", "split_path", "cache_dir", "output_dir"):
            if cfg.get(key) and not Path(cfg[key]).is_absolute():
                cfg[key] = str(REPO_ROOT / cfg[key])
        name = cfg["name"]
        if name not in args.models:
            continue
        report_file = Path(cfg["output_dir"]) / "training_report.json"
        if report_file.exists():
            print(f"[{name}] Reusing existing completed training report: {report_file}", flush=True)
            training_summaries[name] = json.loads(report_file.read_text())
        else:
            print(f"=== Starting formal training: {name} ===", flush=True)
            training_summaries[name] = run_training(cfg)

    reports_dir = STAGE_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "training_summaries.json").write_text(
        json.dumps(training_summaries, indent=2, sort_keys=True) + "\n"
    )

    if args.skip_offline:
        return

    official_ckpt = ensure_official_wrapped_ckpt(STAGE_ROOT / "runs" / "official_wrapped" / "ema.pth")
    eval_targets = [("official", official_ckpt)] + [
        (name, STAGE_ROOT / "runs" / name / "checkpoints" / "ema.pth")
        for name in ("m0_nodyn", "m1_ego", "m2_fulldyn")
        if (STAGE_ROOT / "runs" / name / "checkpoints" / "ema.pth").exists()
    ]

    offline_results = {}
    for model_name, ckpt in eval_targets:
        offline_results[model_name] = {}
        for split_name in ("validation", "test"):
            out_cache = STAGE_ROOT / "runs" / f"offline_{model_name}_{split_name}.json"
            if out_cache.exists():
                print(f"[offline] Reusing {out_cache}", flush=True)
                res = json.loads(out_cache.read_text())
            else:
                print(f"[offline] Evaluating {model_name} on {split_name} ...", flush=True)
                res = evaluate_offline_split(ckpt, split_name=split_name, num_candidates=8, device="cuda", seed=3402)
                out_cache.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
            offline_results[model_name][split_name] = res
            print(
                f"  -> {model_name}/{split_name}: FM_loss={res['fm_loss']['total_loss']:.5f}, "
                f"minADE={res['minADE_m']:.4f}m, minFDE={res['minFDE_m']:.4f}m, "
                f"seg0_speed_MAE={res['first_segment_speed_mae_mps']:.4f}m/s",
                flush=True,
            )

    (reports_dir / "offline_evaluation.json").write_text(
        json.dumps(offline_results, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
