"""1-batch CUDA smoke check verifying forward/backward, finite gradients, EMA, and dynamic sensitivity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

STAGE_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE_ROOT))

from dyn_sft.bootstrap import RELEASED_CHECKPOINT, STAGE08_CACHE_DIR  # noqa: E402
from dyn_sft.data import (  # noqa: E402
    DynExpertFlowDataset,
    collect_dyn_batch,
    load_accepted_records,
    load_dynamics_lookup,
)
from dyn_sft.model import (  # noqa: E402
    ExponentialMovingAverage,
    build_dynamics_model,
    build_optimizer,
    load_dyn_inference_checkpoint,
    save_dyn_checkpoint,
)
from dyn_sft.train import loss_components, set_seed  # noqa: E402


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not visible; run with host GPU access.")
    set_seed(3402)
    records = load_accepted_records()[:16]
    lookup = load_dynamics_lookup(records)
    ds = DynExpertFlowDataset(records, lookup, cache_dir=STAGE08_CACHE_DIR)
    batch_data, batch_dyn = next(iter(DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collect_dyn_batch)))
    batch_data = batch_data.to("cuda")
    batch_dyn = batch_dyn.to("cuda")

    model, preload = build_dynamics_model(
        device="cuda",
        conditioning_mode="full_dyn",
        cond_drop_prob=0.0,
        pretrained_checkpoint=RELEASED_CHECKPOINT,
    )
    opt = build_optimizer(model, encoder_lr=3e-6, decoder_lr=1e-5, dynamics_lr=5e-4)
    ema = ExponentialMovingAverage(model, decay=0.9)

    losses = []
    model.train()
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        vals = loss_components(model, batch_data, batch_dyn)
        vals["total_loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        assert torch.isfinite(grad_norm)
        opt.step()
        ema.update(model)
        losses.append(float(vals["total_loss"].detach().cpu()))

    ckpt_path = STAGE_ROOT / "runs" / "smoke_cuda" / "best.pth"
    save_dyn_checkpoint(
        ckpt_path,
        model,
        ema,
        opt,
        None,
        epoch=0,
        metrics={"losses": losses},
        config={"conditioning_mode": "full_dyn", "cond_drop_prob": 0.0, "dynamics_mlp_dim": 128},
    )
    loaded, _ = load_dyn_inference_checkpoint(ckpt_path, device="cuda")

    x_init = torch.randn((8, 7, 20, 4), device="cuda")
    dyn_a = batch_dyn.clone()
    dyn_b = batch_dyn.clone()
    dyn_b[:, 0] += 6.0  # change vx
    dyn_c = batch_dyn.clone()
    dyn_c[:, 4] = 0.30  # change peak_scale
    dyn_a[:, 4] = 1.00

    with torch.no_grad():
        out_a = loaded.forward_inference(batch_data, dynamics_condition=dyn_a, use_cfg=True, cfg_weight=1.0, x_init=x_init)
        out_b = loaded.forward_inference(batch_data, dynamics_condition=dyn_b, use_cfg=True, cfg_weight=1.0, x_init=x_init)
        out_c = loaded.forward_inference(batch_data, dynamics_condition=dyn_c, use_cfg=True, cfg_weight=1.0, x_init=x_init)

    vx_diff = float(torch.max(torch.abs(out_a - out_b)).cpu())
    scale_diff = float(torch.max(torch.abs(out_a - out_c)).cpu())
    assert vx_diff > 1e-4, f"Expected non-zero vx response after gradient steps, got {vx_diff}"
    assert scale_diff > 1e-4, f"Expected non-zero peak_scale response after gradient steps, got {scale_diff}"

    report = {
        "device": torch.cuda.get_device_name(0),
        "pretrained_tensors": preload["tensor_count"],
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "max_abs_vx_output_diff": vx_diff,
        "max_abs_scale_output_diff": scale_diff,
        "passed": True,
    }
    out_report = STAGE_ROOT / "reports" / "smoke_cuda.json"
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
