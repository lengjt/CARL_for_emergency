from __future__ import annotations

import torch

from flow_sft.adapter import ExpertFlowDataset
from flow_sft.index import build_index
from flow_sft.modeling import build_official_model, load_checkpoint_strict
from flow_planner.data.utils.collect import collect_batch


def test_released_weights_strict_cpu_forward_80_points():
    sample = ExpertFlowDataset(build_index()[:1])[0]
    batch = collect_batch([sample])
    model, _ = build_official_model("cpu")
    report = load_checkpoint_strict(model)
    assert report["missing_keys"] == []
    assert report["unexpected_keys"] == []
    model.eval()
    with torch.no_grad():
        output = model(batch, mode="inference", use_cfg=False, cfg_weight=1.0)
    assert output.shape == (1, 1, 80, 4)
    assert torch.isfinite(output).all()
