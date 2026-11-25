from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from flow_sft.adapter import EXPECTED_SHAPES, ExpertFlowDataset
from flow_sft.index import build_index


def test_real_adapter_shapes_time_alignment_and_future_label():
    record = build_index()[0]
    sample, audit = ExpertFlowDataset([record]).adapt(record)
    for name, shape in EXPECTED_SHAPES.items():
        assert tuple(getattr(sample, name).shape) == shape
    assert audit["solution_id"] == record.solution_id
    assert sample.ego_future.shape == (80, 3)
    assert torch.isfinite(sample.ego_future).all()
    # The first label is t=0.1, not the current t=0 query point.
    assert 0.0 < float(torch.linalg.vector_norm(sample.ego_future[0, :2])) < 5.0


def test_multiple_accepted_solutions_remain_independent():
    records = build_index()
    by_planning = defaultdict(list)
    for record in records:
        by_planning[record.planning_sample_id].append(record)
    modes = next(rows for rows in by_planning.values() if len(rows) > 1)
    assert len({row.solution_id for row in modes}) == len(modes)
    trajectories = [ExpertFlowDataset([row]).adapt(row)[0].ego_future.numpy() for row in modes[:2]]
    assert not np.allclose(trajectories[0], trajectories[1])


def test_local_current_state_origin_and_heading_encoding():
    record = build_index()[0]
    sample = ExpertFlowDataset([record])[0]
    assert torch.allclose(sample.ego_current[:2], torch.zeros(2), atol=1e-5)
    assert torch.allclose(sample.ego_current[2:4], torch.tensor([1.0, 0.0]), atol=1e-5)
