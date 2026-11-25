import random

import numpy as np
import torch

from flow_sft.training import validation_loss


class Batch:
    def __init__(self, count):
        self.ego_current = torch.zeros(count, 16)

    def to(self, device):
        return self


class Model:
    def eval(self):
        return self

    def __call__(self, batch, mode):
        loss = torch.tensor(float(batch.ego_current.shape[0])) + torch.rand(())
        return None, {"ego_planning_loss": loss, "consistency_loss": torch.tensor(0.0)}


def test_validation_repeats_without_consuming_training_rng():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    expected = torch.rand(())
    torch.manual_seed(123)
    first = validation_loss(Model(), [Batch(2), Batch(1)], "cpu", seed=42)
    assert torch.equal(torch.rand(()), expected)
    second = validation_loss(Model(), [Batch(2), Batch(1)], "cpu", seed=42)
    assert first == second
    torch.manual_seed(42)
    weighted = ((2 + torch.rand(())) * 2 + (1 + torch.rand(()))) / 3
    assert abs(first["total_loss"] - float(weighted)) < 1e-6
