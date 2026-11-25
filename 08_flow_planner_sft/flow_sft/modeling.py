"""Official model construction, strict checkpoint loading, EMA, and optimizer groups."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .bootstrap import MODEL_CONFIG, RELEASED_CHECKPOINT


def official_config(device: str):
    config = OmegaConf.load(MODEL_CONFIG)
    config = OmegaConf.merge(
        config,
        {
            "device": device,
            "data": {
                "dataset": {
                    "train": {"future_downsampling_method": "uniform", "predicted_neighbor_num": 0}
                }
            },
        },
    )
    config.model.device = device
    config.model.model_decoder.device = device
    config.model.flow_ode.time_sampler.device = device
    config.core.device = device
    config.core.input_aug.device = device
    return config


def build_official_model(device: str):
    config = official_config(device)
    model = instantiate(config.model).to(device)
    return model, config


def _checkpoint_weights(checkpoint) -> tuple[dict, str]:
    if isinstance(checkpoint, dict) and "ema_state_dict" in checkpoint:
        return checkpoint["ema_state_dict"], "ema_state_dict"
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint["model"], "model"
    return checkpoint, "flat_state_dict"


def strip_module_prefix(weights: dict) -> dict:
    return {key.removeprefix("module."): value for key, value in weights.items()}


def load_checkpoint_strict(model, path: Path = RELEASED_CHECKPOINT) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights, source = _checkpoint_weights(checkpoint)
    incompatible = model.load_state_dict(strip_module_prefix(weights), strict=False)
    report = {
        "path": str(path),
        "source": source,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "tensor_count": len(weights),
    }
    if report["missing_keys"] or report["unexpected_keys"]:
        raise RuntimeError(f"Refusing partial checkpoint load: {report}")
    return report


def optimizer_for_sft(model, encoder_lr: float, decoder_lr: float, weight_decay: float):
    encoder = list(model.model_encoder.parameters())
    decoder = list(model.model_decoder.parameters())
    known = {id(parameter) for parameter in encoder + decoder}
    other = [parameter for parameter in model.parameters() if parameter.requires_grad and id(parameter) not in known]
    groups = [
        {"params": encoder, "lr": encoder_lr, "name": "encoder"},
        {"params": decoder, "lr": decoder_lr, "name": "decoder"},
    ]
    if other:
        groups.append({"params": other, "lr": decoder_lr, "name": "other"})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


class ExponentialMovingAverage:
    def __init__(self, model, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model) -> None:
        model_state = model.state_dict()
        for key, value in self.shadow.state_dict().items():
            source = model_state[key].detach()
            if value.is_floating_point():
                value.mul_(self.decay).add_(source, alpha=1.0 - self.decay)
            else:
                value.copy_(source)

    def state_dict(self, module_prefix: bool = False) -> dict:
        state = self.shadow.state_dict()
        return {f"module.{key}" if module_prefix else key: value for key, value in state.items()}

    def load_state_dict(self, state: dict) -> None:
        incompatible = self.shadow.load_state_dict(strip_module_prefix(state), strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"Invalid EMA state: {incompatible}")


def save_training_checkpoint(
    path: Path, model, ema: ExponentialMovingAverage, optimizer, scheduler, epoch: int, metrics: dict, config: dict
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model": {f"module.{key}": value for key, value in model.state_dict().items()},
            "ema_state_dict": ema.state_dict(module_prefix=True),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "metrics": metrics,
            "config": config,
        },
        path,
    )


def resume_training_checkpoint(path: Path, model, ema, optimizer, scheduler, device: str) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    incompatible = model.load_state_dict(strip_module_prefix(checkpoint["model"]), strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Invalid resume model state: {incompatible}")
    ema.load_state_dict(checkpoint["ema_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return {"epoch": int(checkpoint["epoch"]), "metrics": checkpoint.get("metrics", {})}
