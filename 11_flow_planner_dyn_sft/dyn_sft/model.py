"""Single-pathway chunk-aware Zero-Init AdaLN dynamics conditioning for Flow Planner."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .bootstrap import MODEL_CONFIG, RELEASED_CHECKPOINT
from flow_planner.data.dataset.nuplan import NuPlanDataSample
from flow_planner.model.model_utils.traj_tool import assemble_actions, traj_chunking

ConditioningMode = Literal["none", "ego", "full_dyn"]


def softclamp(x: torch.Tensor, limit: float = 3.0) -> torch.Tensor:
    return torch.tanh(x / limit) * limit


def normalize_dynamics_condition(raw: torch.Tensor, mode: ConditioningMode) -> torch.Tensor:
    """Physically scaled normalization with strict channel isolation per mode.

    Columns of `raw` (B, 5):
      0: longitudinal_velocity_mps
      1: lateral_velocity_mps
      2: yaw_rate_radps
      3: tire_steering_angle_rad
      4: ocd_internal_mf52_peak_scale
    """
    if raw.ndim != 2 or raw.shape[-1] != 5:
        raise ValueError(f"Expected (B, 5) dynamics tensor, got {tuple(raw.shape)}")
    if mode == "none":
        return torch.zeros_like(raw, dtype=torch.float32)

    # Read only the first 4 columns for ego states so `peak_scale` (col 4) is never touched in `ego` mode.
    vx = (raw[:, 0].float() - 10.0) / 5.0
    vy = softclamp(raw[:, 1].float() / 1.0, 3.0)
    yaw_rate = softclamp(raw[:, 2].float() / 0.5, 3.0)
    steer = softclamp(raw[:, 3].float() / 0.30, 3.0)

    if mode == "ego":
        scale = torch.zeros_like(vx)
    elif mode == "full_dyn":
        scale = (raw[:, 4].float() - 0.65) / 0.35
    else:
        raise ValueError(f"Unsupported conditioning mode: {mode}")

    return torch.stack([vx, vy, yaw_rate, steer, scale], dim=-1)


class DynamicsConditionEmbedder(nn.Module):
    """Maps 5D dynamics condition + active indicator to 7 chunk-specific AdaLN offsets (B, P, D)."""

    def __init__(
        self,
        mode: ConditioningMode,
        hidden_dim: int = 256,
        mlp_dim: int = 128,
        cond_drop_prob: float = 0.20,
    ):
        super().__init__()
        if mode not in ("none", "ego", "full_dyn"):
            raise ValueError(f"Invalid conditioning mode: {mode}")
        self.mode: ConditioningMode = mode
        self.hidden_dim = hidden_dim
        self.cond_drop_prob = float(cond_drop_prob)

        self.trunk = nn.Sequential(
            nn.Linear(6, mlp_dim),
            nn.SiLU(),
            nn.Linear(mlp_dim, hidden_dim),
        )
        self.chunk_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.trunk:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        # Strict Zero-Init on the final projection guarantees exact official equivalence at step 0.
        final_linear = self.chunk_proj[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.zeros_(final_linear.weight)
        nn.init.zeros_(final_linear.bias)

    def forward(
        self,
        raw_dyn: torch.Tensor | None,
        action_pe: torch.Tensor,
        is_training: bool,
        use_cfg_doubled: bool = False,
    ) -> torch.Tensor:
        """Compute `dyn_action` of shape (B_eff, P, D) matching `action_pe`."""
        b_eff, num_chunks, dim = action_pe.shape
        if self.mode == "none" or raw_dyn is None:
            return torch.zeros((b_eff, num_chunks, dim), device=action_pe.device, dtype=action_pe.dtype)

        raw_dyn = raw_dyn.to(device=action_pe.device, dtype=torch.float32)
        c_norm = normalize_dynamics_condition(raw_dyn, self.mode)
        b_base = c_norm.shape[0]

        if is_training:
            if b_eff != b_base:
                raise RuntimeError(f"Training batch size mismatch: action_pe={b_eff} vs dyn={b_base}")
            if self.cond_drop_prob > 0.0:
                keep = (torch.rand((b_base, 1), device=action_pe.device) >= self.cond_drop_prob).float()
            else:
                keep = torch.ones((b_base, 1), device=action_pe.device, dtype=torch.float32)
        else:
            if use_cfg_doubled:
                if b_eff != 2 * b_base:
                    raise RuntimeError(f"CFG batch size mismatch: action_pe={b_eff} vs 2*dyn={2 * b_base}")
                c_norm = torch.cat([c_norm, torch.zeros_like(c_norm)], dim=0)
                keep = torch.cat(
                    [
                        torch.ones((b_base, 1), device=action_pe.device, dtype=torch.float32),
                        torch.zeros((b_base, 1), device=action_pe.device, dtype=torch.float32),
                    ],
                    dim=0,
                )
            else:
                if b_eff != b_base:
                    raise RuntimeError(f"Inference batch size mismatch: action_pe={b_eff} vs dyn={b_base}")
                keep = torch.ones((b_base, 1), device=action_pe.device, dtype=torch.float32)

        features_in = torch.cat([c_norm * keep, keep], dim=-1)
        h = self.trunk(features_in).unsqueeze(1)  # (B_eff, 1, D)
        dyn_action = self.chunk_proj(h + action_pe) * keep.unsqueeze(1)  # (B_eff, P, D)
        return dyn_action


class DynamicsFlowPlanner(nn.Module):
    """Wraps unmodified official FlowPlanner and injects `dyn_action` strictly into ego_traj_conds + FinalLayer."""

    def __init__(
        self,
        base_model: nn.Module,
        conditioning_mode: ConditioningMode = "none",
        cond_drop_prob: float = 0.20,
        mlp_dim: int = 128,
    ):
        super().__init__()
        self.base = base_model
        self.conditioning_mode: ConditioningMode = conditioning_mode
        hidden_dim = int(self.base.model_decoder.hidden_dim)
        self.dynamics_embedder = DynamicsConditionEmbedder(
            mode=conditioning_mode,
            hidden_dim=hidden_dim,
            mlp_dim=mlp_dim,
            cond_drop_prob=cond_drop_prob,
        )

    @property
    def device(self):
        return self.base.device

    def decode_with_dynamics(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        raw_dyn: torch.Tensor | None,
        is_training: bool,
        use_cfg_doubled: bool,
        **model_extra,
    ) -> torch.Tensor:
        dec = self.base.model_decoder
        b_eff = x.shape[0]
        x_flat = x.to(torch.float32).reshape(b_eff, x.shape[1], -1)
        encodings = list(model_extra["encodings"])
        attn_dist = model_extra["token_dist"]
        masks = list(model_extra["masks"])
        cfg_flags = model_extra["cfg_flags"].reshape(b_eff)
        cfg_embedding = dec.cfg_embedding(cfg_flags).unsqueeze(-2)
        routes_cond = model_extra["routes_cond"]

        x_proj = dec.preproj(x_flat)
        encodings.append(x_proj)
        masks.append(None)

        time_cond = dec.t_embedder(t).unsqueeze(1)
        routes_cond = routes_cond.unsqueeze(1)
        base_action_pe = dec.action_pe.unsqueeze(0).repeat(b_eff, 1, 1)

        dyn_action = self.dynamics_embedder(
            raw_dyn=raw_dyn,
            action_pe=base_action_pe,
            is_training=is_training,
            use_cfg_doubled=use_cfg_doubled,
        )
        # Crucial physical boundary:
        # `other_modality_conds` inside `dec.dit` receives ONLY `time_cond + routes_cond` (pure scene geometry).
        # `ego_traj_conds` and `FinalLayer` receive `action_pe + dyn_action`.
        action_encoding = base_action_pe + dyn_action
        y = time_cond + routes_cond + action_encoding + cfg_embedding

        agents_token, lanes_token, x_token = dec.dit(
            modality_tokens=encodings,
            modality_masks=masks,
            time_cond=time_cond,
            routes_cond=routes_cond,
            action_encoding=action_encoding,
            cfg_embedding=cfg_embedding,
            attn_dist=attn_dist,
        )
        agents_token = dec.agents_in_proj(agents_token)
        lanes_token = dec.lane_in_proj(lanes_token)
        kv_token = torch.cat([agents_token, lanes_token], dim=1)
        key_mapping_mask = torch.cat([masks[i] for i in range(len(masks) - 1)], dim=1)
        x_token = dec.post_fusion(x_token, kv_token, ~key_mapping_mask)
        prediction = dec.final_layer(x_token, y)
        return prediction.reshape(b_eff, x.shape[1], -1, dec.planner_params["state_dim"])

    def forward_train(
        self, data: NuPlanDataSample, dynamics_condition: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        fp = self.base
        bsz = data.ego_current.shape[0]
        roll_dice = torch.rand((bsz, 1))
        cfg_flags = (roll_dice > fp.cfg_prob).to(torch.int32).to(fp.device)
        model_inputs, gt = fp.prepare_model_input(cfg_flags, data, use_cfg=False, is_training=True)
        encoder_inputs = fp.extract_encoder_inputs(model_inputs)
        encoder_outputs = fp.encoder(**encoder_inputs)
        decoder_extra = fp.extract_decoder_inputs(encoder_outputs, model_inputs)

        noised_traj, target, t = fp.flow_ode.sample(gt[:, :, 1:, :], fp._model_type)
        noised_tokens = torch.cat(
            traj_chunking(noised_traj, fp.planner_params["action_len"], fp.planner_params["action_overlap"]),
            dim=1,
        )
        target_tokens = torch.cat(
            traj_chunking(target, fp.planner_params["action_len"], fp.planner_params["action_overlap"]),
            dim=1,
        )

        prediction = self.decode_with_dynamics(
            noised_tokens,
            t,
            raw_dyn=dynamics_condition,
            is_training=True,
            use_cfg_doubled=False,
            **decoder_extra,
        )

        batch_loss = fp.basic_loss(prediction, target_tokens)
        loss = torch.sum(batch_loss, dim=-1)
        loss_dict = {
            "batch_loss": batch_loss,
            "ego_planning_loss": loss.mean(),
        }
        overlap = fp.planner_params["action_overlap"]
        if overlap > 0:
            c_terms = [
                torch.mean(
                    torch.sum(
                        fp.basic_loss(prediction[:, i : i + 1, -overlap:, :], prediction[:, i + 1 : i + 2, :overlap, :]),
                        dim=-1,
                    )
                )
                for i in range(0, prediction.shape[1] - 2)
            ]
            loss_dict["consistency_loss"] = sum(c_terms) / len(c_terms)
        else:
            loss_dict["consistency_loss"] = torch.tensor(0.0, device=loss.device)
        if torch.isnan(loss).any():
            raise RuntimeError("NaN detected in ego_planning_loss")
        return prediction, loss_dict

    def forward_inference(
        self,
        data: NuPlanDataSample,
        dynamics_condition: torch.Tensor | None = None,
        use_cfg: bool = True,
        cfg_weight: float | None = None,
        x_init: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fp = self.base
        bsz = data.ego_current.shape[0]
        if use_cfg:
            cfg_flags = torch.cat(
                [torch.ones((bsz,), device=fp.device), torch.zeros((bsz,), device=fp.device)], dim=0
            ).to(torch.int32)
        else:
            cfg_flags = torch.ones((bsz,), device=fp.device).to(torch.int32)

        model_inputs, _ = fp.prepare_model_input(cfg_flags, data, use_cfg, is_training=False)
        encoder_inputs = fp.extract_encoder_inputs(model_inputs)
        encoder_outputs = fp.encoder(**encoder_inputs)
        decoder_extra = fp.extract_decoder_inputs(encoder_outputs, model_inputs)

        if x_init is None:
            x_init = torch.randn(
                (bsz, fp.action_num, fp.planner_params["action_len"], fp.planner_params["state_dim"]),
                device=fp.device,
            )

        def decoder_fn(x, t, **extra):
            return self.decode_with_dynamics(
                x,
                t,
                raw_dyn=dynamics_condition,
                is_training=False,
                use_cfg_doubled=bool(use_cfg),
                **extra,
            )

        prev_weight = fp.flow_ode.cfg_weight
        if cfg_weight is not None:
            fp.flow_ode.cfg_weight = cfg_weight
        try:
            sample = fp.flow_ode.generate(
                x_init,
                decoder_fn,
                fp._model_type,
                use_cfg=use_cfg,
                **decoder_extra,
            )
        finally:
            fp.flow_ode.cfg_weight = prev_weight

        sample = assemble_actions(
            sample,
            fp.planner_params["future_len"],
            fp.planner_params["action_len"],
            fp.planner_params["action_overlap"],
            fp.planner_params["state_dim"],
            fp.assemble_method,
        )
        return fp.data_processor.state_postprocess(sample)

    def forward(
        self,
        data: NuPlanDataSample,
        dynamics_condition: torch.Tensor | None = None,
        mode: str = "train",
        **params,
    ):
        if mode == "train":
            return self.forward_train(data, dynamics_condition=dynamics_condition)
        if mode == "inference":
            return self.forward_inference(
                data,
                dynamics_condition=dynamics_condition,
                use_cfg=params.get("use_cfg", True),
                cfg_weight=params.get("cfg_weight", None),
                x_init=params.get("x_init", None),
            )
        raise ValueError(f"Unknown forward mode: {mode}")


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


def strip_module_prefix(weights: dict) -> dict:
    return {key.removeprefix("module."): value for key, value in weights.items()}


def _extract_weights(checkpoint) -> tuple[dict, str]:
    if isinstance(checkpoint, dict) and "ema_state_dict" in checkpoint:
        return checkpoint["ema_state_dict"], "ema_state_dict"
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint["model"], "model"
    return checkpoint, "flat_state_dict"


def build_dynamics_model(
    device: str,
    conditioning_mode: ConditioningMode = "none",
    cond_drop_prob: float = 0.20,
    mlp_dim: int = 128,
    pretrained_checkpoint: Path | None = RELEASED_CHECKPOINT,
) -> tuple[DynamicsFlowPlanner, dict]:
    cfg = official_config(device)
    base_model = instantiate(cfg.model).to(device)
    preload_report = {"loaded": False}
    if pretrained_checkpoint is not None:
        ckpt = torch.load(pretrained_checkpoint, map_location="cpu", weights_only=True)
        weights, source = _extract_weights(ckpt)
        clean_weights = strip_module_prefix(weights)
        incompat = base_model.load_state_dict(clean_weights, strict=False)
        preload_report = {
            "loaded": True,
            "path": str(pretrained_checkpoint),
            "source": source,
            "tensor_count": len(clean_weights),
            "missing_keys": list(incompat.missing_keys),
            "unexpected_keys": list(incompat.unexpected_keys),
        }
        if preload_report["missing_keys"] or preload_report["unexpected_keys"]:
            raise RuntimeError(f"Strict base pretrained load failed: {preload_report}")
    model = DynamicsFlowPlanner(
        base_model=base_model,
        conditioning_mode=conditioning_mode,
        cond_drop_prob=cond_drop_prob,
        mlp_dim=mlp_dim,
    ).to(device)
    return model, preload_report


def build_optimizer(
    model: DynamicsFlowPlanner,
    encoder_lr: float = 3.0e-6,
    decoder_lr: float = 1.0e-5,
    dynamics_lr: float = 1.0e-4,
    weight_decay: float = 1.0e-4,
) -> torch.optim.Optimizer:
    enc_params = list(model.base.model_encoder.parameters())
    dec_params = list(model.base.model_decoder.parameters())
    dyn_params = list(model.dynamics_embedder.parameters())
    groups = [
        {"params": enc_params, "lr": encoder_lr, "name": "encoder"},
        {"params": dec_params, "lr": decoder_lr, "name": "decoder"},
        {"params": dyn_params, "lr": dynamics_lr, "name": "dynamics_embedder"},
    ]
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        src = model.state_dict()
        for key, value in self.shadow.state_dict().items():
            tensor = src[key].detach()
            if value.is_floating_point():
                value.mul_(self.decay).add_(tensor, alpha=1.0 - self.decay)
            else:
                value.copy_(tensor)

    def state_dict(self) -> dict:
        return {f"module.{k}": v for k, v in self.shadow.state_dict().items()}

    def load_state_dict(self, state: dict) -> None:
        incompat = self.shadow.load_state_dict(strip_module_prefix(state), strict=False)
        if incompat.missing_keys or incompat.unexpected_keys:
            raise RuntimeError(f"EMA load mismatch: {incompat}")


def save_dyn_checkpoint(
    path: Path,
    model: DynamicsFlowPlanner,
    ema: ExponentialMovingAverage,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    metrics: dict,
    config: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 2,
            "conditioning_mode": model.conditioning_mode,
            "model": {f"module.{k}": v for k, v in model.state_dict().items()},
            "ema_state_dict": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "metrics": metrics,
            "config": config,
        },
        path,
    )


def load_dyn_inference_checkpoint(path: Path, device: str) -> tuple[DynamicsFlowPlanner, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    mode: ConditioningMode = ckpt.get("conditioning_mode", cfg.get("conditioning_mode", "none"))
    model, _ = build_dynamics_model(
        device=device,
        conditioning_mode=mode,
        cond_drop_prob=float(cfg.get("cond_drop_prob", 0.20)),
        mlp_dim=int(cfg.get("dynamics_mlp_dim", 128)),
        pretrained_checkpoint=None,
    )
    weights, source = _extract_weights(ckpt)
    incompat = model.load_state_dict(strip_module_prefix(weights), strict=False)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(f"Inference checkpoint load mismatch: {incompat}")
    model.eval()
    return model, {"path": str(path), "source": source, "conditioning_mode": mode, "config": cfg}
