"""Differential learning rate optimizer groups and warmup-cosine LR scheduler."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR


def build_differential_optimizer(
    model: nn.Module,
    lr_encoder: float = 1e-5,
    lr_decoder: float = 3e-4,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.98),
) -> torch.optim.AdamW:
    """Build AdamW with separate learning rates for visual encoder and decoder/head."""
    no_decay_keys = ("bias", "norm", "ln", "embedding")
    groups: list[dict] = []

    enc_decay: list[nn.Parameter] = []
    enc_nodecay: list[nn.Parameter] = []
    dec_decay: list[nn.Parameter] = []
    dec_nodecay: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_enc = name.startswith("encoder.")
        is_nodecay = param.ndim <= 1 or any(k in name.lower() for k in no_decay_keys)
        if is_enc:
            (enc_nodecay if is_nodecay else enc_decay).append(param)
        else:
            (dec_nodecay if is_nodecay else dec_decay).append(param)

    if enc_decay:
        groups.append({"params": enc_decay, "lr": lr_encoder, "weight_decay": weight_decay})
    if enc_nodecay:
        groups.append({"params": enc_nodecay, "lr": lr_encoder, "weight_decay": 0.0})
    if dec_decay:
        groups.append({"params": dec_decay, "lr": lr_decoder, "weight_decay": weight_decay})
    if dec_nodecay:
        groups.append({"params": dec_nodecay, "lr": lr_decoder, "weight_decay": 0.0})

    if not groups:
        raise ValueError("No trainable parameters found when building optimizer.")
    return torch.optim.AdamW(groups, betas=betas)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio."""
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)
