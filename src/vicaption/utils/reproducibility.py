"""Reproducibility, device detection, and AMP dtype utilities."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    """Deterministic worker initialization callback for PyTorch DataLoader."""
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(preferred: str = "auto") -> torch.device:
    """Resolve torch.device in a cross-platform, hardware-agnostic manner."""
    pref = preferred.lower().strip()
    if pref != "auto":
        if pref.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        if pref == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            return torch.device("cpu")
        return torch.device(pref)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def is_native_bf16_supported(device: torch.device | None = None) -> bool:
    """Return True only when the CUDA device natively supports BF16 (compute capability >= 8.0)."""
    if not torch.cuda.is_available():
        return False
    dev_idx = (
        device.index
        if (device is not None and device.type == "cuda" and device.index is not None)
        else None
    )
    major, _ = (
        torch.cuda.get_device_capability(dev_idx)
        if dev_idx is not None
        else torch.cuda.get_device_capability()
    )
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def resolve_amp_dtype(
    device: torch.device,
    requested: str = "auto",
) -> tuple[bool, torch.dtype | None, bool]:
    """Return (use_amp, autocast_dtype, use_grad_scaler) safely for current hardware."""
    req = requested.lower().strip()
    if req in {"none", "off", "fp32", "float32"} or device.type != "cuda":
        return False, None, False

    bf16_ok = is_native_bf16_supported(device)
    if req in {"bf16", "bfloat16"}:
        if bf16_ok:
            return True, torch.bfloat16, False
        return True, torch.float16, True
    if req in {"fp16", "float16"}:
        return True, torch.float16, True

    # auto on CUDA
    if bf16_ok:
        return True, torch.bfloat16, False
    return True, torch.float16, True
