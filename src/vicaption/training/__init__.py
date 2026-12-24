"""Training module exports."""

from vicaption.training.ema import ModelEMA
from vicaption.training.losses import (
    DoublyStochasticAttentionLoss,
    LabelSmoothingCrossEntropy,
    MultiSampleSCSTLoss,
)
from vicaption.training.optim import build_differential_optimizer, build_warmup_cosine_scheduler
from vicaption.training.trainer import CaptionTrainer

__all__ = [
    "ModelEMA",
    "LabelSmoothingCrossEntropy",
    "DoublyStochasticAttentionLoss",
    "MultiSampleSCSTLoss",
    "build_differential_optimizer",
    "build_warmup_cosine_scheduler",
    "CaptionTrainer",
]
