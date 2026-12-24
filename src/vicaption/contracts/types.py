"""Core contract types and constants shared across all ViCaption-Pro modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

# Unified special token IDs enforced across ALL tokenizers and models
PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
UNK_ID: int = 3

PAD_TOKEN: str = "<pad>"
BOS_TOKEN: str = "<bos>"
EOS_TOKEN: str = "<eos>"
UNK_TOKEN: str = "<unk>"

SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)


@dataclass
class CanonicalSample:
    """Dataset-agnostic representation of an image and its Vietnamese captions."""

    image_id: str
    image_path: str
    split: str
    captions: list[str]
    captions_segmented: list[str]
    domain: str = "general"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "image_path": self.image_path,
            "split": self.split,
            "captions": self.captions,
            "captions_segmented": self.captions_segmented,
            "domain": self.domain,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CanonicalSample:
        return cls(
            image_id=str(data["image_id"]),
            image_path=str(data["image_path"]),
            split=str(data["split"]),
            captions=list(data["captions"]),
            captions_segmented=list(data.get("captions_segmented", data["captions"])),
            domain=str(data.get("domain", "general")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class EncoderOutput:
    """Standard visual encoder output tensor contract."""

    grid_features: torch.Tensor  # (B, N_patches, D_enc)
    global_feature: torch.Tensor  # (B, D_enc)
    spatial_hw: tuple[int, int]  # (H_grid, W_grid), N_patches == H_grid * W_grid


@dataclass
class DecoderStepOutput:
    """Standard caption decoder forward output tensor contract."""

    logits: torch.Tensor  # (B, L, Vocab_Size)
    attn_weights: torch.Tensor  # (B, L, N_patches), sums to 1.0 along N_patches
    past_key_values: Any = None


@dataclass
class CaptionPrediction:
    """End-to-end prediction returned by captioners and serving APIs."""

    caption: str
    tokens: list[str]
    token_heatmaps: list[list[list[float]]]  # Each token -> (H_grid, W_grid) in [0, 1]
    log_prob: float
    clip_confidence: float  # [0, 100] semantic grounding confidence score
    latency_ms: float
    model_id: str = "vicaption"
