"""Abstract base interfaces enforcing cross-team contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from vicaption.contracts.types import DecoderStepOutput, EncoderOutput


class BaseTokenizer(ABC):
    """Unified tokenizer contract for word-level and subword Vietnamese tokenizers."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Return total vocabulary size including special tokens."""

    @abstractmethod
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: int | None = None,
    ) -> list[int]:
        """Encode Vietnamese text into integer token IDs."""

    @abstractmethod
    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode integer token IDs back into clean detokenized Vietnamese text."""

    @abstractmethod
    def id_to_token(self, token_id: int) -> str:
        """Map a single token ID to its display string."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist tokenizer state to disk using UTF-8."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> BaseTokenizer:
        """Restore tokenizer state from disk."""


class BaseVisualEncoder(nn.Module, ABC):
    """Unified visual encoder contract producing spatial patch grids and global features."""

    d_model: int

    @abstractmethod
    def forward(self, images: torch.Tensor) -> EncoderOutput:
        """Encode RGB images (B, 3, H, W) into EncoderOutput."""

    @abstractmethod
    def freeze_backbone(self) -> None:
        """Freeze pretrained visual backbone parameters."""

    @abstractmethod
    def unfreeze_top_stages(self, n_stages: int = 2) -> None:
        """Unfreeze the top N stages/blocks for differential-LR fine-tuning."""


class BaseCaptionDecoder(nn.Module, ABC):
    """Unified caption decoder contract supporting both training forward and step decoding."""

    vocab_size: int
    d_model: int

    @abstractmethod
    def forward(
        self,
        encoder_out: EncoderOutput,
        input_ids: torch.Tensor,
        **kwargs: Any,
    ) -> DecoderStepOutput:
        """Run teacher-forced or autoregressive forward pass."""

    @abstractmethod
    def init_state(self, encoder_out: EncoderOutput) -> Any:
        """Initialize recurrent or KV-cache decoding state from EncoderOutput."""

    @abstractmethod
    def step(
        self,
        prev_token: torch.Tensor,
        state: Any,
        encoder_out: EncoderOutput,
        return_attn_weights: bool = True,
    ) -> tuple[torch.Tensor, Any, torch.Tensor]:
        """Execute a single autoregressive decoding step.

        Returns:
            logits: (B, Vocab_Size)
            next_state: updated decoder state
            attn_weights: (B, N_patches) normalized attention distribution
        """
