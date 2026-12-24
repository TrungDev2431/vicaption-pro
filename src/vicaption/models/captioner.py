"""Unified ViCaptioner wrapper exposing generate(), heatmaps, and safetensors persistence."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_model

from vicaption.contracts.interfaces import BaseCaptionDecoder, BaseTokenizer, BaseVisualEncoder
from vicaption.contracts.types import CaptionPrediction
from vicaption.models.decoding import (
    DecodedCandidate,
    beam_search_decode,
    clip_rerank_candidates,
    cosine_to_confidence_pct,
    greedy_decode,
)


def _format_token_heatmaps(
    attn_steps: list[torch.Tensor],
    spatial_hw: tuple[int, int],
) -> list[list[list[float]]]:
    h_grid, w_grid = spatial_hw
    heatmaps: list[list[list[float]]] = []
    for vec in attn_steps:
        if int(vec.numel()) == h_grid * w_grid:
            mat = vec.reshape(h_grid, w_grid).float()
        else:
            # Pad or truncate safely into square grid fallback
            side = max(1, int(math.ceil(vec.numel() ** 0.5)))
            padded = torch.zeros(side * side, dtype=torch.float32)
            padded[: vec.numel()] = vec.float()
            mat = padded.reshape(side, side)
        m_min = float(mat.min().item())
        m_max = float(mat.max().item())
        if m_max - m_min > 1e-8:
            mat = (mat - m_min) / (m_max - m_min)
        else:
            mat = torch.full_like(mat, 0.5)
        heatmaps.append(mat.round(decimals=4).tolist())
    return heatmaps


def load_state_dict_tied_strict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load safetensors state_dict strictly while handling tied embedding/lm_head keys.

    `safetensors.torch.save_model` stores only one copy of a shared tensor pair
    (`decoder.token_embed.weight` / `decoder.lm_head.weight`) and may pick either name.
    """
    patched = dict(state)
    tied_pairs = (
        ("decoder.token_embed.weight", "decoder.lm_head.weight"),
        ("token_embed.weight", "lm_head.weight"),
    )
    for k_a, k_b in tied_pairs:
        if k_a in patched and k_b not in patched:
            patched[k_b] = patched[k_a]
        elif k_b in patched and k_a not in patched:
            patched[k_a] = patched[k_b]
    model.load_state_dict(patched, strict=True)


class ViCaptioner(nn.Module):
    """High-level wrapper uniting encoder, decoder, tokenizer, decoding, and XAI maps."""

    def __init__(
        self,
        encoder: BaseVisualEncoder,
        decoder: BaseCaptionDecoder,
        tokenizer: BaseTokenizer,
        model_id: str = "vicaption",
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.config = config or {}

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": int(total), "trainable": int(trainable)}

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        strategy: str = "beam",
        beam_size: int = 3,
        max_len: int = 28,
        length_penalty: float = 0.7,
        no_repeat_ngram_size: int = 3,
        return_heatmaps: bool = True,
        rerank_beta: float = 0.0,
        image_embeds: torch.Tensor | None = None,
        text_embed_fn: Callable[[list[str]], torch.Tensor] | None = None,
    ) -> list[CaptionPrediction]:
        self.eval()
        t0 = time.perf_counter()
        enc_out = self.encoder(images)
        bsz = images.size(0)

        if strategy == "greedy" or beam_size <= 1:
            greedy = greedy_decode(
                self.decoder,
                enc_out,
                max_len=max_len,
                no_repeat_ngram_size=no_repeat_ngram_size,
                return_attn=return_heatmaps,
            )
            beam_lists = [[c] for c in greedy]
        else:
            beam_lists = beam_search_decode(
                self.decoder,
                enc_out,
                beam_size=beam_size,
                max_len=max_len,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                return_attn=return_heatmaps,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(max(1, bsz))
        predictions: list[CaptionPrediction] = []
        for i, cands in enumerate(beam_lists):
            if rerank_beta > 0.0 and image_embeds is not None and text_embed_fn is not None:
                cands = clip_rerank_candidates(
                    image_embed=image_embeds[i],
                    candidates=cands,
                    decode_fn=lambda ids: self.tokenizer.decode(ids, skip_special_tokens=True),
                    text_embed_fn=text_embed_fn,
                    beta=rerank_beta,
                    alpha=length_penalty,
                )
            best: DecodedCandidate = cands[0]
            caption = self.tokenizer.decode(best.token_ids, skip_special_tokens=True)
            tokens = [self.tokenizer.id_to_token(tid) for tid in best.token_ids]
            heatmaps = (
                _format_token_heatmaps(best.attn_steps, enc_out.spatial_hw)
                if return_heatmaps
                else []
            )
            conf = (
                cosine_to_confidence_pct(best.clip_score)
                if best.clip_score != 0.0
                else round(float(max(15.0, min(95.0, 100.0 * math.exp(best.log_prob / max(1, len(best.token_ids)))))), 1)
            )
            predictions.append(
                CaptionPrediction(
                    caption=caption,
                    tokens=tokens,
                    token_heatmaps=heatmaps,
                    log_prob=float(best.log_prob),
                    clip_confidence=conf,
                    latency_ms=round(elapsed_ms, 2),
                    model_id=self.model_id,
                )
            )
        return predictions

    def save_pretrained(self, save_dir: str | Path) -> None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_model(self, str(out / "model.safetensors"))
        with (out / "config.json").open("w", encoding="utf-8") as f:
            json.dump(
                {"model_id": self.model_id, "vocab_size": int(self.decoder.vocab_size), **self.config},
                f,
                ensure_ascii=False,
                indent=2,
            )

    def load_weights(self, weights_path: str | Path, strict: bool = False) -> None:
        p = Path(weights_path)
        state = load_file(str(p))
        self.load_state_dict(state, strict=strict)
