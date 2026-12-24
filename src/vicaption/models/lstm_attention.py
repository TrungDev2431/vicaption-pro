"""Tier 1 Decoder: Adaptive Spatial Bahdanau Attention + LSTM Decoder."""

from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vicaption.contracts.interfaces import BaseCaptionDecoder
from vicaption.contracts.types import PAD_ID, DecoderStepOutput, EncoderOutput


class AdaptiveBahdanauAttention(nn.Module):
    """Additive Bahdanau attention with optional Visual Sentinel gate beta_t."""

    def __init__(
        self,
        d_enc: int,
        d_hidden: int,
        d_attn: int = 256,
        use_visual_sentinel: bool = True,
    ) -> None:
        super().__init__()
        self.use_visual_sentinel = use_visual_sentinel
        self.enc_proj = nn.Linear(d_enc, d_attn)
        self.dec_proj = nn.Linear(d_hidden, d_attn)
        self.score = nn.Linear(d_attn, 1)
        self.gate = nn.Linear(d_hidden, d_enc) if use_visual_sentinel else None

    def forward(
        self,
        grid_features: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # grid_features: (B, N, D_enc), hidden: (B, D_hidden)
        att1 = self.enc_proj(grid_features)  # (B, N, D_attn)
        att2 = self.dec_proj(hidden).unsqueeze(1)  # (B, 1, D_attn)
        energies = self.score(torch.tanh(att1 + att2)).squeeze(-1)  # (B, N)
        alpha = F.softmax(energies, dim=-1)  # (B, N), sums to 1.0
        context = torch.bmm(alpha.unsqueeze(1), grid_features).squeeze(1)  # (B, D_enc)
        if self.gate is not None:
            beta = torch.sigmoid(self.gate(hidden))  # (B, D_enc)
            context = beta * context
        return context, alpha


class LSTMAttentionDecoder(BaseCaptionDecoder):
    """LSTM caption decoder initialized from global visual features with Bahdanau attention."""

    def __init__(
        self,
        vocab_size: int,
        d_enc: int = 256,
        d_embed: int = 256,
        d_hidden: int = 512,
        d_attn: int = 256,
        dropout: float = 0.3,
        use_visual_sentinel: bool = True,
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_enc
        self.d_embed = d_embed
        self.d_hidden = d_hidden
        self.pad_id = pad_id

        self.embedding = nn.Embedding(vocab_size, d_embed, padding_idx=pad_id)
        self.init_h = nn.Linear(d_enc, d_hidden)
        self.init_c = nn.Linear(d_enc, d_hidden)
        self.attention = AdaptiveBahdanauAttention(
            d_enc=d_enc,
            d_hidden=d_hidden,
            d_attn=d_attn,
            use_visual_sentinel=use_visual_sentinel,
        )
        self.lstm_cell = nn.LSTMCell(d_embed + d_enc, d_hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(d_hidden + d_enc + d_embed, vocab_size)

    def init_state(self, encoder_out: EncoderOutput) -> tuple[torch.Tensor, torch.Tensor]:
        g = encoder_out.global_feature
        h0 = torch.tanh(self.init_h(g))
        c0 = torch.tanh(self.init_c(g))
        return (h0, c0)

    def step(
        self,
        prev_token: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
        encoder_out: EncoderOutput,
        return_attn_weights: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        # prev_token: (B,)
        h, c = state
        emb = self.dropout(self.embedding(prev_token))  # (B, D_embed)
        context, alpha = self.attention(encoder_out.grid_features, h)  # (B, D_enc), (B, N)
        h_new, c_new = self.lstm_cell(torch.cat([emb, context], dim=-1), (h, c))
        combined = torch.cat([self.dropout(h_new), context, emb], dim=-1)
        logits = self.fc_out(combined)  # (B, Vocab)
        return logits, (h_new, c_new), alpha

    def forward(
        self,
        encoder_out: EncoderOutput,
        input_ids: torch.Tensor,
        scheduled_sampling_prob: float = 0.0,
        **kwargs: Any,
    ) -> DecoderStepOutput:
        # input_ids: (B, L)
        bsz, seq_len = input_ids.shape
        state = self.init_state(encoder_out)
        logits_steps: list[torch.Tensor] = []
        attn_steps: list[torch.Tensor] = []

        prev_tok = input_ids[:, 0]
        for t in range(seq_len):
            logits_t, state, alpha_t = self.step(prev_tok, state, encoder_out)
            logits_steps.append(logits_t)
            attn_steps.append(alpha_t)
            if t + 1 < seq_len:
                if (
                    self.training
                    and scheduled_sampling_prob > 0.0
                    and random.random() < scheduled_sampling_prob
                ):
                    prev_tok = logits_t.detach().argmax(dim=-1)
                else:
                    prev_tok = input_ids[:, t + 1]

        logits = torch.stack(logits_steps, dim=1)  # (B, L, Vocab)
        attn_weights = torch.stack(attn_steps, dim=1)  # (B, L, N)
        return DecoderStepOutput(logits=logits, attn_weights=attn_weights)
