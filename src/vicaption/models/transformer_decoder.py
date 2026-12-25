"""Tier 2 Decoder: Modern Transformer Decoder (RoPE, RMSNorm, SwiGLU, SDPA, KV-Cache).

Also supports `arch_variant="classic_vaswani"` (LayerNorm + sinusoidal PE + GELU FFN)
for controlled ablation comparisons inside the same interface.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vicaption.contracts.interfaces import BaseCaptionDecoder
from vicaption.contracts.types import PAD_ID, DecoderStepOutput, EncoderOutput


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (LLaMA-style)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) supporting incremental KV-cache offsets."""

    inv_freq: torch.Tensor
    cos_cached: torch.Tensor
    sin_cached: torch.Tensor

    def __init__(self, head_dim: int, max_seq_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        positions = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.einsum("i,j->ij", positions, self.inv_freq)  # (T, D/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (T, D)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k: (B, H, T, D)
        seq_len = q.size(2)
        need = offset + seq_len
        if need > self.cos_cached.size(2):
            self._build_cache(max(need, self.cos_cached.size(2) * 2))
        cos = self.cos_cached[:, :, offset:need, :].to(q.dtype)
        sin = self.sin_cached[:, :, offset:need, :].to(q.dtype)
        return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for `classic_vaswani` variant."""

    pe: torch.Tensor

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, offset : offset + seq_len, :].to(x.dtype)


class Learnable2DSpatialEmbedding(nn.Module):
    """Adds factorized 2D learnable spatial embeddings (row + col) to visual grid tokens."""

    def __init__(self, d_model: int, max_grid: int = 32) -> None:
        super().__init__()
        self.row_embed = nn.Embedding(max_grid, d_model)
        self.col_embed = nn.Embedding(max_grid, d_model)
        nn.init.normal_(self.row_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.col_embed.weight, mean=0.0, std=0.02)

    def forward(self, grid_features: torch.Tensor, spatial_hw: tuple[int, int]) -> torch.Tensor:
        h_grid, w_grid = spatial_hw
        if h_grid * w_grid != grid_features.size(1):
            return grid_features
        device = grid_features.device
        rows = torch.arange(h_grid, device=device).clamp_max(self.row_embed.num_embeddings - 1)
        cols = torch.arange(w_grid, device=device).clamp_max(self.col_embed.num_embeddings - 1)
        r_emb = self.row_embed(rows).unsqueeze(1).expand(h_grid, w_grid, -1)
        c_emb = self.col_embed(cols).unsqueeze(0).expand(h_grid, w_grid, -1)
        pos = (r_emb + c_emb).reshape(1, h_grid * w_grid, -1).to(grid_features.dtype)
        return grid_features + pos


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


class StandardFFN(nn.Module):
    """Standard GELU FFN for `classic_vaswani` variant."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class CrossAttentionDecoderBlock(nn.Module):
    """Decoder layer with Causal Self-Attention (KV-cached), Cross-Attention (static KV-cached), and FFN."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ff: int,
        dropout: float = 0.1,
        arch_variant: str = "modern",
        rope: RotaryEmbedding | None = None,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout
        self.arch_variant = arch_variant
        self.rope = rope

        norm_cls = RMSNorm if arch_variant == "modern" else nn.LayerNorm
        self.norm1 = norm_cls(d_model)
        self.norm2 = norm_cls(d_model)
        self.norm3 = norm_cls(d_model)

        self.self_q = nn.Linear(d_model, d_model, bias=False)
        self.self_k = nn.Linear(d_model, d_model, bias=False)
        self.self_v = nn.Linear(d_model, d_model, bias=False)
        self.self_out = nn.Linear(d_model, d_model, bias=False)

        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_k = nn.Linear(d_model, d_model, bias=False)
        self.cross_v = nn.Linear(d_model, d_model, bias=False)
        self.cross_out = nn.Linear(d_model, d_model, bias=False)

        self.resid_drop = nn.Dropout(dropout)
        self.ffn = (
            SwiGLU(d_model, d_ff, dropout=dropout)
            if arch_variant == "modern"
            else StandardFFN(d_model, d_ff, dropout=dropout)
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.nhead, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        enc_mem: torch.Tensor,
        past_kv: dict[str, torch.Tensor] | None = None,
        use_cache: bool = False,
        return_attn_weights: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None, torch.Tensor | None]:
        bsz, t_q, _ = x.shape
        # 1. Masked Self-Attention with KV-Cache
        h = self.norm1(x)
        q = self._split_heads(self.self_q(h))
        k_new = self._split_heads(self.self_k(h))
        v_new = self._split_heads(self.self_v(h))

        offset = 0
        if past_kv is not None and "self_k" in past_kv:
            offset = int(past_kv["self_k"].size(2))

        if self.rope is not None:
            q, k_new = self.rope(q, k_new, offset=offset)

        if past_kv is not None and "self_k" in past_kv:
            k = torch.cat([past_kv["self_k"], k_new], dim=2)
            v = torch.cat([past_kv["self_v"], v_new], dim=2)
        else:
            k, v = k_new, v_new

        drop_p = self.dropout_p if self.training else 0.0
        if offset == 0 and t_q > 1:
            self_ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        elif t_q == 1:
            # Single query step attending over all past + current cached keys
            self_ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=False)
        else:
            # Multi-token continuation with offset > 0: explicit causal mask
            t_k = k.size(2)
            q_pos = torch.arange(offset, offset + t_q, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, t_k, device=x.device).unsqueeze(0)
            allow_mask = k_pos <= q_pos  # (t_q, t_k)
            self_ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=allow_mask, dropout_p=drop_p)

        x = x + self.resid_drop(self.self_out(self._merge_heads(self_ctx)))

        # 2. Cross-Attention over spatial visual tokens (static cross_k/cross_v caching!)
        h2 = self.norm2(x)
        cq = self._split_heads(self.cross_q(h2))
        if past_kv is not None and "cross_k" in past_kv:
            ck = past_kv["cross_k"]
            cv = past_kv["cross_v"]
        else:
            ck = self._split_heads(self.cross_k(enc_mem))
            cv = self._split_heads(self.cross_v(enc_mem))

        cross_attn_weights: torch.Tensor | None = None
        if return_attn_weights:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(cq, ck.transpose(-2, -1)) * scale  # (B, H, T_q, N)
            probs = F.softmax(scores, dim=-1)
            cross_attn_weights = probs.mean(dim=1)  # (B, T_q, N) sums to 1.0
            probs_drop = F.dropout(probs, p=drop_p, training=self.training)
            cross_ctx = torch.matmul(probs_drop, cv)
        else:
            cross_ctx = F.scaled_dot_product_attention(cq, ck, cv, dropout_p=drop_p, is_causal=False)

        x = x + self.resid_drop(self.cross_out(self._merge_heads(cross_ctx)))

        # 3. Feed-Forward Network
        x = x + self.resid_drop(self.ffn(self.norm3(x)))

        new_kv = {"self_k": k, "self_v": v, "cross_k": ck, "cross_v": cv} if use_cache else None
        return x, new_kv, cross_attn_weights


class ModernTransformerDecoder(BaseCaptionDecoder):
    """Cross-attention Transformer caption decoder with weight tying and KV-Cache."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        d_ff: int = 768,
        dropout: float = 0.1,
        max_len: int = 64,
        arch_variant: str = "modern",
        weight_tying: bool = True,
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.arch_variant = arch_variant
        self.pad_id = pad_id

        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)
        if pad_id is not None:
            with torch.no_grad():
                self.token_embed.weight[pad_id].zero_()
        self.embed_scale = math.sqrt(d_model) if arch_variant != "modern" else 1.0
        self.embed_drop = nn.Dropout(dropout)
        self.spatial_pos = Learnable2DSpatialEmbedding(d_model=d_model, max_grid=32)

        if arch_variant == "modern":
            self.rope: RotaryEmbedding | None = RotaryEmbedding(d_model // nhead, max_seq_len=max(256, max_len * 2))
            self.sin_pos: SinusoidalPositionalEncoding | None = None
            self.final_norm: nn.Module = RMSNorm(d_model)
        else:
            self.rope = None
            self.sin_pos = SinusoidalPositionalEncoding(d_model, max_len=max(256, max_len * 2))
            self.final_norm = nn.LayerNorm(d_model)

        self.layers = nn.ModuleList(
            [
                CrossAttentionDecoderBlock(
                    d_model=d_model,
                    nhead=nhead,
                    d_ff=d_ff,
                    dropout=dropout,
                    arch_variant=arch_variant,
                    rope=self.rope,
                )
                for _ in range(num_layers)
            ]
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if weight_tying:
            self.lm_head.weight = self.token_embed.weight

    def init_state(self, encoder_out: EncoderOutput) -> list[dict[str, torch.Tensor] | None]:
        return [None for _ in range(self.num_layers)]

    def forward(
        self,
        encoder_out: EncoderOutput,
        input_ids: torch.Tensor,
        past_key_values: list[dict[str, torch.Tensor] | None] | None = None,
        use_cache: bool = False,
        return_attn_weights: bool = True,
        **kwargs: Any,
    ) -> DecoderStepOutput:
        offset = 0
        if past_key_values and past_key_values[0] is not None and "self_k" in past_key_values[0]:
            offset = int(past_key_values[0]["self_k"].size(2))

        x = self.token_embed(input_ids) * self.embed_scale
        if self.sin_pos is not None:
            x = self.sin_pos(x, offset=offset)
        x = self.embed_drop(x)

        enc_mem = self.spatial_pos(encoder_out.grid_features, encoder_out.spatial_hw)
        new_past: list[dict[str, torch.Tensor] | None] = []
        attn_rollout: list[torch.Tensor] = []

        # Collect cross-attention from top 2 layers for sharper grounding maps
        attn_start_idx = max(0, self.num_layers - 2)
        for i, layer in enumerate(self.layers):
            layer_past = past_key_values[i] if past_key_values is not None else None
            need_w = return_attn_weights and (i >= attn_start_idx)
            x, layer_kv, layer_attn = layer(
                x,
                enc_mem,
                past_kv=layer_past,
                use_cache=use_cache,
                return_attn_weights=need_w,
            )
            if use_cache:
                new_past.append(layer_kv)
            if layer_attn is not None:
                attn_rollout.append(layer_attn)

        logits = self.lm_head(self.final_norm(x))
        if attn_rollout:
            attn_weights = torch.stack(attn_rollout, dim=0).mean(dim=0)  # (B, L, N)
        else:
            bsz, seq_len, _ = input_ids.shape[0], input_ids.shape[1], 0
            n_patches = encoder_out.grid_features.size(1)
            attn_weights = torch.full(
                (bsz, seq_len, n_patches),
                1.0 / float(max(1, n_patches)),
                device=input_ids.device,
                dtype=logits.dtype,
            )
        return DecoderStepOutput(
            logits=logits,
            attn_weights=attn_weights,
            past_key_values=new_past if use_cache else None,
        )

    def step(
        self,
        prev_token: torch.Tensor,
        state: list[dict[str, torch.Tensor] | None],
        encoder_out: EncoderOutput,
        return_attn_weights: bool = True,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor] | None], torch.Tensor]:
        # prev_token: (B,)
        out = self.forward(
            encoder_out=encoder_out,
            input_ids=prev_token.unsqueeze(1),
            past_key_values=state,
            use_cache=True,
            return_attn_weights=return_attn_weights,
        )
        return out.logits[:, 0, :], out.past_key_values, out.attn_weights[:, 0, :]
