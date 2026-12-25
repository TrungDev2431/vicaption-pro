"""Tier 3 SOTA: SigLIP/CLIP Visual Encoder + Projector + Pretrained Vietnamese LM with LoRA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vicaption.contracts.types import EncoderOutput
from vicaption.models.encoders import SigLIPCLIPEncoder

STYLE_PROMPTS: dict[str, str] = {
    "standard": "Mô tả bức ảnh bằng tiếng Việt: ",
    "accessibility": "Mô tả rõ vật thể chính, vị trí và hành động cho người khiếm thị: ",
    "ecommerce_seo": "Viết alt-text chuẩn SEO ngắn gọn cho ảnh sản phẩm: ",
    "detailed": "Mô tả chi tiết bối cảnh, màu sắc và hành động trong ảnh: ",
}


class MLP2xGELUProjector(nn.Module):
    """LLaVA-1.5 style 2-layer MLP visual-to-language connector."""

    def __init__(self, d_vis: int, d_lm: int, num_queries: int | None = None) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.net = nn.Sequential(
            nn.Linear(d_vis, d_lm),
            nn.GELU(),
            nn.Linear(d_lm, d_lm),
            nn.LayerNorm(d_lm),
        )

    def forward(self, grid_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        # grid_features: (B, N_patches, D_vis)
        projected = self.net(grid_features)
        if self.num_queries is not None and projected.size(1) > self.num_queries:
            # Adaptive pooling compresses patch grid cleanly when num_queries is configured
            pooled = F.adaptive_avg_pool1d(projected.transpose(1, 2), self.num_queries).transpose(1, 2)
            return pooled, None
        return projected, None


class PerceiverResampler(nn.Module):
    """Cross-attention resampler compressing N visual patches into K prefix tokens."""

    def __init__(self, d_vis: int, d_lm: int, num_queries: int = 32, nhead: int = 4) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, d_lm) * 0.02)
        self.kv_proj = nn.Linear(d_vis, d_lm)
        self.attn = nn.MultiheadAttention(embed_dim=d_lm, num_heads=nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_lm)
        self.norm2 = nn.LayerNorm(d_lm)
        self.mlp = nn.Sequential(nn.Linear(d_lm, d_lm * 2), nn.GELU(), nn.Linear(d_lm * 2, d_lm))

    def forward(self, grid_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = grid_features.size(0)
        q = self.queries.expand(bsz, -1, -1)
        kv = self.kv_proj(grid_features)
        ctx, attn_w = self.attn(self.norm1(q), kv, kv, need_weights=True, average_attn_weights=True)
        x = q + ctx
        x = x + self.mlp(self.norm2(x))
        return x, attn_w  # (B, K, D_lm), (B, K, N_patches)


class VLMLoRACaptioner(nn.Module):
    """Connects frozen SigLIP/CLIP encoder to a LoRA-adapted Vietnamese LM."""

    def __init__(
        self,
        encoder: SigLIPCLIPEncoder,
        lm_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        pretrained_lm: bool = False,
        projector_type: str = "mlp2x_gelu",
        num_queries: int = 16,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: list[str] | None = None,
        offline_vocab_size: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.encoder.freeze_backbone()
        self.lm_model_name = lm_model_name
        self.pretrained_lm = pretrained_lm

        if pretrained_lm:
            from transformers import AutoModelForCausalLM

            base_lm = AutoModelForCausalLM.from_pretrained(lm_model_name)
            base_lm = base_lm.to(dtype=torch.float32)
            d_lm = int(base_lm.config.hidden_size)
            lora_targets = target_modules or [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
        else:
            from transformers import GPT2Config, GPT2LMHeadModel

            tiny_cfg = GPT2Config(
                vocab_size=offline_vocab_size,
                n_positions=128,
                n_embd=128,
                n_layer=2,
                n_head=4,
                resid_pdrop=0.05,
                embd_pdrop=0.05,
                attn_pdrop=0.05,
            )
            base_lm = GPT2LMHeadModel(tiny_cfg)
            d_lm = int(tiny_cfg.n_embd)
            lora_targets = ["c_attn", "c_proj"]

        self.d_lm = d_lm
        if projector_type == "perceiver":
            self.projector: nn.Module = PerceiverResampler(
                d_vis=encoder.d_model, d_lm=d_lm, num_queries=num_queries
            )
        else:
            self.projector = MLP2xGELUProjector(
                d_vis=encoder.d_model, d_lm=d_lm, num_queries=num_queries
            )

        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,  # 2 * r reference recipe
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora_targets,
        )
        try:
            self.lm = get_peft_model(base_lm, lora_cfg)
        except ImportError as exc:
            if "torchao" not in str(exc).lower():
                raise
            import peft.tuners.lora.torchao as _peft_tao

            _peft_tao.is_torchao_available = lambda: False
            self.lm = get_peft_model(base_lm, lora_cfg)

    def parameter_stats(self) -> dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        ratio = (100.0 * trainable / max(1, total))
        return {"total": int(total), "trainable": int(trainable), "trainable_pct": round(ratio, 3)}

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        enc_out: EncoderOutput = self.encoder(images)
        vis_prefix, resampler_attn = self.projector(enc_out.grid_features)  # (B, K, D_lm)
        txt_embeds = self.lm.get_input_embeddings()(input_ids)  # (B, L, D_lm)
        vis_prefix = vis_prefix.to(dtype=txt_embeds.dtype)
        inputs_embeds = torch.cat([vis_prefix, txt_embeds], dim=1)  # (B, K+L, D_lm)

        attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device)
        full_labels = None
        if labels is not None:
            ignore_prefix = torch.full(
                (labels.size(0), vis_prefix.size(1)),
                fill_value=-100,
                dtype=labels.dtype,
                device=labels.device,
            )
            full_labels = torch.cat([ignore_prefix, labels], dim=1)

        out = self.lm(inputs_embeds=inputs_embeds, attention_mask=attn_mask, labels=full_labels)
        return {
            "loss": out.loss,
            "logits": out.logits[:, vis_prefix.size(1) :, :],
            "prefix_len": int(vis_prefix.size(1)),
            "resampler_attn": resampler_attn,
        }

    @torch.no_grad()
    def generate_captions(
        self,
        images: torch.Tensor,
        tokenizer: Any,
        style: str = "standard",
        max_new_tokens: int = 32,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> list[str]:
        """Autoregressively generate Vietnamese captions from visual prefix + optional style prompt."""
        self.eval()
        device = images.device
        bsz = images.size(0)
        enc_out: EncoderOutput = self.encoder(images)
        vis_prefix, _ = self.projector(enc_out.grid_features)  # (B, K, D_lm)

        prompt_text = STYLE_PROMPTS.get(style, STYLE_PROMPTS["standard"])
        if hasattr(tokenizer, "encode"):
            try:
                p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            except TypeError:
                p_ids = tokenizer.encode(prompt_text)
        else:
            p_ids = []

        if p_ids:
            prompt_ids = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
        else:
            start_id = bos_token_id if bos_token_id is not None else 1
            prompt_ids = torch.full((bsz, 1), start_id, dtype=torch.long, device=device)

        prompt_embeds = self.lm.get_input_embeddings()(prompt_ids)
        vis_prefix = vis_prefix.to(dtype=prompt_embeds.dtype)
        inputs_embeds = torch.cat([vis_prefix, prompt_embeds], dim=1)
        attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)

        eos_id = eos_token_id
        if eos_id is None:
            eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        generated_ids: list[list[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        past_kv = None
        cur_embeds = inputs_embeds
        cur_mask = attn_mask

        for _ in range(max_new_tokens):
            out = self.lm(
                inputs_embeds=cur_embeds,
                attention_mask=cur_mask,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1)
            next_list = next_tok.detach().cpu().tolist()
            for i, tid in enumerate(next_list):
                if not finished[i]:
                    if eos_id is not None and int(tid) == int(eos_id):
                        finished[i] = True
                    else:
                        generated_ids[i].append(int(tid))
            if all(finished):
                break
            cur_embeds = self.lm.get_input_embeddings()(next_tok.unsqueeze(1))
            cur_mask = torch.cat(
                [cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)],
                dim=1,
            )

        captions: list[str] = []
        for ids in generated_ids:
            if hasattr(tokenizer, "decode"):
                captions.append(str(tokenizer.decode(ids, skip_special_tokens=True)).strip())
            else:
                captions.append("")
        return captions

    def save_adapter(self, output_dir: str | Path) -> Path:
        """Save lightweight projector weights + PEFT LoRA adapter + reconstruction metadata."""
        from safetensors.torch import save_model

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_model(self.projector, str(out / "projector.safetensors"))
        self.lm.save_pretrained(str(out / "lora_adapter"))
        meta = {
            "lm_model_name": self.lm_model_name,
            "pretrained_lm": self.pretrained_lm,
            "d_lm": self.d_lm,
            "encoder_arch_meta": self.encoder.export_arch_meta(),
            "parameter_stats": self.parameter_stats(),
        }
        with (out / "vlm_config.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return out
