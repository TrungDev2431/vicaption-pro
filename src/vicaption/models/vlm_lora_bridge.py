"""Tier 3 SOTA: SigLIP/CLIP Visual Encoder + Projector + Pretrained Vietnamese LM with LoRA."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vicaption.contracts.types import CaptionPrediction, EncoderOutput
from vicaption.models.encoders import SigLIPCLIPEncoder
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.text_vn import fix_vietnamese_tone_placement, tokenize_for_eval

logger = get_logger("vlm_lora_bridge")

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
        local_files_only: bool = False,
        _skip_peft_init: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.encoder.freeze_backbone()
        # VLM only consumes spatial grid_features via encoder.proj; freeze unused global_proj
        for param in self.encoder.global_proj.parameters():
            param.requires_grad = False
        self.lm_model_name = lm_model_name
        self.pretrained_lm = pretrained_lm
        self.projector_type = projector_type
        self.num_queries = num_queries
        self.offline_vocab_size = int(offline_vocab_size)
        self.encoder_proj_loaded: bool = True

        if pretrained_lm:
            from transformers import AutoModelForCausalLM

            base_lm: Any = AutoModelForCausalLM.from_pretrained(
                lm_model_name, local_files_only=local_files_only
            )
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

            safe_bos = min(1, max(0, self.offline_vocab_size - 1))
            safe_eos = min(2, max(0, self.offline_vocab_size - 1))
            tiny_cfg = GPT2Config(
                vocab_size=self.offline_vocab_size,
                n_positions=128,
                n_embd=128,
                n_layer=2,
                n_head=4,
                resid_pdrop=0.05,
                embd_pdrop=0.05,
                attn_pdrop=0.05,
                bos_token_id=safe_bos,
                eos_token_id=safe_eos,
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

        if _skip_peft_init:
            self.lm: Any = base_lm
            return

        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,  # 2 * r reference recipe
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora_targets,
            fan_in_fan_out=not pretrained_lm,
        )
        try:
            self.lm = get_peft_model(base_lm, lora_cfg)
        except ImportError as exc:
            if "torchao" not in str(exc).lower():
                raise
            import peft.tuners.lora.torchao as _peft_tao

            _peft_tao_mod: Any = _peft_tao
            _peft_tao_mod.is_torchao_available = lambda: False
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
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        _precomputed_vis_prefix: torch.Tensor | None = None,
    ) -> list[str]:
        """Autoregressively generate Vietnamese captions from visual prefix + real style prompt."""
        self.eval()
        device = images.device
        bsz = images.size(0)
        if _precomputed_vis_prefix is not None:
            vis_prefix = _precomputed_vis_prefix
        else:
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
            step_logits = out.logits[:, -1, :].float()

            if repetition_penalty > 1.0:
                for i in range(bsz):
                    for prev_id in set(generated_ids[i]):
                        if step_logits[i, prev_id] > 0:
                            step_logits[i, prev_id] /= repetition_penalty
                        else:
                            step_logits[i, prev_id] *= repetition_penalty

            if no_repeat_ngram_size >= 2:
                n = int(no_repeat_ngram_size)
                for i in range(bsz):
                    hist = generated_ids[i]
                    banned: set[int] = set()
                    # Block 3-in-a-row identical token stutter while preserving valid 2-word reduplication
                    if len(hist) >= 2 and hist[-1] == hist[-2]:
                        banned.add(hist[-1])
                    if len(hist) >= n - 1:
                        prefix_ng = tuple(hist[-(n - 1) :])
                        for j in range(len(hist) - n + 1):
                            if tuple(hist[j : j + n - 1]) == prefix_ng:
                                banned.add(hist[j + n - 1])
                    for b_id in banned:
                        step_logits[i, b_id] = -1e9

            next_tok = step_logits.argmax(dim=-1)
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
                raw_text = str(tokenizer.decode(ids, skip_special_tokens=True)).strip()
                captions.append(fix_vietnamese_tone_placement(raw_text))
            else:
                captions.append("")
        return captions

    @torch.no_grad()
    def generate_prediction(
        self,
        images: torch.Tensor,
        tokenizer: Any,
        style: str = "standard",
        max_new_tokens: int = 32,
        model_id: str = "vlm_lora",
        image_embeds: torch.Tensor | None = None,
        text_embed_fn: Callable[[list[str]], torch.Tensor] | None = None,
        repetition_penalty: float = 1.12,
        no_repeat_ngram_size: int = 3,
    ) -> CaptionPrediction:
        """Generate a single CaptionPrediction with spatial patch saliency heatmaps and metadata."""
        t0 = time.perf_counter()
        self.eval()
        enc_out: EncoderOutput = self.encoder(images)
        vis_prefix, resampler_attn = self.projector(enc_out.grid_features)
        h_grid, w_grid = enc_out.spatial_hw

        # Compute spatial saliency heatmap (H_grid, W_grid) in [0, 1] for XAI overlay
        if resampler_attn is not None and resampler_attn.size(-1) == h_grid * w_grid:
            patch_energy = resampler_attn[0].mean(dim=0)
        else:
            patch_energy = enc_out.grid_features[0].float().norm(dim=-1)
        p_min = patch_energy.min()
        p_max = patch_energy.max()
        norm_energy = (patch_energy - p_min) / (p_max - p_min + 1e-8)
        base_hm = norm_energy.view(h_grid, w_grid).detach().cpu().tolist()

        is_hf_tok = getattr(tokenizer, "eos_token_id", None) is not None
        eos_id = getattr(tokenizer, "eos_token_id", None) if is_hf_tok else 2
        bos_id = None if is_hf_tok else 1

        captions = self.generate_captions(
            images=images,
            tokenizer=tokenizer,
            style=style,
            max_new_tokens=max_new_tokens,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            _precomputed_vis_prefix=vis_prefix,
        )
        caption = captions[0].strip() if captions and captions[0].strip() else "ảnh minh họa"
        tokens = tokenize_for_eval(caption, mode="syllable") or ["ảnh"]
        token_heatmaps = [base_hm for _ in tokens]

        clip_conf = 68.0
        if image_embeds is not None and text_embed_fn is not None:
            try:
                t_emb = text_embed_fn([caption])
                cos = float(
                    F.cosine_similarity(
                        image_embeds[:1].float().cpu(),
                        t_emb[:1].float().cpu(),
                        dim=-1,
                    ).item()
                )
                clip_conf = round(max(0.0, min(100.0, (cos + 1.0) * 50.0)), 2)
            except Exception:
                clip_conf = 68.0

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return CaptionPrediction(
            caption=caption,
            tokens=tokens,
            token_heatmaps=token_heatmaps,
            log_prob=0.0,
            clip_confidence=clip_conf,
            latency_ms=latency_ms,
            model_id=model_id,
        )

    def save_adapter(self, output_dir: str | Path) -> Path:
        """Save lightweight encoder projection + projector weights + PEFT LoRA adapter + metadata."""
        from safetensors.torch import save_model

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_model(self.encoder.proj, str(out / "encoder_proj.safetensors"))
        save_model(self.projector, str(out / "projector.safetensors"))
        self.lm.save_pretrained(str(out / "lora_adapter"))
        meta = {
            "lm_model_name": self.lm_model_name,
            "pretrained_lm": self.pretrained_lm,
            "d_lm": self.d_lm,
            "projector_type": self.projector_type,
            "num_queries": self.num_queries,
            "offline_vocab_size": self.offline_vocab_size,
            "has_encoder_proj": True,
            "encoder_arch_meta": self.encoder.export_arch_meta(),
            "parameter_stats": self.parameter_stats(),
        }
        with (out / "vlm_config.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return out

    @classmethod
    def from_adapter(
        cls,
        adapter_dir: str | Path,
        *,
        device: torch.device | str = "cpu",
        local_files_only: bool = False,
        fallback_tokenizer: Any = None,
    ) -> tuple[VLMLoRACaptioner, Any]:
        """Reconstruct a trained VLMLoRACaptioner (projector + LoRA adapter + tokenizer) from disk."""
        from peft import PeftModel
        from safetensors.torch import load_file

        root = Path(adapter_dir)
        cfg_path = root / "vlm_config.json"
        proj_path = root / "projector.safetensors"
        lora_dir = root / "lora_adapter"
        if not (cfg_path.exists() and proj_path.exists() and lora_dir.exists()):
            raise FileNotFoundError(
                f"Incomplete VLM LoRA adapter directory at {root}: requires vlm_config.json, projector.safetensors, and lora_adapter/."
            )

        meta = json.loads(cfg_path.read_text(encoding="utf-8"))
        enc_meta = dict(meta.get("encoder_arch_meta") or {})
        pretrained_lm = bool(meta.get("pretrained_lm", False))
        lm_model_name = str(meta.get("lm_model_name", "Qwen/Qwen2.5-0.5B-Instruct"))
        use_tiny_enc = bool(enc_meta.get("use_tiny_offline", not pretrained_lm))
        vis_cfg = enc_meta.get("vision_config_dict")
        img_size = int((vis_cfg or {}).get("image_size", 224 if pretrained_lm else 128))
        d_vis = int(enc_meta.get("d_model", 768 if pretrained_lm else 256))

        encoder = SigLIPCLIPEncoder(
            backbone_name=str(enc_meta.get("backbone", "google/siglip2-base-patch16-224")),
            pretrained=not use_tiny_enc,
            d_model=d_vis,
            dropout=0.0,
            image_size=img_size,
            vision_config_dict=vis_cfg if use_tiny_enc else None,
            use_tiny_offline=use_tiny_enc,
            local_files_only=local_files_only,
        )

        proj_state = load_file(str(proj_path))
        projector_type = str(
            meta.get("projector_type") or ("perceiver" if "queries" in proj_state else "mlp2x_gelu")
        )
        default_queries = 32 if pretrained_lm else 8
        if "num_queries" in meta:
            num_queries = int(meta["num_queries"])
        elif "queries" in proj_state:
            num_queries = int(proj_state["queries"].shape[1])
        else:
            num_queries = default_queries

        offline_vocab = int(
            meta.get(
                "offline_vocab_size",
                getattr(fallback_tokenizer, "vocab_size", 256) if fallback_tokenizer else 256,
            )
        )

        model = cls(
            encoder=encoder,
            lm_model_name=lm_model_name,
            pretrained_lm=pretrained_lm,
            projector_type=projector_type,
            num_queries=num_queries,
            offline_vocab_size=offline_vocab,
            local_files_only=local_files_only,
            _skip_peft_init=True,
        )
        model.projector.load_state_dict(proj_state, strict=True)

        enc_proj_path = root / "encoder_proj.safetensors"
        if enc_proj_path.exists():
            enc_proj_state = load_file(str(enc_proj_path))
            model.encoder.proj.load_state_dict(enc_proj_state, strict=True)
            model.encoder_proj_loaded = True
        else:
            model.encoder_proj_loaded = False
            logger.warning(
                "Legacy VLM adapter at %s is missing encoder_proj.safetensors; "
                "visual encoder projection weights trained in v3 were not exported. "
                "Using identity fallback where square — retrain Exp-5 in v4 for full visual alignment.",
                root,
            )
            with torch.no_grad():
                lin = model.encoder.proj[0]
                if isinstance(lin, nn.Linear) and lin.in_features == lin.out_features:
                    nn.init.eye_(lin.weight)
                    if lin.bias is not None:
                        nn.init.zeros_(lin.bias)
                ln = model.encoder.proj[1]
                if isinstance(ln, nn.LayerNorm):
                    nn.init.ones_(ln.weight)
                    nn.init.zeros_(ln.bias)

        try:
            model.lm = PeftModel.from_pretrained(model.lm, str(lora_dir))
        except ImportError as exc:
            if "torchao" not in str(exc).lower():
                raise
            import peft.tuners.lora.torchao as _peft_tao

            _peft_tao_mod: Any = _peft_tao
            _peft_tao_mod.is_torchao_available = lambda: False
            model.lm = PeftModel.from_pretrained(model.lm, str(lora_dir))

        if pretrained_lm:
            from transformers import AutoTokenizer

            tokenizer: Any = AutoTokenizer.from_pretrained(
                lm_model_name, local_files_only=local_files_only
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer = fallback_tokenizer

        model = model.to(torch.device(device))
        model.eval()
        return model, tokenizer
