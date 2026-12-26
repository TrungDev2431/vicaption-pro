"""Thread-safe service layer managing models, SHA256 cache, Hybrid Search, TTS, and Batch SEO."""

from __future__ import annotations

import asyncio
import base64
import csv
import hashlib
import io
import json
import os
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image
from safetensors.torch import load_file

from vicaption.contracts.interfaces import BaseCaptionDecoder, BaseTokenizer
from vicaption.contracts.types import CaptionPrediction
from vicaption.data.adapters import generate_synthetic_demo_dataset, load_canonical_jsonl
from vicaption.data.tokenizer import ViWordTokenizer, load_tokenizer
from vicaption.data.transforms import build_image_transforms
from vicaption.models.captioner import ViCaptioner, load_state_dict_tied_strict
from vicaption.models.encoders import SigLIPCLIPEncoder, build_encoder
from vicaption.models.lstm_attention import LSTMAttentionDecoder
from vicaption.models.transformer_decoder import ModernTransformerDecoder
from vicaption.models.vlm_lora_bridge import STYLE_PROMPTS, VLMLoRACaptioner
from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
from vicaption.retrieval.indexer import HybridSearchIndex
from vicaption.retrieval.searcher import HybridImageSearcher
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import get_device, set_seed
from vicaption.utils.security import iter_safe_zip_images, sanitize_csv_cell

logger = get_logger("services")

MODEL_LABELS: dict[str, str] = {
    "lstm_attention": "Tier 1: CNN + Adaptive LSTM-Attention",
    "modern_transformer": "Tier 2: CNN + Modern Transformer (RoPE/KV-Cache)",
    "siglip_transformer": "Tier 3: SigLIP-2 + Transformer + SCST",
    "vlm_lora": "Tier 3 (Exp-5): SigLIP-2 + Qwen2.5-0.5B LoRA (Multi-Style)",
}

ARENA_MODEL_IDS: tuple[str, ...] = (
    "lstm_attention",
    "modern_transformer",
    "siglip_transformer",
)

STYLE_PREFIX_LABELS: dict[str, str] = {
    "standard": "",
    "accessibility": "[Hỗ trợ khiếm thị] ",
    "ecommerce_seo": "Ảnh sản phẩm: ",
    "detailed": "Mô tả chi tiết: ",
}


async def synthesize_speech_vi(
    text: str,
    voice: str = "vi-VN-HoaiMyNeural",
    timeout_sec: float = 8.0,
) -> bytes | None:
    """Synthesize Vietnamese speech asynchronously via edge-tts with safe offline fallback."""
    if not text.strip():
        return None
    if os.environ.get("VICAPTION_ENABLE_TTS", "true").lower() in {"0", "false", "no"}:
        return None
    try:
        import edge_tts  # type: ignore[import-not-found]

        communicate = edge_tts.Communicate(text=text, voice=voice)
        buf = bytearray()

        async def _collect() -> None:
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk["data"])

        await asyncio.wait_for(_collect(), timeout=timeout_sec)
        return bytes(buf) if buf else None
    except Exception as exc:
        logger.debug("TTS unavailable (offline or blocked): %s", exc)
        return None


def _run_async_coro(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with tempfile.TemporaryDirectory():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(asyncio.run, coro).result()


def _first_existing_dir(candidates: list[Path], fallback: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return fallback


class ViCaptionService:
    """Centralized inference, retrieval, and TTS service shared by FastAPI and Gradio UI."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        outputs_dir: str | Path | None = None,
        search_index_dir: str | Path | None = None,
        reports_dir: str | Path | None = None,
        embedder_backend: str = "auto",
        device: str = "auto",
        max_cache_size: int = 128,
        allow_hf_download: bool | None = None,
    ) -> None:
        if data_dir is None:
            data_candidates = [
                Path("data/canonical/uit_viic_ktvic"),
                Path("data/canonical/uit_viic"),
                Path("data/canonical/ktvic"),
                Path("data/demo_canonical"),
            ]
            self.data_dir = next(
                (p for p in data_candidates if (p / "train.jsonl").exists()),
                Path("data/demo_canonical"),
            )
        else:
            self.data_dir = Path(data_dir)

        self._custom_outputs_dir = outputs_dir is not None
        if outputs_dir is None:
            out_candidates = [
                Path("outputs/kaggle_v6/outputs"),
                Path("outputs/kaggle_v5/outputs"),
                Path("outputs/kaggle_v4/outputs"),
                Path("outputs/kaggle_v3/outputs"),
            ]
            chosen_out = next(
                (
                    p
                    for p in out_candidates
                    if p.exists()
                    and (any(p.rglob("best.safetensors")) or any(p.rglob("vlm_config.json")))
                ),
                Path("outputs"),
            )
            self.outputs_dir = chosen_out
        else:
            self.outputs_dir = Path(outputs_dir)

        if search_index_dir is None:
            idx_candidates = [
                Path("outputs/kaggle_v6/search_index"),
                Path("outputs/kaggle_v5/search_index"),
                Path("outputs/kaggle_v4/search_index"),
                Path("outputs/kaggle_v3/search_index"),
            ]
            self.search_index_dir = next(
                (p for p in idx_candidates if (p / "embeddings.safetensors").exists()),
                Path("data/demo_search_index"),
            )
        else:
            self.search_index_dir = Path(search_index_dir)

        self._custom_reports_dir = reports_dir is not None
        if reports_dir is None:
            report_candidates = [
                Path("outputs/kaggle_v6/reports"),
                Path("outputs/kaggle_v5/reports"),
                Path("outputs/kaggle_v4/reports"),
                Path("reports/kaggle_v5_summary/reports"),
                Path("reports/package_b"),
                Path("outputs/kaggle_v3/reports"),
                Path("reports/kaggle_v3_summary/reports"),
                Path("reports/kaggle_eval"),
                Path("reports/demo_eval"),
            ]
            self.reports_dir = next(
                (p for p in report_candidates if p.exists()),
                Path("reports/demo_eval"),
            )
        else:
            self.reports_dir = Path(reports_dir)

        self.device = get_device(device)
        self.max_cache_size = max_cache_size
        if allow_hf_download is None:
            self.allow_hf_download = os.environ.get("VICAPTION_ALLOW_HF_DOWNLOAD", "false").lower() in {
                "1",
                "true",
                "yes",
            }
        else:
            self.allow_hf_download = bool(allow_hf_download)

        self._lock = threading.Lock()
        self._models: dict[str, ViCaptioner] = {}
        self._transforms: dict[str, Any] = {}
        self._vlm_model: VLMLoRACaptioner | None = None
        self._vlm_tokenizer: Any = None
        self._vlm_transform: Any = None
        self._vlm_source: str = "unloaded"
        self._cache: OrderedDict[str, CaptionPrediction] = OrderedDict()
        self._image_path_lookup_cache: dict[str, str] | None = None
        self._tokenizer = self._load_or_build_tokenizer()

        resolved_backend = embedder_backend
        siglip_model_name = "google/siglip2-base-patch16-224"
        siglip_ckpt_dir: Path | None = None
        is_auto_backend = resolved_backend == "auto"
        if is_auto_backend:
            meta_p = self.search_index_dir / "metadata.json"
            if meta_p.exists():
                try:
                    meta_json = json.loads(meta_p.read_text(encoding="utf-8"))
                    if meta_json.get("backend") == "siglip":
                        resolved_backend = "siglip"
                        siglip_model_name = str(meta_json.get("model_name") or siglip_model_name)
                        raw_ckpt = meta_json.get("contrastive_checkpoint")
                        if raw_ckpt:
                            cand_dirs = [
                                Path(str(raw_ckpt)),
                                self.outputs_dir / "siglip_contrastive",
                                self.search_index_dir.parent / "outputs" / "siglip_contrastive",
                                self.search_index_dir / "siglip_contrastive",
                            ]
                            siglip_ckpt_dir = next(
                                (c for c in cand_dirs if (c / "contrastive_delta.safetensors").exists()),
                                None,
                            )
                            if siglip_ckpt_dir is None:
                                logger.warning(
                                    "Search index at %s was built with contrastive checkpoint '%s', "
                                    "but contrastive_delta.safetensors was not found locally; "
                                    "dense queries will fall back to zero-shot base SigLIP-2.",
                                    self.search_index_dir,
                                    raw_ckpt,
                                )
                    else:
                        resolved_backend = "lightweight_local"
                except Exception:
                    resolved_backend = "lightweight_local"
            else:
                resolved_backend = "lightweight_local"

        if resolved_backend == "siglip":
            try:
                self.embedder = MultilingualVisualTextEmbedder(
                    backend="siglip",
                    model_name=siglip_model_name,
                    checkpoint_dir=siglip_ckpt_dir,
                    device=str(self.device),
                    local_files_only=is_auto_backend and (not self.allow_hf_download),
                )
            except Exception as exc:
                logger.warning(
                    "SigLIP embedder (%s) not cached locally or unavailable; falling back to lightweight_local (BM25 over full index remains active): %s",
                    siglip_model_name,
                    exc,
                )
                self.embedder = MultilingualVisualTextEmbedder(
                    backend="lightweight_local",
                    device=str(self.device),
                )
                resolved_backend = "lightweight_local"
        else:
            self.embedder = MultilingualVisualTextEmbedder(
                backend=resolved_backend,  # type: ignore[arg-type]
                device=str(self.device),
            )
        self.embedder_backend = resolved_backend
        self.searcher = self._load_or_build_searcher()
        self.demo_samples = self._load_demo_samples()

    def _load_or_build_tokenizer(self) -> ViWordTokenizer:
        word_path = self.data_dir / "tokenizers" / "word_vocab.json"
        if word_path.exists():
            return ViWordTokenizer.load(word_path)
        fallback_caps = [
            "một cầu thủ đang chơi bóng đá trên sân cỏ xanh",
            "một chú chó màu trắng đang chạy trên bãi biển đầy nắng",
            "một người phụ nữ mặc áo dài màu đỏ đang đi trên đường phố",
            "hai đứa trẻ đang đạp xe đạp trong công viên cây xanh",
            "một con mèo màu đen đang ngồi trên bàn ăn trong phòng khách",
            "một bát phở nóng hổi đặt cạnh bánh mì trên bàn ăn",
            "một chiếc áo khoác màu xanh dương treo trên nền trắng",
            "dòng sông xanh uốn lượn dưới chân núi non hùng vĩ",
        ]
        return ViWordTokenizer().fit(fallback_caps, min_freq=1)

    def _load_demo_samples(self) -> list[dict[str, Any]]:
        if not self.data_dir.exists():
            return []
        for split in ("test", "val", "train"):
            p = self.data_dir / f"{split}.jsonl"
            if p.exists():
                samples = load_canonical_jsonl(p)
                out = []
                for s in samples[:8]:
                    img_p = self.data_dir / s.image_path
                    if img_p.exists():
                        out.append(
                            {
                                "image_id": s.image_id,
                                "path": str(img_p.resolve()),
                                "domain": s.domain,
                                "reference": s.captions[0],
                            }
                        )
                if out:
                    return out
        return []

    def _load_or_build_searcher(self) -> HybridImageSearcher:
        if (self.search_index_dir / "embeddings.safetensors").exists():
            idx = HybridSearchIndex.load(self.search_index_dir)
            # Remap cross-OS image paths (e.g., Linux /tmp/... from Kaggle -> local data_dir)
            for item in idx.metadata:
                img_p = Path(str(item.get("image_path", "")))
                rel_p = item.get("rel_path")
                if not img_p.exists() and rel_p:
                    cand = self.data_dir / str(rel_p)
                    if cand.exists():
                        item["image_path"] = str(cand.resolve())
            if idx.embeddings.ndim != 2 or idx.embeddings.shape[1] != self.embedder.dim:
                logger.info(
                    "Dense index dim (%s) != active embedder dim (%d); keeping all %d BM25 entries (dense vector search skipped until SigLIP-2 is cached).",
                    idx.embeddings.shape,
                    self.embedder.dim,
                    len(idx),
                )
            return HybridImageSearcher(idx, self.embedder)

        # Build an in-memory index from demo data so Tab 2 always works out-of-the-box
        all_samples = []
        if self.data_dir.exists():
            for split in ("train", "val", "test"):
                p = self.data_dir / f"{split}.jsonl"
                if p.exists():
                    all_samples.extend(load_canonical_jsonl(p))
        if all_samples:
            idx = HybridSearchIndex.build_from_samples(all_samples[:48], self.data_dir, self.embedder)
            return HybridImageSearcher(idx, self.embedder)

        # Fallback: generate tiny temp dataset in memory
        tmp_dir = Path(tempfile.mkdtemp(prefix="vicaption_idx_"))
        synth = generate_synthetic_demo_dataset(tmp_dir, num_images=8, image_size=96, seed=42)
        idx = HybridSearchIndex.build_from_samples(synth, tmp_dir, self.embedder)
        return HybridImageSearcher(idx, self.embedder)

    def available_models(self) -> list[str]:
        return list(MODEL_LABELS.keys())

    def loaded_models(self) -> list[str]:
        loaded = list(self._models.keys())
        if self._vlm_model is not None:
            loaded.append("vlm_lora")
        return loaded

    def _find_vlm_adapter_dir(self) -> Path | None:
        if not self.outputs_dir.exists():
            return None
        for pat in ("*exp5*/vlm_config.json", "*vlm*lora*/vlm_config.json", "vlm_config.json"):
            matches = sorted(self.outputs_dir.rglob(pat))
            for cfg_path in reversed(matches):
                parent = cfg_path.parent
                if (parent / "projector.safetensors").exists() and (parent / "lora_adapter").is_dir():
                    return parent
        return None

    def has_vlm_adapter(self) -> bool:
        return self._find_vlm_adapter_dir() is not None

    def vlm_source(self) -> str:
        return self._vlm_source

    def _resolve_tokenizer_for_checkpoint(
        self,
        ckpt: Path,
        tok_type: str,
        expected_vocab_size: int,
    ) -> BaseTokenizer:
        """Find a matching word/BPE tokenizer whose vocab_size aligns with checkpoint weights."""
        rel_name = "word_vocab.json" if tok_type == "word" else "bpe_tokenizer"
        candidate_dirs = [
            ckpt.parent / "tokenizers",
            ckpt.parent.parent / "tokenizers",
            ckpt.parent.parent.parent / "tokenizers",
            self.data_dir / "tokenizers",
        ]
        fallback_loaded: BaseTokenizer | None = None
        seen: set[Path] = set()
        for tok_dir in candidate_dirs:
            tok_path = tok_dir / rel_name
            if tok_path in seen or not tok_path.exists():
                continue
            seen.add(tok_path)
            try:
                tok = load_tokenizer(tok_path)
                if tok.vocab_size == expected_vocab_size:
                    return tok
                if fallback_loaded is None:
                    fallback_loaded = tok
            except Exception:
                continue
        return fallback_loaded if fallback_loaded is not None else self._tokenizer

    def get_vlm_model(self) -> tuple[VLMLoRACaptioner, Any]:
        """Lazily load Exp-5 SigLIP-2 + LoRA VLM (trained adapter with graceful offline fallback)."""
        with self._lock:
            if self._vlm_model is not None:
                return self._vlm_model, self._vlm_tokenizer

            set_seed(42)
            adapter_dir = self._find_vlm_adapter_dir()
            if adapter_dir is not None:
                try:
                    meta = json.loads((adapter_dir / "vlm_config.json").read_text(encoding="utf-8"))
                    pretrained_lm = bool(meta.get("pretrained_lm", False))
                    local_only = True if not pretrained_lm else (not self.allow_hf_download)
                    vlm_model, vlm_tok = VLMLoRACaptioner.from_adapter(
                        adapter_dir,
                        device=self.device,
                        local_files_only=local_only,
                        fallback_tokenizer=self._tokenizer,
                    )
                    if vlm_tok is None:
                        vlm_tok = self._tokenizer
                    enc_meta = meta.get("encoder_arch_meta") or {}
                    vis_cfg = enc_meta.get("vision_config_dict") or {}
                    img_size = int(vis_cfg.get("image_size", 224 if pretrained_lm else 128))
                    self._vlm_model = vlm_model
                    self._vlm_tokenizer = vlm_tok
                    self._vlm_transform = build_image_transforms(
                        image_size=img_size, is_train=False, norm="clip"
                    )
                    self._vlm_source = "trained_lora"
                    logger.info("Loaded trained Exp-5 VLM LoRA adapter from %s", adapter_dir)
                    return self._vlm_model, self._vlm_tokenizer
                except Exception as exc:
                    logger.warning(
                        "Exp-5 LoRA adapter found at %s but base weights are unavailable locally "
                        "(set VICAPTION_ALLOW_HF_DOWNLOAD=1 or pre-download Qwen2.5-0.5B-Instruct & siglip2); "
                        "falling back to lightweight offline VLM LoRA demo: %s",
                        adapter_dir,
                        exc,
                    )

            encoder = SigLIPCLIPEncoder(
                backbone_name="google/siglip2-base-patch16-224",
                pretrained=False,
                d_model=128,
                dropout=0.0,
                image_size=128,
                use_tiny_offline=True,
            )
            vlm_model = VLMLoRACaptioner(
                encoder=encoder,
                pretrained_lm=False,
                projector_type="mlp2x_gelu",
                num_queries=8,
                offline_vocab_size=self._tokenizer.vocab_size,
            ).to(self.device)
            vlm_model.eval()
            self._vlm_model = vlm_model
            self._vlm_tokenizer = self._tokenizer
            self._vlm_transform = build_image_transforms(image_size=128, is_train=False, norm="clip")
            self._vlm_source = "offline_demo"
            logger.info("Initialized offline VLM LoRA demo model")
            return self._vlm_model, self._vlm_tokenizer

    def _find_checkpoint_for_key(self, model_id: str) -> Path | None:
        if not self.outputs_dir.exists():
            return None
        patterns = {
            "lstm_attention": ["*exp1*/*best.safetensors", "*lstm*/*best.safetensors"],
            "modern_transformer": [
                "*exp2b*/*best.safetensors",
                "*exp2a*/*best.safetensors",
                "*cnn_transformer*/*best.safetensors",
                "*exp2*/*best.safetensors",
            ],
            "siglip_transformer": [
                "*exp4*scst*/*best.safetensors",
                "*exp4*/*best.safetensors",
                "*exp3*/*best.safetensors",
                "*siglip*/*best.safetensors",
            ],
        }
        for pat in patterns.get(model_id, []):
            matches = sorted(self.outputs_dir.rglob(pat))
            if matches:
                return matches[-1]
        return None

    def get_model(self, model_id: str) -> ViCaptioner:
        if model_id == "vlm_lora":
            raise ValueError("Model 'vlm_lora' uses VLMLoRACaptioner; call get_vlm_model() instead.")
        if model_id not in MODEL_LABELS:
            model_id = "lstm_attention"
        with self._lock:
            if model_id in self._models:
                return self._models[model_id]

            set_seed(42)
            ckpt = self._find_checkpoint_for_key(model_id)
            img_size = 128
            norm = "clip" if model_id == "siglip_transformer" else "imagenet"

            if ckpt is not None and (ckpt.parent / "config.json").exists():
                with (ckpt.parent / "config.json").open("r", encoding="utf-8") as f:
                    meta = json.load(f)
                m_cfg = meta["model"]
                d_cfg = meta.get("data", {})
                img_size = int(d_cfg.get("image_size", 128))
                enc_cfg = dict(m_cfg["encoder"])
                enc_arch_meta = meta.get("encoder_arch_meta") or {}
                if enc_arch_meta:
                    for k, v in enc_arch_meta.items():
                        if k in {"backbone", "use_tiny_offline", "vision_config_dict", "d_model"}:
                            enc_cfg[k] = v
                enc_cfg["pretrained"] = False
                encoder = build_encoder(enc_cfg, image_size=img_size)
                dec_cfg = m_cfg["decoder"]
                vocab_size = int(meta.get("vocab_size", self._tokenizer.vocab_size))
                tok_type = str(d_cfg.get("tokenizer_type", "word")).lower()
                model_tok = self._resolve_tokenizer_for_checkpoint(ckpt, tok_type, vocab_size)
                decoder: BaseCaptionDecoder
                if dec_cfg.get("type") == "lstm_attention":
                    decoder = LSTMAttentionDecoder(
                        vocab_size=vocab_size,
                        d_enc=encoder.d_model,
                        d_embed=int(dec_cfg.get("d_embed", 256)),
                        d_hidden=int(dec_cfg.get("d_hidden", 512)),
                        d_attn=int(dec_cfg.get("d_attn", 256)),
                        dropout=0.0,
                        use_visual_sentinel=bool(dec_cfg.get("use_visual_sentinel", True)),
                    )
                else:
                    decoder = ModernTransformerDecoder(
                        vocab_size=vocab_size,
                        d_model=int(dec_cfg.get("d_model", encoder.d_model)),
                        nhead=int(dec_cfg.get("nhead", 8)),
                        num_layers=int(dec_cfg.get("num_layers", 4)),
                        d_ff=int(dec_cfg.get("d_ff", 768)),
                        dropout=0.0,
                        max_len=int(dec_cfg.get("max_len", 64)),
                        arch_variant=str(dec_cfg.get("arch_variant", "modern")),
                        weight_tying=bool(dec_cfg.get("weight_tying", True)),
                    )
                captioner = ViCaptioner(encoder, decoder, model_tok, model_id=model_id).to(self.device)
                state = load_file(str(ckpt))
                load_state_dict_tied_strict(captioner, state)
                logger.info("Loaded trained checkpoint %s for %s (strict verified)", ckpt, model_id)
            else:
                # Lightweight offline architecture instance for immediate UI/API smoke usability
                demo_decoder: BaseCaptionDecoder
                if model_id == "siglip_transformer":
                    encoder = build_encoder(
                        {"type": "siglip_clip", "pretrained": False, "d_model": 128, "dropout": 0.0},
                        image_size=img_size,
                    )
                    demo_decoder = ModernTransformerDecoder(
                        vocab_size=self._tokenizer.vocab_size,
                        d_model=128,
                        nhead=4,
                        num_layers=2,
                        d_ff=256,
                        dropout=0.0,
                    )
                elif model_id == "modern_transformer":
                    encoder = build_encoder(
                        {"type": "timm_cnn", "backbone": "resnet18", "pretrained": False, "d_model": 128, "dropout": 0.0},
                        image_size=img_size,
                    )
                    demo_decoder = ModernTransformerDecoder(
                        vocab_size=self._tokenizer.vocab_size,
                        d_model=128,
                        nhead=4,
                        num_layers=2,
                        d_ff=256,
                        dropout=0.0,
                    )
                else:
                    encoder = build_encoder(
                        {"type": "timm_cnn", "backbone": "resnet18", "pretrained": False, "d_model": 128, "dropout": 0.0},
                        image_size=img_size,
                    )
                    demo_decoder = LSTMAttentionDecoder(
                        vocab_size=self._tokenizer.vocab_size,
                        d_enc=128,
                        d_embed=128,
                        d_hidden=256,
                        d_attn=128,
                        dropout=0.0,
                    )
                captioner = ViCaptioner(encoder, demo_decoder, self._tokenizer, model_id=model_id).to(self.device)
                logger.info("Initialized lightweight demo model for %s (no checkpoint found)", model_id)

            captioner.eval()
            self._models[model_id] = captioner
            self._transforms[model_id] = build_image_transforms(image_size=img_size, is_train=False, norm=norm)
            return captioner

    def _image_hash(self, image: Image.Image) -> str:
        buf = io.BytesIO()
        image.convert("RGB").resize((64, 64)).save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()[:16]

    def predict_caption(
        self,
        image: Image.Image,
        model_id: str = "lstm_attention",
        style: str = "standard",
        beam_size: int = 3,
        max_len: int = 28,
        use_clip_rerank: bool = True,
        rerank_beta: float = 0.35,
    ) -> tuple[CaptionPrediction, bool]:
        rgb = image.convert("RGB")
        cache_key = f"{self._image_hash(rgb)}|{model_id}|{style}|{beam_size}|{use_clip_rerank}|{rerank_beta:.2f}"
        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key], True

        img_embeds = None
        text_embed_fn = None

        if model_id == "vlm_lora":
            vlm_model, vlm_tok = self.get_vlm_model()
            tensor = self._vlm_transform(rgb).unsqueeze(0).to(self.device)
            if use_clip_rerank:
                img_np = self.embedder.encode_images([rgb])
                img_embeds = torch.from_numpy(img_np)

                def _vlm_txt_fn(texts: list[str]) -> torch.Tensor:
                    return torch.from_numpy(self.embedder.encode_texts(texts))

                text_embed_fn = _vlm_txt_fn

            wrapped = vlm_model.generate_prediction(
                images=tensor,
                tokenizer=vlm_tok,
                style=style,
                max_new_tokens=max_len,
                model_id="vlm_lora",
                image_embeds=img_embeds,
                text_embed_fn=text_embed_fn,
            )
            with self._lock:
                self._cache[cache_key] = wrapped
                if len(self._cache) > self.max_cache_size:
                    self._cache.popitem(last=False)
            return wrapped, False

        captioner = self.get_model(model_id)
        tf = self._transforms[model_id]
        tensor = tf(rgb).unsqueeze(0).to(self.device)

        effective_beta = rerank_beta if (use_clip_rerank and beam_size > 1) else 0.0
        if effective_beta > 0.0:
            img_np = self.embedder.encode_images([rgb])
            img_embeds = torch.from_numpy(img_np)

            def _txt_fn(texts: list[str]) -> torch.Tensor:
                return torch.from_numpy(self.embedder.encode_texts(texts))

            text_embed_fn = _txt_fn

        pred = captioner.generate(
            images=tensor,
            strategy="beam" if beam_size > 1 else "greedy",
            beam_size=beam_size,
            max_len=max_len,
            return_heatmaps=True,
            rerank_beta=effective_beta,
            image_embeds=img_embeds,
            text_embed_fn=text_embed_fn,
        )[0]

        prefix = STYLE_PREFIX_LABELS.get(style, "")
        final_text = f"{prefix}{pred.caption}".strip() if pred.caption else f"{prefix}ảnh minh họa".strip()
        wrapped = CaptionPrediction(
            caption=final_text,
            tokens=pred.tokens if pred.tokens else ["ảnh"],
            token_heatmaps=pred.token_heatmaps if pred.token_heatmaps else [[[0.5, 0.5], [0.5, 0.5]]],
            log_prob=pred.log_prob,
            clip_confidence=pred.clip_confidence,
            latency_ms=pred.latency_ms,
            model_id=model_id,
        )
        with self._lock:
            self._cache[cache_key] = wrapped
            if len(self._cache) > self.max_cache_size:
                self._cache.popitem(last=False)
        return wrapped, False

    def run_arena(
        self,
        image: Image.Image,
        beam_size: int = 2,
        max_len: int = 28,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for model_id in ARENA_MODEL_IDS:
            label = MODEL_LABELS[model_id]
            pred, _ = self.predict_caption(
                image=image,
                model_id=model_id,
                beam_size=beam_size,
                max_len=max_len,
                use_clip_rerank=False,
            )
            params_cnt = self.get_model(model_id).count_parameters()["total"]
            results.append(
                {
                    "model_id": model_id,
                    "label": label,
                    "caption": pred.caption,
                    "clip_confidence": pred.clip_confidence,
                    "latency_ms": pred.latency_ms,
                    "params_count": params_cnt,
                    "tokens": pred.tokens,
                    "token_heatmaps": pred.token_heatmaps,
                }
            )
        return results

    def _discover_qualitative_files(self) -> dict[str, Path]:
        """Locate per-model qualitative error_analysis.json reports across reports & outputs dirs."""
        found: dict[str, Path] = {}
        search_roots = [
            self.reports_dir / "qualitative_samples",
            self.outputs_dir,
        ]
        # Only fall back to default workspace Kaggle v3 paths when caller did not override dirs
        if not self._custom_reports_dir:
            search_roots.extend(
                [
                    Path("outputs/kaggle_v3/reports/qualitative_samples"),
                    Path("reports/kaggle_v3_summary/reports/qualitative_samples"),
                ]
            )
        if not self._custom_outputs_dir:
            search_roots.append(Path("outputs/kaggle_v3/outputs"))
        for root in search_roots:
            if not root.exists():
                continue
            for p in sorted(root.rglob("error_analysis.json")):
                parent = p.parent
                model_name = parent.parent.name if parent.name == "qualitative_samples" else parent.name
                if model_name not in found:
                    found[model_name] = p
        return found

    def _build_image_path_lookup(self) -> dict[str, str]:
        if self._image_path_lookup_cache is not None:
            return self._image_path_lookup_cache
        lookup: dict[str, str] = {}
        if self.data_dir.exists():
            for split in ("test", "val", "train"):
                p = self.data_dir / f"{split}.jsonl"
                if not p.exists():
                    continue
                try:
                    for sample in load_canonical_jsonl(p):
                        img_p = self.data_dir / sample.image_path
                        if img_p.exists():
                            lookup[sample.image_id] = str(img_p.resolve())
                except Exception:
                    continue
        self._image_path_lookup_cache = lookup
        return lookup

    def list_qualitative_models(self) -> list[str]:
        files = self._discover_qualitative_files()
        preferred = [
            "exp4_siglip_transformer_scst",
            "exp5_siglip_lora_vlm",
            "exp3_siglip_transformer_xe",
            "exp2b_cnn_transformer_bpe_xe",
            "exp2a_cnn_transformer_word_xe",
            "exp1_cnn_lstm_attn_xe",
        ]
        ordered = [m for m in preferred if m in files]
        ordered.extend(sorted(m for m in files if m not in ordered))
        return ordered

    def get_qualitative_samples(
        self,
        model_name: str | None = None,
        view: Literal["best", "worst"] = "best",
        limit: int = 20,
    ) -> dict[str, Any]:
        """Return Top-K Best or Worst predictions enriched with resolved local image paths."""
        files = self._discover_qualitative_files()
        available = self.list_qualitative_models()
        if not available:
            return {
                "model_name": model_name or "none",
                "view": view,
                "num_samples": 0,
                "error_category_counts": {},
                "available_models": [],
                "samples": [],
            }
        chosen = model_name if (model_name and model_name in files) else available[0]
        payload = json.loads(files[chosen].read_text(encoding="utf-8"))
        raw_items = payload.get("best_samples" if view == "best" else "worst_samples", [])
        img_lookup = self._build_image_path_lookup()
        capped_limit = max(1, min(50, int(limit)))

        enriched: list[dict[str, Any]] = []
        for rank_idx, item in enumerate(raw_items[:capped_limit], start=1):
            img_id = str(item.get("image_id", ""))
            resolved_path = img_lookup.get(img_id)
            if resolved_path is None and img_id:
                # Fallback when image was dropped during cleaning or named with split prefix
                for prefix in ("uit_viic_", "ktvic_"):
                    if img_id.startswith(prefix):
                        cand = self.data_dir / "images" / f"{img_id[len(prefix) :]}.jpg"
                        if cand.exists():
                            resolved_path = str(cand.resolve())
                            break
            enriched.append(
                {
                    "rank": rank_idx,
                    "image_id": img_id,
                    "image_path": resolved_path,
                    "domain": str(item.get("domain", "general")),
                    "cider_d": float(item.get("cider_d", 0.0)),
                    "clip_confidence": float(item.get("clip_confidence", 0.0)),
                    "prediction": str(item.get("prediction", "")),
                    "reference": str(item.get("reference", "")),
                    "error_tags": [str(t) for t in item.get("error_tags", [])],
                }
            )
        return {
            "model_name": chosen,
            "view": view,
            "num_samples": int(payload.get("num_samples", len(raw_items))),
            "error_category_counts": {
                str(k): int(v) for k, v in (payload.get("error_category_counts") or {}).items()
            },
            "available_models": available,
            "samples": enriched,
        }

    def list_styles(self) -> list[dict[str, str]]:
        return [{"style_id": k, "prompt_vi": v} for k, v in STYLE_PROMPTS.items()]

    def search_text(
        self,
        query: str,
        top_k: int = 8,
        mode: Literal["hybrid_rrf", "dense", "bm25"] = "hybrid_rrf",
        domain_filter: str | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        hits = self.searcher.search_by_text(
            query_vi=query,
            top_k=top_k,
            mode=mode,
            domain_filter=domain_filter,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hits, latency_ms

    def search_image(
        self,
        image: Image.Image,
        top_k: int = 8,
        domain_filter: str | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        hits = self.searcher.search_by_image(
            image_rgb=image,
            top_k=top_k,
            domain_filter=domain_filter,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hits, latency_ms

    def caption_zip_batch(
        self,
        zip_bytes: bytes,
        model_id: str = "lstm_attention",
        style: str = "ecommerce_seo",
    ) -> tuple[int, list[dict[str, str]], str]:
        safe_images = iter_safe_zip_images(zip_bytes)
        rows: list[dict[str, str]] = []
        for safe_name, img in safe_images:
            pred, _ = self.predict_caption(
                img, model_id=model_id, style=style, beam_size=2, max_len=14
            )
            rows.append(
                {
                    "filename": sanitize_csv_cell(safe_name),
                    "alt_text_vi": sanitize_csv_cell(pred.caption),
                    "clip_confidence": f"{pred.clip_confidence:.1f}",
                    "model_id": sanitize_csv_cell(model_id),
                }
            )
        out_buf = io.StringIO()
        writer = csv.DictWriter(
            out_buf, fieldnames=["filename", "alt_text_vi", "clip_confidence", "model_id"]
        )
        writer.writeheader()
        writer.writerows(rows)
        return len(rows), rows[:20], out_buf.getvalue()

    def tts_base64(self, text: str, voice: str = "vi-VN-HoaiMyNeural") -> str | None:
        audio = _run_async_coro(synthesize_speech_vi(text, voice=voice))
        if not audio:
            return None
        return base64.b64encode(audio).decode("ascii")
