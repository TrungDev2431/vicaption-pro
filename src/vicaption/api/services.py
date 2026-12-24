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
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image
from safetensors.torch import load_file

from vicaption.contracts.types import CaptionPrediction
from vicaption.data.adapters import generate_synthetic_demo_dataset, load_canonical_jsonl
from vicaption.data.tokenizer import ViWordTokenizer
from vicaption.data.transforms import build_image_transforms
from vicaption.models.captioner import ViCaptioner, load_state_dict_tied_strict
from vicaption.models.encoders import build_encoder
from vicaption.models.lstm_attention import LSTMAttentionDecoder
from vicaption.models.transformer_decoder import ModernTransformerDecoder
from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
from vicaption.retrieval.indexer import HybridSearchIndex
from vicaption.retrieval.searcher import HybridImageSearcher
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import get_device, set_seed

logger = get_logger("services")

MODEL_LABELS: dict[str, str] = {
    "lstm_attention": "Tier 1: CNN + Adaptive LSTM-Attention",
    "modern_transformer": "Tier 2: CNN + Modern Transformer (RoPE/KV-Cache)",
    "siglip_transformer": "Tier 3: SigLIP-2 + Transformer + SCST",
}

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


class ViCaptionService:
    """Centralized inference, retrieval, and TTS service shared by FastAPI and Gradio UI."""

    def __init__(
        self,
        data_dir: str | Path = "data/demo_canonical",
        outputs_dir: str | Path = "outputs",
        search_index_dir: str | Path = "data/demo_search_index",
        embedder_backend: str = "lightweight_local",
        device: str = "auto",
        max_cache_size: int = 128,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.outputs_dir = Path(outputs_dir)
        self.search_index_dir = Path(search_index_dir)
        self.embedder_backend = embedder_backend
        self.device = get_device(device)
        self.max_cache_size = max_cache_size

        self._lock = threading.Lock()
        self._models: dict[str, ViCaptioner] = {}
        self._transforms: dict[str, Any] = {}
        self._cache: OrderedDict[str, CaptionPrediction] = OrderedDict()
        self._tokenizer = self._load_or_build_tokenizer()

        self.embedder = MultilingualVisualTextEmbedder(
            backend=embedder_backend,  # type: ignore[arg-type]
            device=str(self.device),
        )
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
        return list(self._models.keys())

    def _find_checkpoint_for_key(self, model_id: str) -> Path | None:
        if not self.outputs_dir.exists():
            return None
        patterns = {
            "lstm_attention": ["*lstm*/*best.safetensors", "*exp1*/*best.safetensors"],
            "modern_transformer": ["*cnn_transformer*/*best.safetensors", "*exp2*/*best.safetensors"],
            "siglip_transformer": ["*siglip*/*best.safetensors", "*exp3*/*best.safetensors"],
        }
        for pat in patterns.get(model_id, []):
            matches = sorted(self.outputs_dir.glob(pat))
            if matches:
                return matches[-1]
        return None

    def get_model(self, model_id: str) -> ViCaptioner:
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
                captioner = ViCaptioner(encoder, decoder, self._tokenizer, model_id=model_id).to(self.device)
                state = load_file(str(ckpt))
                load_state_dict_tied_strict(captioner, state)
                logger.info("Loaded trained checkpoint %s for %s (strict verified)", ckpt, model_id)
            else:
                # Lightweight offline architecture instance for immediate UI/API smoke usability
                if model_id == "siglip_transformer":
                    encoder = build_encoder(
                        {"type": "siglip_clip", "pretrained": False, "d_model": 128, "dropout": 0.0},
                        image_size=img_size,
                    )
                    decoder = ModernTransformerDecoder(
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
                    decoder = ModernTransformerDecoder(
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
                    decoder = LSTMAttentionDecoder(
                        vocab_size=self._tokenizer.vocab_size,
                        d_enc=128,
                        d_embed=128,
                        d_hidden=256,
                        d_attn=128,
                        dropout=0.0,
                    )
                captioner = ViCaptioner(encoder, decoder, self._tokenizer, model_id=model_id).to(self.device)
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
        max_len: int = 16,
        use_clip_rerank: bool = True,
        rerank_beta: float = 0.35,
    ) -> tuple[CaptionPrediction, bool]:
        rgb = image.convert("RGB")
        cache_key = f"{self._image_hash(rgb)}|{model_id}|{style}|{beam_size}|{use_clip_rerank}|{rerank_beta:.2f}"
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key], True

        captioner = self.get_model(model_id)
        tf = self._transforms[model_id]
        tensor = tf(rgb).unsqueeze(0).to(self.device)

        img_embeds = None
        text_embed_fn = None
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
        self._cache[cache_key] = wrapped
        if len(self._cache) > self.max_cache_size:
            self._cache.popitem(last=False)
        return wrapped, False

    def run_arena(
        self,
        image: Image.Image,
        beam_size: int = 2,
        max_len: int = 14,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for model_id, label in MODEL_LABELS.items():
            pred, _ = self.predict_caption(
                image=image,
                model_id=model_id,
                beam_size=beam_size,
                max_len=max_len,
                use_clip_rerank=True,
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
        rows: list[dict[str, str]] = []
        allowed_ext = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            for name in sorted(zf.namelist()):
                if name.endswith("/") or Path(name).suffix.lower() not in allowed_ext:
                    continue
                with zf.open(name) as f:
                    img = Image.open(io.BytesIO(f.read())).convert("RGB")
                pred, _ = self.predict_caption(img, model_id=model_id, style=style, beam_size=2, max_len=14)
                rows.append(
                    {
                        "filename": name,
                        "alt_text_vi": pred.caption,
                        "clip_confidence": f"{pred.clip_confidence:.1f}",
                        "model_id": model_id,
                    }
                )
        out_buf = io.StringIO()
        writer = csv.DictWriter(out_buf, fieldnames=["filename", "alt_text_vi", "clip_confidence", "model_id"])
        writer.writeheader()
        writer.writerows(rows)
        return len(rows), rows[:20], out_buf.getvalue()

    def tts_base64(self, text: str, voice: str = "vi-VN-HoaiMyNeural") -> str | None:
        audio = _run_async_coro(synthesize_speech_vi(text, voice=voice))
        if not audio:
            return None
        return base64.b64encode(audio).decode("ascii")
