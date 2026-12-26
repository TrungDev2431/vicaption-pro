"""Contrastive fine-tuning (Symmetric InfoNCE) for SigLIP-2 Vietnamese Image-Text Retrieval.

Designed for memory efficiency and zero-shot preservation on Tesla T4 (16GB) & CPU offline tests:
- Freezes the massive 256K multilingual text embedding table and bottom layers.
- Unfreezes top-K vision & text transformer blocks plus final norms & projection heads.
- Samples 1 caption per unique image per batch so every in-batch off-diagonal pair is a true negative.
- Selects best checkpoint strictly on held-out `val` Dense R@1 (zero test leakage).
- Exports compact FP16 safetensors delta (`contrastive_delta.safetensors`, ~115 MB vs 1.5 GB full).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset

from vicaption.contracts.types import CanonicalSample
from vicaption.retrieval.embedder import _unwrap_feature_tensor
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import resolve_amp_dtype

logger = get_logger("contrastive")


def symmetric_infonce_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    log_temp: torch.Tensor,
    *,
    label_smoothing: float = 0.05,
    min_scale: float = 5.0,
    max_scale: float = 100.0,
) -> torch.Tensor:
    """Symmetric Image<->Text InfoNCE loss in FP32 with clamped learnable logit scale."""
    img_n = F.normalize(image_embeds.float(), dim=-1)
    txt_n = F.normalize(text_embeds.float(), dim=-1)
    scale = log_temp.float().exp().clamp(min=min_scale, max=max_scale)
    logits = scale * (img_n @ txt_n.T)  # (B, B)
    targets = torch.arange(logits.size(0), device=logits.device, dtype=torch.long)
    loss_i2t = F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
    loss_t2i = F.cross_entropy(logits.T, targets, label_smoothing=label_smoothing)
    return 0.5 * (loss_i2t + loss_t2i)


def configure_contrastive_trainable_params(
    model: nn.Module,
    *,
    unfreeze_vision_layers: int = 4,
    unfreeze_text_layers: int = 4,
) -> dict[str, int]:
    """Freeze base embeddings/lower blocks and unfreeze top-K vision & text layers + projection heads."""
    for p in model.parameters():
        p.requires_grad = False

    def _unfreeze_module(mod: nn.Module | None) -> None:
        if mod is None:
            return
        for p in mod.parameters():
            p.requires_grad = True

    vis = getattr(model, "vision_model", None)
    if vis is not None:
        enc = getattr(vis, "encoder", None)
        layers = list(getattr(enc, "layers", [])) if enc is not None else []
        if unfreeze_vision_layers > 0 and layers:
            for layer in layers[-unfreeze_vision_layers:]:
                _unfreeze_module(layer)
        _unfreeze_module(getattr(vis, "post_layernorm", None))
        _unfreeze_module(getattr(vis, "head", None))

    txt = getattr(model, "text_model", None)
    if txt is not None:
        enc = getattr(txt, "encoder", None)
        layers = list(getattr(enc, "layers", [])) if enc is not None else []
        if unfreeze_text_layers > 0 and layers:
            for layer in layers[-unfreeze_text_layers:]:
                _unfreeze_module(layer)
        _unfreeze_module(getattr(txt, "final_layer_norm", None))
        _unfreeze_module(getattr(txt, "head", None))

    # Also unfreeze any top-level projection heads (e.g. CLIPModel visual_projection / text_projection)
    _unfreeze_module(getattr(model, "visual_projection", None))
    _unfreeze_module(getattr(model, "text_projection", None))

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def save_contrastive_delta(
    model: nn.Module,
    output_dir: str | Path,
    meta: dict[str, Any],
    *,
    dtype: torch.dtype = torch.float16,
) -> Path:
    """Save only fine-tuned (trainable) parameters as compact safetensors + config metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    delta_state: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            t = param.detach().cpu()
            if t.is_floating_point():
                t = t.to(dtype=dtype)
            delta_state[name] = t.contiguous()
    if not delta_state:
        raise RuntimeError("No trainable parameters found when saving contrastive delta.")
    delta_path = out / "contrastive_delta.safetensors"
    save_file(delta_state, str(delta_path))

    cfg = {
        **meta,
        "num_delta_tensors": len(delta_state),
        "delta_size_mb": round(delta_path.stat().st_size / (1024 * 1024), 3),
        "delta_dtype": str(dtype).replace("torch.", ""),
    }
    (out / "contrastive_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return delta_path


def load_contrastive_delta_into(model: nn.Module, checkpoint_dir: str | Path) -> int:
    """Load saved contrastive delta weights back into a base dual-encoder model."""
    ckpt = Path(checkpoint_dir)
    delta_path = ckpt / "contrastive_delta.safetensors"
    if not delta_path.exists():
        raise FileNotFoundError(f"Missing contrastive_delta.safetensors in {ckpt}")
    raw = load_file(str(delta_path))
    target_device = next(model.parameters()).device
    target_dtype = next(model.parameters()).dtype
    casted = {k: v.to(device=target_device, dtype=target_dtype) for k, v in raw.items()}
    _, unexpected = model.load_state_dict(casted, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected delta keys in {delta_path}: {unexpected[:5]}")
    return len(casted)


class ContrastiveImageTextDataset(Dataset):
    """Unique-image dataset sampling 1 Vietnamese caption per image per epoch."""

    def __init__(
        self,
        samples: list[CanonicalSample],
        images_root: str | Path,
        *,
        is_train: bool = True,
        seed: int = 42,
    ) -> None:
        self.samples = [s for s in samples if s.captions]
        self.images_root = Path(images_root)
        self.is_train = is_train
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        with Image.open(self.images_root / s.image_path) as im:
            rgb = im.convert("RGB").copy()
        # Use global `random` (seeded per worker & per epoch by DataLoader `seed_worker`)
        # so multi-worker fork on Linux never repeats the same caption across epochs.
        cap = random.choice(s.captions) if (self.is_train and len(s.captions) > 1) else s.captions[0]
        return {
            "image_id": s.image_id,
            "image": rgb,
            "text": cap.lower(),
        }


def compute_retrieval_metrics_from_embeddings(
    image_embs: np.ndarray,
    text_embs: np.ndarray,
) -> dict[str, float]:
    """Compute exact Text-to-Image Recall@1, R@5, R@10, MRR, and MedianRank on aligned pairs.

    Uses pessimistic tie-breaking and explicit non-finite guarding so collapsed (constant/zero)
    or NaN embeddings receive worst rank `N` (R@1 = 0.0%) rather than a false 100% R@1.
    """
    n = int(min(image_embs.shape[0], text_embs.shape[0]))
    if n == 0:
        return {"R@1": 0.0, "R@5": 0.0, "R@10": 0.0, "MRR": 0.0, "MedianRank": 0.0}
    sim = torch.matmul(
        torch.from_numpy(np.ascontiguousarray(text_embs[:n], dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(image_embs[:n], dtype=np.float32)).T,
    ).numpy()  # (N, N)
    diag = np.diag(sim)[:, None]
    row_finite = np.all(np.isfinite(sim), axis=1) & np.isfinite(diag[:, 0])
    # Pessimistic 1-indexed rank: count gallery items with similarity >= diagonal (includes self).
    # For strictly unique scores this equals (sim > diag).sum() + 1; for collapsed ties it yields N.
    pessimistic_ranks = (sim >= diag).sum(axis=1)
    ranks = np.where(row_finite, np.maximum(1, pessimistic_ranks), n)
    return {
        "R@1": round(100.0 * float(np.mean(ranks <= 1)), 2),
        "R@5": round(100.0 * float(np.mean(ranks <= 5)), 2),
        "R@10": round(100.0 * float(np.mean(ranks <= 10)), 2),
        "MRR": round(100.0 * float(np.mean(1.0 / ranks.astype(np.float64))), 2),
        "MedianRank": float(np.median(ranks)),
    }


class _OfflineTinyProcessor:
    """Lightweight deterministic image+text processor for offline unit tests / fast_dev_run."""

    def __init__(self, image_size: int = 64, vocab_size: int = 256, max_length: int = 24) -> None:
        self.image_size = image_size
        self.vocab_size = vocab_size
        self.max_length = max_length

    def __call__(
        self,
        *,
        images: list[Image.Image] | None = None,
        text: list[str] | None = None,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        if images is not None:
            arrs = []
            for im in images:
                r = im.convert("RGB").resize((self.image_size, self.image_size))
                t = torch.from_numpy(np.asarray(r, dtype=np.float32) / 255.0).permute(2, 0, 1)
                arrs.append((t - 0.5) * 2.0)
            out["pixel_values"] = torch.stack(arrs, dim=0)
        if text is not None:
            rows = []
            for s in text:
                toks = [1 + (abs(hash(w)) % max(2, self.vocab_size - 2)) for w in s.split()[: self.max_length]]
                toks = toks + [0] * (self.max_length - len(toks))
                rows.append(toks[: self.max_length])
            out["input_ids"] = torch.tensor(rows, dtype=torch.long)
        return out


def build_tiny_offline_siglip(
    image_size: int = 64,
    vocab_size: int = 256,
    hidden_size: int = 64,
) -> tuple[nn.Module, Any]:
    """Instantiate a tiny random-init SiglipModel + offline processor for zero-network tests."""
    from transformers import SiglipConfig, SiglipModel, SiglipTextConfig, SiglipVisionConfig

    vcfg = SiglipVisionConfig(
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=image_size,
        patch_size=16,
    )
    tcfg = SiglipTextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
    )
    cfg = SiglipConfig(vision_config=vcfg.to_dict(), text_config=tcfg.to_dict())
    model = SiglipModel(cfg)
    processor = _OfflineTinyProcessor(image_size=image_size, vocab_size=vocab_size, max_length=24)
    return model, processor


@torch.no_grad()
def evaluate_siglip_dense_retrieval(
    model: nn.Module,
    processor: Any,
    samples: list[CanonicalSample],
    images_root: str | Path,
    device: torch.device,
    batch_size: int = 32,
    max_text_len: int = 64,
) -> dict[str, float]:
    """Evaluate Text-to-Image Dense Retrieval Recall@K using a dual-encoder SigLIP model."""
    model.eval()
    valid = [s for s in samples if s.captions]
    if not valid:
        return {"R@1": 0.0, "R@5": 0.0, "R@10": 0.0, "MRR": 0.0, "MedianRank": 0.0}

    use_amp, amp_dtype, _ = resolve_amp_dtype(device, "auto")

    def _autocast():
        if use_amp and amp_dtype is not None:
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return torch.amp.autocast("cpu", enabled=False)

    root = Path(images_root)
    img_chunks: list[np.ndarray] = []
    txt_chunks: list[np.ndarray] = []
    for start in range(0, len(valid), batch_size):
        chunk = valid[start : start + batch_size]
        pils: list[Image.Image] = []
        texts: list[str] = []
        for s in chunk:
            with Image.open(root / s.image_path) as im:
                pils.append(im.convert("RGB").copy())
            texts.append(s.captions[0].lower())
        img_in = processor(images=pils, return_tensors="pt")
        txt_in = processor(
            text=texts,
            padding="max_length",
            max_length=max_text_len,
            truncation=True,
            return_tensors="pt",
        )
        img_in = {k: v.to(device) for k, v in img_in.items()}
        txt_in = {k: v.to(device) for k, v in txt_in.items()}
        with _autocast():
            raw_img = model.get_image_features(**img_in)  # type: ignore[operator]
            raw_txt = model.get_text_features(**txt_in)  # type: ignore[operator]
        im_f = F.normalize(_unwrap_feature_tensor(raw_img).float(), dim=-1).cpu().numpy()
        tx_f = F.normalize(_unwrap_feature_tensor(raw_txt).float(), dim=-1).cpu().numpy()
        img_chunks.append(im_f)
        txt_chunks.append(tx_f)

    return compute_retrieval_metrics_from_embeddings(
        np.concatenate(img_chunks, axis=0),
        np.concatenate(txt_chunks, axis=0),
    )


def init_log_temperature(init_scale: float = 20.0, device: torch.device | str = "cpu") -> nn.Parameter:
    """Create a learnable log-temperature parameter for Symmetric InfoNCE."""
    return nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32, device=device))
