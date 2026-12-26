"""Multimodal Vietnamese visual-text embedders emitting L2-normalized vectors.

Supports:
- `lightweight_local`: fast offline deterministic embedder combining image color/spatial
  descriptors and Vietnamese character/word hash projections (ideal for unit tests and CPU demo).
- `siglip`: Hugging Face SigLIP / SigLIP-2 multilingual visual-text model.
- `open_clip`: OpenCLIP / Multilingual-CLIP model.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vicaption.utils.reproducibility import get_device, resolve_amp_dtype
from vicaption.utils.text_vn import tokenize_for_eval

# Lightweight keyword-to-color/scene semantic bridge for offline demo alignment
_SCENE_TOKENS: dict[str, int] = {
    "bóng": 0,
    "cầu": 0,
    "sân": 0,
    "cỏ": 0,
    "vận": 0,
    "đấu": 0,
    "thể": 0,
    "chó": 1,
    "biển": 1,
    "bãi": 1,
    "cát": 1,
    "mây": 1,
    "trời": 1,
    "nắng": 1,
    "đường": 2,
    "phố": 2,
    "giao": 2,
    "thông": 2,
    "xe": 2,
    "dài": 2,
    "đèn": 2,
    "công": 3,
    "viên": 3,
    "đạp": 3,
    "trẻ": 3,
    "cam": 3,
    "học": 3,
    "bạn": 3,
    "mèo": 4,
    "phòng": 4,
    "khách": 4,
    "bàn": 4,
    "gỗ": 4,
    "máy": 4,
    "sách": 4,
    "phở": 5,
    "bánh": 5,
    "mì": 5,
    "thức": 5,
    "ăn": 5,
    "hàng": 5,
    "phê": 5,
    "khoác": 6,
    "áo": 6,
    "sản": 6,
    "phẩm": 6,
    "giày": 6,
    "túi": 6,
    "cửa": 6,
    "núi": 7,
    "sông": 7,
    "nông": 7,
    "thôn": 7,
    "bình": 7,
    "minh": 7,
    "chim": 7,
}


def _l2_normalize_np(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (mat / norms).astype(np.float32)


def _hash_feature(text: str, dim: int = 128) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_for_eval(text, mode="syllable")
    for tok in tokens:
        # Semantic bucket signal (first 16 dims)
        if tok in _SCENE_TOKENS:
            vec[_SCENE_TOKENS[tok]] += 2.0
        # Deterministic hashed bag-of-ngrams (remaining dims)
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        idx = 16 + (h % (dim - 16))
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    return _l2_normalize_np(vec[None, :])[0]


def _image_descriptor(img: Image.Image, dim: int = 128) -> np.ndarray:
    rgb = img.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # (32, 32, 3)
    vec = np.zeros(dim, dtype=np.float32)
    mean_rgb = arr.mean(axis=(0, 1))
    std_rgb = arr.std(axis=(0, 1))
    # Coarse color + spatial 4x4 grid luminance + RGB stats
    vec[16:19] = mean_rgb
    vec[19:22] = std_rgb
    lum = arr.mean(axis=-1)
    grid = lum.reshape(4, 8, 4, 8).mean(axis=(1, 3)).flatten()  # 16
    vec[22:38] = grid
    # RGB histograms (8 bins x 3 channels = 24)
    pos = 38
    for ch in range(3):
        hist, _ = np.histogram(arr[:, :, ch], bins=8, range=(0.0, 1.0), density=False)
        vec[pos : pos + 8] = hist.astype(np.float32) / float(arr.shape[0] * arr.shape[1])
        pos += 8
    # Simple color-prototype projection into first 8 dims matching synthetic/real dominant hues
    r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
    vec[0] = max(0.0, g - r) * 1.5  # green sports field
    vec[1] = max(0.0, b - r) * 1.5  # blue sky/beach
    vec[2] = max(0.0, 1.0 - abs(r - g) - abs(g - b)) * (0.6 if lum.mean() < 0.55 else 0.1)  # neutral street
    vec[3] = max(0.0, g - b) * 1.2
    vec[4] = max(0.0, r - b) * 0.9 if lum.mean() < 0.65 else 0.0
    vec[5] = max(0.0, r + g - b) * 0.8
    vec[6] = float(lum.mean()) if lum.mean() > 0.72 else 0.0  # bright white ecommerce bg
    vec[7] = float(std_rgb.mean()) * 1.8
    # Fill remaining tail smoothly via cosine projection
    rem = dim - pos
    if rem > 0:
        for k in range(rem):
            vec[pos + k] = math.sin(float(k + 1) * (r * 3.1 + g * 5.7 + b * 7.3)) * 0.15
    return _l2_normalize_np(vec[None, :])[0]


def _unwrap_feature_tensor(output: object) -> torch.Tensor:
    """Safely extract feature tensor across Transformers 4.x and 5.x outputs."""
    if isinstance(output, torch.Tensor):
        return output
    pooler = getattr(output, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    last_hidden = getattr(output, "last_hidden_state", None)
    if isinstance(last_hidden, torch.Tensor):
        return last_hidden.mean(dim=1)
    raise TypeError(f"Unsupported feature output type from vision/text model: {type(output)}")


class MultilingualVisualTextEmbedder:
    """Unified L2-normalized image & Vietnamese text embedder."""

    def __init__(
        self,
        backend: Literal["lightweight_local", "siglip", "open_clip"] = "lightweight_local",
        model_name: str = "google/siglip2-base-patch16-224",
        dim: int = 128,
        device: str = "auto",
        local_files_only: bool = False,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.checkpoint_dir = str(checkpoint_dir) if checkpoint_dir is not None else None
        self.dim = dim
        self.device = get_device(device)
        self._model: Any = None
        self._processor: Any = None
        self._tokenizer: Any = None

        if backend == "siglip":
            from transformers import AutoModel, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                model_name, local_files_only=local_files_only
            )
            self._model = (
                AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
                .to(self.device)
                .eval()
            )
            if checkpoint_dir is not None:
                self._load_contrastive_checkpoint(Path(checkpoint_dir))
            cfg = self._model.config
            proj_dim = (
                getattr(cfg, "projection_dim", None)
                or getattr(getattr(cfg, "vision_config", None), "hidden_size", None)
                or dim
            )
            self.dim = int(proj_dim)
        elif backend == "open_clip":
            import open_clip  # type: ignore[import-not-found]

            model, _, preprocess = open_clip.create_model_and_transforms(model_name)
            self._model = model.to(self.device).eval()
            self._processor = preprocess
            self._tokenizer = open_clip.get_tokenizer(model_name)

    def _load_contrastive_checkpoint(self, ckpt_dir: Path) -> None:
        """Apply fine-tuned SigLIP-2 contrastive delta weights (safetensors) cleanly."""
        from safetensors.torch import load_file

        delta_path = ckpt_dir / "contrastive_delta.safetensors"
        if not delta_path.exists():
            delta_path = ckpt_dir / "model.safetensors"
        if not delta_path.exists():
            raise FileNotFoundError(
                f"No contrastive_delta.safetensors or model.safetensors found in {ckpt_dir}"
            )
        raw_state = load_file(str(delta_path))
        model_dtype = next(self._model.parameters()).dtype
        cast_state = {k: v.to(device=self.device, dtype=model_dtype) for k, v in raw_state.items()}
        _, unexpected = self._model.load_state_dict(cast_state, strict=False)
        if unexpected:
            raise RuntimeError(
                f"Unexpected keys when loading contrastive checkpoint from {delta_path}: {unexpected[:5]}"
            )
        self._model.eval()

    def _autocast(self):
        use_amp, dtype, _ = resolve_amp_dtype(self.device, "auto")
        if use_amp and dtype is not None:
            return torch.amp.autocast("cuda", dtype=dtype)
        return torch.amp.autocast("cpu", enabled=False)

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image], batch_size: int = 64) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.backend == "lightweight_local":
            arr = np.stack([_image_descriptor(im, dim=self.dim) for im in images], axis=0)
            return _l2_normalize_np(arr)
        bsz = max(1, int(batch_size))
        chunks: list[np.ndarray] = []
        for start in range(0, len(images), bsz):
            sub = images[start : start + bsz]
            if self.backend == "siglip":
                inputs = self._processor(images=sub, return_tensors="pt").to(self.device)
                with self._autocast():
                    raw_feats = self._model.get_image_features(**inputs)
                feats = F.normalize(_unwrap_feature_tensor(raw_feats).float(), dim=-1)
                chunks.append(feats.cpu().numpy().astype(np.float32))
            else:
                tensors = torch.stack([self._processor(im.convert("RGB")) for im in sub], dim=0).to(self.device)
                with self._autocast():
                    raw_feats = self._model.encode_image(tensors)
                feats = F.normalize(_unwrap_feature_tensor(raw_feats).float(), dim=-1)
                chunks.append(feats.cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    @torch.no_grad()
    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.backend == "lightweight_local":
            arr = np.stack([_hash_feature(t, dim=self.dim) for t in texts], axis=0)
            return _l2_normalize_np(arr)
        bsz = max(1, int(batch_size))
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), bsz):
            sub = texts[start : start + bsz]
            if self.backend == "siglip":
                inputs = self._processor(
                    text=[t.lower() for t in sub],
                    padding="max_length",
                    max_length=64,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                with self._autocast():
                    raw_feats = self._model.get_text_features(**inputs)
                feats = F.normalize(_unwrap_feature_tensor(raw_feats).float(), dim=-1)
                chunks.append(feats.cpu().numpy().astype(np.float32))
            else:
                tokens = self._tokenizer(sub).to(self.device)
                with self._autocast():
                    raw_feats = self._model.encode_text(tokens)
                feats = F.normalize(_unwrap_feature_tensor(raw_feats).float(), dim=-1)
                chunks.append(feats.cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)
