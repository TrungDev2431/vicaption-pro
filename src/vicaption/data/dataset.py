"""PyTorch Dataset (RGB & Cached Feature modes) and dynamic-padding collate_fn."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import Dataset

from vicaption.contracts.interfaces import BaseTokenizer
from vicaption.contracts.types import PAD_ID, CanonicalSample


class ViCaptionDataset(Dataset):
    """Dataset supporting either raw RGB image loading or precomputed safetensors features."""

    def __init__(
        self,
        samples: list[CanonicalSample],
        tokenizer: BaseTokenizer,
        images_root: str | Path,
        transform=None,
        max_caption_len: int = 32,
        mode: Literal["rgb", "cached_features"] = "rgb",
        feature_cache_dir: str | Path | None = None,
        sample_all_captions: bool = False,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.images_root = Path(images_root)
        self.transform = transform
        self.max_caption_len = max_caption_len
        self.mode = mode
        self.sample_all_captions = sample_all_captions

        self._items: list[tuple[int, int]] = []
        for s_idx, s in enumerate(samples):
            if sample_all_captions:
                for c_idx in range(len(s.captions)):
                    self._items.append((s_idx, c_idx))
            else:
                self._items.append((s_idx, 0))

        self._grid_features: torch.Tensor | None = None
        self._global_features: torch.Tensor | None = None
        self._id_to_idx: dict[str, int] = {}
        self.spatial_hw: tuple[int, int] = (0, 0)

        if self.mode == "cached_features":
            if feature_cache_dir is None:
                raise ValueError("feature_cache_dir is required when mode='cached_features'")
            cache_dir = Path(feature_cache_dir)
            with (cache_dir / "manifest.json").open("r", encoding="utf-8") as f:
                manifest = json.load(f)
            tensors = load_file(str(cache_dir / "features.safetensors"))
            self._grid_features = tensors["grid_features"]
            self._global_features = tensors["global_feature"]
            self._id_to_idx = {str(k): int(v) for k, v in manifest["image_id_to_idx"].items()}
            hw = manifest["spatial_hw"]
            self.spatial_hw = (int(hw[0]), int(hw[1]))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        s_idx, c_idx = self._items[index]
        sample = self.samples[s_idx]
        caption = sample.captions[c_idx]
        token_ids = self.tokenizer.encode(
            caption,
            add_special_tokens=True,
            max_length=self.max_caption_len,
        )
        item: dict[str, Any] = {
            "image_id": sample.image_id,
            "caption_ids": torch.tensor(token_ids, dtype=torch.long),
            "raw_captions": sample.captions,
            "caption_text": caption,
        }
        if self.mode == "rgb":
            with Image.open(self.images_root / sample.image_path) as im:
                rgb = im.convert("RGB")
                item["image"] = self.transform(rgb) if self.transform is not None else rgb
        else:
            feat_idx = self._id_to_idx[sample.image_id]
            assert self._grid_features is not None and self._global_features is not None
            item["grid_feature"] = self._grid_features[feat_idx]
            item["global_feature"] = self._global_features[feat_idx]
            item["spatial_hw"] = self.spatial_hw
        return item


def caption_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Dynamic padding collate function shifting sequences for teacher forcing."""
    seqs = [b["caption_ids"] for b in batch]
    max_len = max(int(s.size(0)) for s in seqs)
    bsz = len(batch)

    padded = torch.full((bsz, max_len), fill_value=PAD_ID, dtype=torch.long)
    lengths = torch.zeros(bsz, dtype=torch.long)
    for i, s in enumerate(seqs):
        n = int(s.size(0))
        padded[i, :n] = s
        lengths[i] = n

    input_ids = padded[:, :-1]
    target_ids = padded[:, 1:]
    attention_mask = (input_ids != PAD_ID).to(torch.bool)

    out: dict[str, Any] = {
        "image_ids": [b["image_id"] for b in batch],
        "input_ids": input_ids,
        "target_ids": target_ids,
        "full_caption_ids": padded,
        "attention_mask": attention_mask,
        "lengths": lengths - 1,
        "raw_captions": [b["raw_captions"] for b in batch],
        "caption_texts": [b["caption_text"] for b in batch],
    }

    if "image" in batch[0]:
        out["images"] = torch.stack([b["image"] for b in batch], dim=0)
    else:
        out["grid_features"] = torch.stack([b["grid_feature"] for b in batch], dim=0)
        out["global_feature"] = torch.stack([b["global_feature"] for b in batch], dim=0)
        out["spatial_hw"] = batch[0]["spatial_hw"]
    return out
