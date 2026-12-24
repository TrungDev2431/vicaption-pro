"""Dual-mode Safetensors spatial feature cache for fast decoder & SCST training."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import save_file

from vicaption.contracts.interfaces import BaseVisualEncoder
from vicaption.contracts.types import CanonicalSample
from vicaption.utils.reproducibility import get_device


@torch.no_grad()
def extract_and_cache_features(
    encoder: BaseVisualEncoder,
    samples: list[CanonicalSample],
    images_root: str | Path,
    transform,
    output_dir: str | Path,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> Path:
    """Extract spatial grid_features & global_feature once and persist via safetensors."""
    dev = device or get_device("auto")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(images_root)

    encoder = encoder.to(dev)
    encoder.eval()

    grid_list: list[torch.Tensor] = []
    global_list: list[torch.Tensor] = []
    image_id_to_idx: dict[str, int] = {}
    spatial_hw: tuple[int, int] = (0, 0)

    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        imgs = []
        for s in chunk:
            with Image.open(root / s.image_path) as im:
                imgs.append(transform(im.convert("RGB")))
        batch_tensor = torch.stack(imgs, dim=0).to(dev)
        out = encoder(batch_tensor)
        spatial_hw = out.spatial_hw
        grid_list.append(out.grid_features.detach().cpu().to(torch.float32))
        global_list.append(out.global_feature.detach().cpu().to(torch.float32))
        for offset, s in enumerate(chunk):
            image_id_to_idx[s.image_id] = start + offset

    all_grid = torch.cat(grid_list, dim=0)
    all_global = torch.cat(global_list, dim=0)
    save_file({"grid_features": all_grid, "global_feature": all_global}, str(out_dir / "features.safetensors"))

    manifest = {
        "num_images": len(samples),
        "spatial_hw": list(spatial_hw),
        "d_model": int(all_grid.size(-1)),
        "image_id_to_idx": image_id_to_idx,
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return out_dir
