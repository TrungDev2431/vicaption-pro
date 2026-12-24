"""Image preprocessing and augmentation pipelines (torchvision v2)."""

from __future__ import annotations

import torch
from torchvision.transforms import v2

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
CLIP_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


def build_image_transforms(
    image_size: int = 224,
    is_train: bool = True,
    horizontal_flip: bool = False,
    norm: str = "imagenet",
) -> v2.Compose:
    """Build deterministic or training transforms.

    NOTE: `horizontal_flip` defaults to False so left/right Vietnamese spatial captions
    ("bên trái" / "bên phải") stay semantically faithful.
    """
    mean, std = (CLIP_MEAN, CLIP_STD) if norm == "clip" else (IMAGENET_MEAN, IMAGENET_STD)
    ops: list = []
    if is_train:
        ops.append(v2.RandomResizedCrop(size=(image_size, image_size), scale=(0.85, 1.0), antialias=True))
        if horizontal_flip:
            ops.append(v2.RandomHorizontalFlip(p=0.5))
        ops.append(v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02))
    else:
        ops.append(v2.Resize(size=(image_size, image_size), antialias=True))

    ops.extend(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return v2.Compose(ops)
