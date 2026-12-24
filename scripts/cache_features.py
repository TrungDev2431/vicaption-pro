"""CLI to precompute and cache spatial image features to Safetensors."""

from __future__ import annotations

import argparse
from pathlib import Path

from vicaption.data.adapters import load_canonical_jsonl
from vicaption.data.feature_extractor import extract_and_cache_features
from vicaption.data.transforms import build_image_transforms
from vicaption.models.encoders import build_encoder
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import get_device

logger = get_logger("cache_features")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute spatial features into safetensors.")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--encoder_type", type=str, default="timm_cnn")
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    all_samples = []
    for split in ("train", "val", "test"):
        p = data_dir / f"{split}.jsonl"
        if p.exists():
            all_samples.extend(load_canonical_jsonl(p))
    if not all_samples:
        raise FileNotFoundError(f"No canonical jsonl splits found in {data_dir}")

    encoder = build_encoder(
        {
            "type": args.encoder_type,
            "backbone": args.backbone,
            "pretrained": not args.no_pretrained,
            "d_model": args.d_model,
            "dropout": 0.0,
        }
    )
    norm = "clip" if args.encoder_type == "siglip_clip" else "imagenet"
    transform = build_image_transforms(image_size=args.image_size, is_train=False, norm=norm)
    out = extract_and_cache_features(
        encoder=encoder,
        samples=all_samples,
        images_root=data_dir,
        transform=transform,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        device=get_device(args.device),
    )
    logger.info("Cached %d images to %s", len(all_samples), out)


if __name__ == "__main__":
    main()
