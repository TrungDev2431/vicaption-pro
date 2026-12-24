"""Data module public exports."""

from vicaption.data.adapters import (
    HF_DATASET_PRESETS,
    generate_synthetic_demo_dataset,
    load_canonical_jsonl,
    load_coco_style_json,
    load_huggingface_caption_dataset,
    parse_hf_rows_to_canonical,
    save_canonical_jsonl,
)
from vicaption.data.dataset import ViCaptionDataset, caption_collate_fn
from vicaption.data.deduplication import (
    assign_leakage_free_splits,
    compute_image_phash,
    verify_zero_leakage,
)
from vicaption.data.tokenizer import ViSubwordTokenizer, ViWordTokenizer, load_tokenizer
from vicaption.data.transforms import build_image_transforms

__all__ = [
    "HF_DATASET_PRESETS",
    "load_coco_style_json",
    "parse_hf_rows_to_canonical",
    "load_huggingface_caption_dataset",
    "generate_synthetic_demo_dataset",
    "save_canonical_jsonl",
    "load_canonical_jsonl",
    "compute_image_phash",
    "assign_leakage_free_splits",
    "verify_zero_leakage",
    "ViWordTokenizer",
    "ViSubwordTokenizer",
    "load_tokenizer",
    "build_image_transforms",
    "ViCaptionDataset",
    "caption_collate_fn",
]
