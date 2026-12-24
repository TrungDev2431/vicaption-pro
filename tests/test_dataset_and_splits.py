"""Unit tests for data adapters, pHash deduplication, zero leakage, and ViCaptionDataset."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from vicaption.contracts.types import BOS_ID, EOS_ID, PAD_ID, CanonicalSample
from vicaption.data.adapters import (
    generate_synthetic_demo_dataset,
    load_canonical_jsonl,
    save_canonical_jsonl,
)
from vicaption.data.dataset import ViCaptionDataset, caption_collate_fn
from vicaption.data.deduplication import assign_leakage_free_splits, verify_zero_leakage
from vicaption.data.tokenizer import ViWordTokenizer
from vicaption.data.transforms import build_image_transforms


def test_phash_near_duplicates_stay_in_same_split(tmp_path: Path) -> None:
    samples = generate_synthetic_demo_dataset(tmp_path, num_images=16, image_size=96, seed=7)
    # Duplicate image 0 as a new sample ID pointing to an identical copy
    dup_file = tmp_path / "images" / "dup_0000.png"
    shutil.copy(tmp_path / samples[0].image_path, dup_file)
    dup_sample = CanonicalSample(
        image_id="demo_dup_0000",
        image_path="images/dup_0000.png",
        split="train",
        captions=samples[0].captions,
        captions_segmented=samples[0].captions_segmented,
        domain=samples[0].domain,
    )
    all_samples = [*samples, dup_sample]
    splits = assign_leakage_free_splits(
        all_samples,
        images_root=tmp_path,
        ratios=(0.7, 0.15, 0.15),
        hamming_threshold=4,
        seed=42,
    )
    ok, report = verify_zero_leakage(splits, images_root=tmp_path)
    assert ok, f"Unexpected leakage: {report}"

    # Verify original and duplicate landed in the exact same split
    orig_split = next(name for name, items in splits.items() if any(x.image_id == "demo_0000" for x in items))
    dup_split = next(name for name, items in splits.items() if any(x.image_id == "demo_dup_0000" for x in items))
    assert orig_split == dup_split


def test_dataset_rgb_and_cached_feature_modes(tmp_path: Path) -> None:
    samples = generate_synthetic_demo_dataset(tmp_path, num_images=12, image_size=96, seed=11)
    jsonl_path = tmp_path / "all.jsonl"
    save_canonical_jsonl(samples, jsonl_path)
    reloaded = load_canonical_jsonl(jsonl_path)
    assert len(reloaded) == 12

    caps = [c for s in reloaded for c in s.captions]
    tok = ViWordTokenizer().fit(caps, min_freq=1)
    transform = build_image_transforms(image_size=64, is_train=False)

    # RGB mode
    ds_rgb = ViCaptionDataset(
        samples=reloaded,
        tokenizer=tok,
        images_root=tmp_path,
        transform=transform,
        max_caption_len=20,
        mode="rgb",
    )
    loader_rgb = DataLoader(ds_rgb, batch_size=4, collate_fn=caption_collate_fn)
    batch = next(iter(loader_rgb))
    assert batch["images"].shape == (4, 3, 64, 64)
    assert batch["input_ids"].shape[0] == 4
    assert batch["target_ids"].shape == batch["input_ids"].shape
    assert (batch["input_ids"][:, 0] == BOS_ID).all()
    # Each target row should contain EOS_ID before padding
    for row in batch["target_ids"]:
        assert EOS_ID in row.tolist()
    assert batch["full_caption_ids"].dtype == torch.long
    assert (batch["attention_mask"] == (batch["input_ids"] != PAD_ID)).all()

    # Cached feature mode
    import json

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    grid = torch.randn(len(reloaded), 16, 32)
    glob = torch.randn(len(reloaded), 32)
    save_file({"grid_features": grid, "global_feature": glob}, str(cache_dir / "features.safetensors"))
    manifest = {
        "num_images": len(reloaded),
        "spatial_hw": [4, 4],
        "d_model": 32,
        "image_id_to_idx": {s.image_id: i for i, s in enumerate(reloaded)},
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    ds_cached = ViCaptionDataset(
        samples=reloaded,
        tokenizer=tok,
        images_root=tmp_path,
        mode="cached_features",
        feature_cache_dir=cache_dir,
    )
    loader_cached = DataLoader(ds_cached, batch_size=4, collate_fn=caption_collate_fn)
    cbatch = next(iter(loader_cached))
    assert cbatch["grid_features"].shape == (4, 16, 32)
    assert cbatch["global_feature"].shape == (4, 32)
    assert cbatch["spatial_hw"] == (4, 4)


def test_parse_hf_rows_uit_viic_and_ktvic_schemas(tmp_path: Path) -> None:
    import json as _json

    from PIL import Image

    from vicaption.data.adapters import parse_hf_rows_to_canonical

    img1 = Image.new("RGB", (64, 64), color=(30, 120, 60))
    img2 = Image.new("RGB", (64, 64), color=(200, 180, 90))

    # Schema 1: ai-enthusiasm-community/KTVIC & UIT-ViIC style
    ktvic_rows = [
        {
            "image_uid": "000001",
            "image": img1,
            "caption_vi": [
                "Một cầu thủ đang chơi bóng đá trên sân cỏ.",
                "Người đàn ông đang đá bóng ngoài sân.",
            ],
            "segment_caption_vi": [
                "Một cầu_thủ đang chơi bóng_đá trên sân_cỏ .",
                "Người đàn_ông đang đá bóng ngoài sân .",
            ],
        }
    ]
    out1 = parse_hf_rows_to_canonical(
        ktvic_rows,
        output_dir=tmp_path / "ktvic_out",
        dataset_name="ktvic",
        domain="general",
        split_name="train",
    )
    assert len(out1) == 1
    assert len(out1[0].captions) == 2
    assert "cầu_thủ" in out1[0].captions_segmented[0]
    assert (tmp_path / "ktvic_out" / out1[0].image_path).exists()

    # Schema 2: Multi-row conversations JSON string grouped by image id
    conv_rows = [
        {
            "id": "000123_uit",
            "image": img2,
            "conversations": _json.dumps(
                [
                    {"from": "human", "value": "Ảnh này có gì?\n<image>"},
                    {"from": "gpt", "value": "Người đàn ông đang đánh tennis."},
                ],
                ensure_ascii=False,
            ),
        },
        {
            "id": "000123_uit",
            "image": img2,
            "conversations": _json.dumps(
                [
                    {"from": "human", "value": "Mô tả bức ảnh.\n<image>"},
                    {"from": "gpt", "value": "Một vận động viên vung vợt trên sân."},
                ],
                ensure_ascii=False,
            ),
        },
    ]
    out2 = parse_hf_rows_to_canonical(
        conv_rows,
        output_dir=tmp_path / "conv_out",
        dataset_name="uit_viic",
        domain="sports",
        split_name="train",
    )
    assert len(out2) == 1
    assert len(out2[0].captions) == 2
    assert (tmp_path / "conv_out" / out2[0].image_path).exists()


def test_prepare_data_missing_annotations_helpful_error(tmp_path: Path) -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/prepare_data.py",
            "--annotations",
            str(tmp_path / "missing_annotations.json"),
            "--images_dir",
            str(tmp_path / "missing_images"),
            "--dataset_name",
            "uit_viic",
            "--output_dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 1
    combined = proc.stdout + proc.stderr
    assert "--preset uit_viic" in combined
    assert "Traceback" not in combined


def test_hf_cross_split_same_image_uid_no_collision(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image, ImageDraw

    from vicaption.data.adapters import parse_hf_rows_to_canonical

    img_train = Image.new("RGB", (64, 64), color=(220, 30, 30))
    ImageDraw.Draw(img_train).rectangle([4, 4, 30, 60], fill=(255, 255, 255))
    img_val = Image.new("RGB", (64, 64), color=(30, 60, 220))
    ImageDraw.Draw(img_val).ellipse([20, 4, 60, 44], fill=(255, 230, 40))
    out_dir = tmp_path / "uit_split_fix"

    train_s = parse_hf_rows_to_canonical(
        [{"image_uid": "000000000001", "image": img_train, "caption_vi": ["cầu thủ áo đỏ trên sân cỏ"]}],
        output_dir=out_dir,
        dataset_name="uit_viic",
        domain="sports",
        split_name="train",
    )
    val_s = parse_hf_rows_to_canonical(
        [{"image_uid": "000000000001", "image": img_val, "caption_vi": ["mặt biển màu xanh dương"]}],
        output_dir=out_dir,
        dataset_name="uit_viic",
        domain="sports",
        split_name="validation",
    )
    assert len(train_s) == 1 and len(val_s) == 1
    assert train_s[0].image_id != val_s[0].image_id
    assert train_s[0].image_path != val_s[0].image_path

    p_train = out_dir / train_s[0].image_path
    p_val = out_dir / val_s[0].image_path
    assert p_train.exists() and p_val.exists()
    with Image.open(p_train) as a, Image.open(p_val) as b:
        assert not np.allclose(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32))

    ok, report = verify_zero_leakage({"train": train_s, "val": val_s, "test": []}, images_root=out_dir)
    assert ok, f"Unexpected leakage/collision: {report}"
    assert report["duplicate_image_ids"] == 0
    assert report["duplicate_image_paths"] == 0
