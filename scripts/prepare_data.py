"""Prepare canonical splits, dual Vietnamese tokenizers, and CIDEr-D IDF cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vicaption.data.adapters import (
    HF_COMBINED_PRESETS,
    HF_DATASET_PRESETS,
    generate_synthetic_demo_dataset,
    load_coco_style_json,
    load_combined_hf_presets,
    load_huggingface_caption_dataset,
    save_canonical_jsonl,
)
from vicaption.data.deduplication import assign_leakage_free_splits, verify_zero_leakage
from vicaption.data.tokenizer import ViSubwordTokenizer, ViWordTokenizer
from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import set_seed

logger = get_logger("prepare_data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare ViCaption-Pro canonical dataset.")
    parser.add_argument("--synthetic_demo", action="store_true", help="Generate offline demo data.")
    parser.add_argument("--num_demo_images", type=int, default=64)
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=sorted([*HF_DATASET_PRESETS.keys(), *HF_COMBINED_PRESETS.keys()]),
        help="Auto-download a verified public Vietnamese dataset (or combined multi-domain preset) from Hugging Face Hub.",
    )
    parser.add_argument(
        "--hf_dataset",
        type=str,
        default=None,
        help="Custom Hugging Face dataset repo ID (e.g. ai-enthusiasm-community/UIT-ViIC).",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional max image count when loading from Hugging Face (uses streaming=True).",
    )
    parser.add_argument("--annotations", type=str, default=None, help="COCO-style annotations JSON.")
    parser.add_argument("--images_dir", type=str, default=None, help="Root folder containing images.")
    parser.add_argument("--dataset_name", type=str, default="uit_viic")
    parser.add_argument("--domain", type=str, default="general")
    parser.add_argument("--output_dir", type=str, default="data/demo_canonical")
    parser.add_argument("--bpe_vocab_size", type=int, default=800)
    parser.add_argument("--word_min_freq", type=int, default=1)
    parser.add_argument("--hamming_threshold", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _fail_missing_local_data(missing_path: Path, dataset_name: str) -> None:
    preset_hint = dataset_name if dataset_name in HF_DATASET_PRESETS else "uit_viic"
    logger.error("Local file/directory not found: %s", missing_path)
    print(
        f"\n[ERROR] Khong tim thay du lieu cuc bo: {missing_path}\n"
        "Ban chua tai bo du lieu goc ve may. Hay chon 1 trong 3 cach sau:\n"
        f"  1) Tai tu dong 1 lenh tu Hugging Face ({preset_hint}):\n"
        f"     .venv\\Scripts\\python.exe scripts/prepare_data.py --preset {preset_hint} "
        f"--output_dir data/canonical/{preset_hint} --bpe_vocab_size 8000\n"
        "     (Hoac them --max_samples 500 de tai nhanh tap nho thu nghiem)\n"
        "  2) Tai tu dong tap KTVIC (doi song):\n"
        "     .venv\\Scripts\\python.exe scripts/prepare_data.py --preset ktvic "
        "--output_dir data/canonical/ktvic --bpe_vocab_size 8000\n"
        "  3) Dung du lieu demo offline co san:\n"
        "     .venv\\Scripts\\python.exe scripts/prepare_data.py --synthetic_demo "
        "--output_dir data/demo_canonical\n",
        file=sys.stderr,
    )
    raise SystemExit(1)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_label = args.dataset_name
    if args.synthetic_demo:
        dataset_label = "synthetic_demo"
        logger.info("Generating synthetic Vietnamese demo dataset (%d images)...", args.num_demo_images)
        samples = generate_synthetic_demo_dataset(
            output_dir=out_dir,
            num_images=args.num_demo_images,
            image_size=160,
            seed=args.seed,
        )
        images_root = out_dir
    elif args.preset or args.hf_dataset:
        if args.preset and args.preset in HF_COMBINED_PRESETS:
            dataset_label = args.preset
            sub_presets = HF_COMBINED_PRESETS[args.preset]
            logger.info(
                "Loading combined multi-domain presets %s from Hugging Face (max_samples=%s)...",
                sub_presets,
                args.max_samples,
            )
            samples = load_combined_hf_presets(
                preset_names=sub_presets,
                output_dir=out_dir,
                max_samples=args.max_samples,
            )
            if not samples:
                raise RuntimeError(f"No valid image-caption samples loaded for preset '{args.preset}'.")
            images_root = out_dir
        else:
            if args.preset:
                preset_cfg = HF_DATASET_PRESETS[args.preset]
                repo_id = preset_cfg["repo_id"]
                dataset_label = args.preset
                domain = preset_cfg["domain"] if args.domain == "general" else args.domain
            else:
                repo_id = str(args.hf_dataset)
                dataset_label = args.dataset_name
                domain = args.domain
            logger.info(
                "Loading dataset '%s' from Hugging Face (max_samples=%s)...",
                repo_id,
                args.max_samples,
            )
            samples = load_huggingface_caption_dataset(
                repo_id=repo_id,
                output_dir=out_dir,
                dataset_name=dataset_label,
                domain=domain,
                max_samples=args.max_samples,
            )
            if not samples:
                raise RuntimeError(f"No valid image-caption samples loaded from {repo_id}.")
            images_root = out_dir
    else:
        if not args.annotations or not args.images_dir:
            raise ValueError(
                "Provide --synthetic_demo, --preset {uit_viic,ktvic}, --hf_dataset <repo>, "
                "or both --annotations and --images_dir."
            )
        ann_path = Path(args.annotations)
        images_root = Path(args.images_dir)
        if not ann_path.exists():
            _fail_missing_local_data(ann_path, args.dataset_name)
        if not images_root.exists():
            _fail_missing_local_data(images_root, args.dataset_name)
        samples = load_coco_style_json(
            annotations_path=ann_path,
            images_root=images_root,
            dataset_name=args.dataset_name,
            domain=args.domain,
        )

    splits = assign_leakage_free_splits(
        samples=samples,
        images_root=images_root,
        ratios=(0.75, 0.125, 0.125),
        hamming_threshold=args.hamming_threshold,
        seed=args.seed,
    )
    ok, leakage_report = verify_zero_leakage(splits, images_root=images_root)
    if not ok:
        raise RuntimeError(f"Data leakage detected: {leakage_report}")

    for split_name, split_samples in splits.items():
        save_canonical_jsonl(split_samples, out_dir / f"{split_name}.jsonl")
        logger.info("Saved %s split: %d images", split_name, len(split_samples))

    train_captions = [cap for s in splits["train"] for cap in s.captions]
    tok_dir = out_dir / "tokenizers"

    word_tok = ViWordTokenizer().fit(train_captions, min_freq=args.word_min_freq)
    word_tok.save(tok_dir / "word_vocab.json")
    logger.info("Saved ViWordTokenizer (vocab_size=%d)", word_tok.vocab_size)

    bpe_tok = ViSubwordTokenizer.train_bpe(
        train_captions,
        vocab_size=args.bpe_vocab_size,
        min_freq=1 if args.synthetic_demo else 2,
    )
    bpe_tok.save(tok_dir / "bpe_tokenizer")
    logger.info("Saved ViSubwordTokenizer BPE (vocab_size=%d)", bpe_tok.vocab_size)

    # Fit CIDEr-D IDF tables for both evaluation modes on TRAIN only (no test leakage!)
    train_refs = [s.captions for s in splits["train"]]
    cider_syl = FastCiderD(mode="syllable").fit_idf(train_refs)
    cider_syl.save_idf(out_dir / "cider_idf_syllable.pkl")
    cider_word = FastCiderD(mode="word").fit_idf(train_refs)
    cider_word.save_idf(out_dir / "cider_idf_word.pkl")

    domain_counts: dict[str, dict[str, int]] = {}
    for split_name, split_samples in splits.items():
        dom_c: dict[str, int] = {}
        for s in split_samples:
            dom_c[s.domain] = dom_c.get(s.domain, 0) + 1
        domain_counts[split_name] = dom_c

    summary = {
        "dataset": dataset_label,
        "counts": {k: len(v) for k, v in splits.items()},
        "domain_counts": domain_counts,
        "leakage_report": leakage_report,
        "word_vocab_size": word_tok.vocab_size,
        "bpe_vocab_size": bpe_tok.vocab_size,
        "seed": args.seed,
    }
    with (out_dir / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("Dataset preparation complete: %s", out_dir)


if __name__ == "__main__":
    main()
