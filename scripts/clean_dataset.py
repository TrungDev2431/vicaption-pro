"""CLI to clean Vietnamese tone errors and degenerate captions in a canonical dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from vicaption.data.adapters import clean_canonical_dataset
from vicaption.utils.logging_utils import get_logger

logger = get_logger("clean_dataset")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean Vietnamese misplaced tones and filter degenerate (<min_words) captions."
    )
    parser.add_argument("--data_dir", type=str, default="data/canonical/uit_viic")
    parser.add_argument("--min_words", type=int, default=3)
    parser.add_argument("--bpe_vocab_size", type=int, default=8000)
    parser.add_argument("--word_min_freq", type=int, default=1)
    parser.add_argument(
        "--skip_rebuild_artifacts",
        action="store_true",
        help="Only rewrite JSONL splits without rebuilding tokenizers and CIDEr IDF tables.",
    )
    parser.add_argument(
        "--backup_tokenizers_to",
        type=str,
        default=None,
        help="Optional directory to preserve pre-cleaning tokenizers for legacy checkpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    if args.backup_tokenizers_to:
        src_tok = data_dir / "tokenizers"
        dst_tok = Path(args.backup_tokenizers_to)
        if src_tok.exists() and not dst_tok.exists():
            dst_tok.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_tok, dst_tok)
            logger.info("Backed up existing tokenizers from %s -> %s", src_tok, dst_tok)

    report = clean_canonical_dataset(
        data_dir=data_dir,
        min_words=args.min_words,
        rebuild_artifacts=not args.skip_rebuild_artifacts,
        bpe_vocab_size=args.bpe_vocab_size,
        word_min_freq=args.word_min_freq,
    )
    logger.info(
        "Cleaned %s: images %d -> %d | captions %d -> %d | fixed_caps=%d | fixed_segs=%d | dropped_garbage=%d | dropped_empty_imgs=%d",
        data_dir,
        report["before_images"],
        report["after_images"],
        report["before_captions"],
        report["after_captions"],
        report["fixed_captions"],
        report["fixed_segmented_captions"],
        len(report["dropped_garbage_captions"]),
        len(report["dropped_empty_images"]),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
