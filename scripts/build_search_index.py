"""CLI to build Hybrid Search Index (Dense + Vietnamese BM25 RRF) and measure Recall@K."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vicaption.data.adapters import load_canonical_jsonl
from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
from vicaption.retrieval.indexer import HybridSearchIndex
from vicaption.retrieval.searcher import HybridImageSearcher
from vicaption.utils.logging_utils import get_logger

logger = get_logger("build_search_index")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ViCaption-Pro hybrid search index.")
    parser.add_argument("--data_dir", type=str, default="data/demo_canonical")
    parser.add_argument("--output_dir", type=str, default="data/demo_search_index")
    parser.add_argument(
        "--backend",
        type=str,
        default="lightweight_local",
        choices=["lightweight_local", "siglip", "open_clip"],
    )
    parser.add_argument("--model_name", type=str, default="google/siglip2-base-patch16-224")
    parser.add_argument("--use_qdrant", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)

    all_samples = []
    test_samples = []
    for split in ("train", "val", "test"):
        p = data_dir / f"{split}.jsonl"
        if p.exists():
            loaded = load_canonical_jsonl(p)
            all_samples.extend(loaded)
            if split == "test":
                test_samples = loaded
    if not all_samples:
        raise FileNotFoundError(f"No jsonl splits found under {data_dir}")

    embedder = MultilingualVisualTextEmbedder(backend=args.backend, model_name=args.model_name)
    index = HybridSearchIndex.build_from_samples(
        samples=all_samples,
        images_root=data_dir,
        embedder=embedder,
        save_qdrant=args.use_qdrant,
        qdrant_dir=out_dir / "qdrant",
    )
    index.save(out_dir)
    logger.info("Built hybrid index with %d images at %s (backend=%s)", len(index), out_dir, args.backend)

    if args.evaluate:
        eval_set = test_samples if test_samples else all_samples[: min(16, len(all_samples))]
        searcher = HybridImageSearcher(index=index, embedder=embedder)
        metrics = searcher.evaluate_retrieval(eval_set)
        with (out_dir / "retrieval_eval.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        for mode, vals in metrics.items():
            logger.info("Retrieval [%s]: %s", mode, vals)


if __name__ == "__main__":
    main()
