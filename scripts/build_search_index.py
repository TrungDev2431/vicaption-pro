"""CLI to build a Leakage-Free Hybrid Search Index (Contrastive SigLIP-2 + BM25 RRF) and evaluate Recall@K."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from safetensors.torch import load_file

from vicaption.contracts.types import CanonicalSample
from vicaption.data.adapters import load_canonical_jsonl
from vicaption.data.tokenizer import load_tokenizer
from vicaption.data.transforms import build_image_transforms
from vicaption.models.captioner import ViCaptioner, load_state_dict_tied_strict
from vicaption.models.encoders import build_encoder
from vicaption.models.lstm_attention import LSTMAttentionDecoder
from vicaption.models.transformer_decoder import ModernTransformerDecoder
from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
from vicaption.retrieval.indexer import HybridSearchIndex
from vicaption.retrieval.searcher import HybridImageSearcher
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import get_device

logger = get_logger("build_search_index")


def _resolve_tokenizer_for_ckpt(
    ckpt_dir: Path,
    data_dir: Path,
    tok_type: str,
    expected_vocab_size: int,
    tokenizers_dir: Path | None = None,
):
    """Resolve Word/BPE tokenizer whose vocab_size matches the captioner checkpoint."""
    rel_name = "word_vocab.json" if tok_type == "word" else "bpe_tokenizer"
    candidates: list[Path] = []
    if tokenizers_dir is not None:
        candidates.append(tokenizers_dir)
    candidates.extend(
        [
            ckpt_dir / "tokenizers",
            ckpt_dir.parent / "tokenizers",
            ckpt_dir.parent.parent / "tokenizers",
            data_dir / "tokenizers",
        ]
    )
    fallback = None
    seen: set[Path] = set()
    for base in candidates:
        p = base / rel_name
        if p in seen or not p.exists():
            continue
        seen.add(p)
        try:
            tok = load_tokenizer(p)
            if tok.vocab_size == expected_vocab_size:
                return tok
            if fallback is None:
                fallback = tok
        except Exception:
            continue
    if fallback is not None:
        return fallback
    return load_tokenizer(data_dir / "tokenizers" / "word_vocab.json")


def _generate_index_captions_from_ckpt(
    ckpt_dir: Path,
    samples: list[CanonicalSample],
    data_dir: Path,
    device: torch.device,
    batch_size: int = 64,
    beam_size: int = 2,
    max_len: int = 28,
    tokenizers_dir: Path | None = None,
) -> dict[str, str]:
    """Generate clean Vietnamese captions for all indexed images using a trained captioner (zero GT leakage)."""
    meta = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    model_cfg = meta["model"]
    data_cfg = meta.get("data", {})
    tok_type = str(data_cfg.get("tokenizer_type", "word")).lower()
    vocab_size = int(meta["vocab_size"])
    tokenizer = _resolve_tokenizer_for_ckpt(
        ckpt_dir=ckpt_dir,
        data_dir=data_dir,
        tok_type=tok_type,
        expected_vocab_size=vocab_size,
        tokenizers_dir=tokenizers_dir,
    )

    enc_cfg = dict(model_cfg["encoder"])
    enc_arch_meta = meta.get("encoder_arch_meta") or {}
    for k, v in enc_arch_meta.items():
        if k in {"backbone", "use_tiny_offline", "vision_config_dict", "d_model"}:
            enc_cfg[k] = v
    enc_cfg["pretrained"] = False
    img_size = int(data_cfg.get("image_size", 224))
    encoder = build_encoder(enc_cfg, image_size=img_size)

    dec_cfg = model_cfg["decoder"]
    if dec_cfg.get("type") == "lstm_attention":
        decoder = LSTMAttentionDecoder(
            vocab_size=vocab_size,
            d_enc=encoder.d_model,
            d_embed=int(dec_cfg.get("d_embed", 256)),
            d_hidden=int(dec_cfg.get("d_hidden", 512)),
            d_attn=int(dec_cfg.get("d_attn", 256)),
            dropout=0.0,
            use_visual_sentinel=bool(dec_cfg.get("use_visual_sentinel", True)),
        )
    else:
        decoder = ModernTransformerDecoder(
            vocab_size=vocab_size,
            d_model=int(dec_cfg.get("d_model", encoder.d_model)),
            nhead=int(dec_cfg.get("nhead", 8)),
            num_layers=int(dec_cfg.get("num_layers", 4)),
            d_ff=int(dec_cfg.get("d_ff", 768)),
            dropout=0.0,
            max_len=int(dec_cfg.get("max_len", 64)),
            arch_variant=str(dec_cfg.get("arch_variant", "modern")),
            weight_tying=bool(dec_cfg.get("weight_tying", True)),
        )

    captioner = ViCaptioner(encoder, decoder, tokenizer, model_id=ckpt_dir.name).to(device)
    load_state_dict_tied_strict(captioner, load_file(str(ckpt_dir / "best.safetensors")))
    captioner.eval()

    norm = "clip" if enc_cfg.get("type") == "siglip_clip" else "imagenet"
    tf = build_image_transforms(image_size=img_size, is_train=False, norm=norm)

    gen_map: dict[str, str] = {}
    bsz = max(1, int(batch_size))
    for start in range(0, len(samples), bsz):
        chunk = samples[start : start + bsz]
        imgs = []
        for s in chunk:
            with Image.open(data_dir / s.image_path) as im:
                imgs.append(tf(im.convert("RGB")))
        x = torch.stack(imgs, dim=0).to(device)
        preds = captioner.generate(
            x,
            strategy="beam" if beam_size > 1 else "greedy",
            beam_size=beam_size,
            max_len=max_len,
            return_heatmaps=False,
        )
        for s, pred in zip(chunk, preds, strict=True):
            gen_map[s.image_id] = pred.caption.strip() or "ảnh"
    logger.info("Generated %d leakage-free index captions using %s", len(gen_map), ckpt_dir.name)
    return gen_map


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
    parser.add_argument("--contrastive_checkpoint", type=str, default=None, help="Fine-tuned SigLIP-2 contrastive delta directory.")
    parser.add_argument("--caption_checkpoint", type=str, default=None, help="Trained captioner checkpoint dir to generate leakage-free BM25 captions.")
    parser.add_argument("--tokenizers_dir", type=str, default=None, help="Optional tokenizers dir matching caption_checkpoint.")
    parser.add_argument("--generated_captions_json", type=str, default=None, help="Optional JSON mapping image_id -> generated caption.")
    parser.add_argument("--caption_batch_size", type=int, default=64)
    parser.add_argument("--caption_beam_size", type=int, default=2)
    parser.add_argument("--leakage_free", action="store_true", help="Enforce BM25 indexing strictly from model-generated captions (zero GT leakage).")
    parser.add_argument("--tune_rrf_on_val", action="store_true", help="Tune Hybrid RRF weights strictly on val split before test evaluation.")
    parser.add_argument("--use_qdrant", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)

    all_samples: list[CanonicalSample] = []
    val_samples: list[CanonicalSample] = []
    test_samples: list[CanonicalSample] = []
    for split in ("train", "val", "test"):
        p = data_dir / f"{split}.jsonl"
        if p.exists():
            loaded = load_canonical_jsonl(p)
            all_samples.extend(loaded)
            if split == "val":
                val_samples = loaded
            elif split == "test":
                test_samples = loaded
    if not all_samples:
        raise FileNotFoundError(f"No jsonl splits found under {data_dir}")

    generated_captions: dict[str, str] | None = None
    if args.generated_captions_json:
        raw = json.loads(Path(args.generated_captions_json).read_text(encoding="utf-8"))
        generated_captions = dict(raw.get("predictions", raw))
    elif args.caption_checkpoint:
        ckpt_p = Path(args.caption_checkpoint)
        if (ckpt_p / "best.safetensors").exists():
            generated_captions = _generate_index_captions_from_ckpt(
                ckpt_dir=ckpt_p,
                samples=all_samples,
                data_dir=data_dir,
                device=device,
                batch_size=args.caption_batch_size,
                beam_size=args.caption_beam_size,
                tokenizers_dir=Path(args.tokenizers_dir) if args.tokenizers_dir else None,
            )

    bm25_mode = "generated_only" if (args.leakage_free or generated_captions is not None) else "all_captions"
    embedder = MultilingualVisualTextEmbedder(
        backend=args.backend,  # type: ignore[arg-type]
        model_name=args.model_name,
        checkpoint_dir=args.contrastive_checkpoint,
        device=str(device),
    )
    index = HybridSearchIndex.build_from_samples(
        samples=all_samples,
        images_root=data_dir,
        embedder=embedder,
        generated_captions=generated_captions,
        save_qdrant=args.use_qdrant,
        qdrant_dir=out_dir / "qdrant",
        bm25_source=bm25_mode,  # type: ignore[arg-type]
    )

    searcher = HybridImageSearcher(index=index, embedder=embedder)
    tuned_rrf: dict[str, float | int] | None = None
    if args.tune_rrf_on_val and val_samples:
        val_ids = {s.image_id for s in val_samples}
        tuned_rrf = searcher.tune_rrf_weights(val_samples, allowed_image_ids=val_ids)
        logger.info("Tuned RRF on Val (%d images): %s", len(val_samples), tuned_rrf)

    index.save(out_dir)
    logger.info(
        "Built hybrid index with %d images at %s (backend=%s, leakage_free=%s, bm25_source=%s)",
        len(index),
        out_dir,
        args.backend,
        index.leakage_free,
        index.bm25_source,
    )

    if args.evaluate:
        eval_set = test_samples if test_samples else all_samples[: min(16, len(all_samples))]
        test_ids = {s.image_id for s in eval_set}
        test_gallery_metrics = searcher.evaluate_retrieval(eval_set, allowed_image_ids=test_ids)
        full_gallery_metrics = searcher.evaluate_retrieval(eval_set)

        eval_payload: dict[str, Any] = {
            **full_gallery_metrics,
            "protocol": {
                "leakage_free": index.leakage_free,
                "bm25_source": index.bm25_source,
                "test_gt_in_bm25": not index.leakage_free,
                "backend": args.backend,
                "model_name": args.model_name,
                "contrastive_checkpoint": args.contrastive_checkpoint,
                "caption_checkpoint": args.caption_checkpoint,
                "recommended_rrf": index.recommended_rrf,
                "num_total_gallery": len(index),
                "num_test_queries": len(eval_set),
            },
            "test_gallery": test_gallery_metrics,
            "full_gallery": full_gallery_metrics,
        }
        with (out_dir / "retrieval_eval.json").open("w", encoding="utf-8") as f:
            json.dump(eval_payload, f, ensure_ascii=False, indent=2)
        for scope, block in (("test_gallery", test_gallery_metrics), ("full_gallery", full_gallery_metrics)):
            for mode, vals in block.items():
                logger.info("Retrieval [%s | %s]: %s", scope, mode, vals)


if __name__ == "__main__":
    main()
