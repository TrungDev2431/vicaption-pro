"""CLI evaluating trained ViCaption-Pro checkpoints and generating benchmark reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from safetensors.torch import load_file

from vicaption.data.adapters import load_canonical_jsonl
from vicaption.data.tokenizer import load_tokenizer
from vicaption.data.transforms import build_image_transforms
from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.evaluation.error_analysis import run_error_analysis
from vicaption.evaluation.metrics import evaluate_all, write_benchmark_markdown
from vicaption.models.captioner import ViCaptioner, load_state_dict_tied_strict
from vicaption.models.encoders import build_encoder
from vicaption.models.lstm_attention import LSTMAttentionDecoder
from vicaption.models.transformer_decoder import ModernTransformerDecoder
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import get_device

logger = get_logger("evaluate")


def _build_captioner_from_ckpt(ckpt_dir: Path, data_dir: Path, device: torch.device) -> ViCaptioner:
    with (ckpt_dir / "config.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    model_cfg = meta["model"]
    data_cfg = meta.get("data", {})
    tok_type = str(data_cfg.get("tokenizer_type", "word")).lower()
    tok_path = (
        data_dir / "tokenizers" / "word_vocab.json"
        if tok_type == "word"
        else data_dir / "tokenizers" / "bpe_tokenizer"
    )
    if not tok_path.exists():
        tok_path = data_dir / "tokenizers" / "word_vocab.json"
    tokenizer = load_tokenizer(tok_path)

    enc_cfg = dict(model_cfg["encoder"])
    enc_arch_meta = meta.get("encoder_arch_meta") or {}
    if enc_arch_meta:
        for k, v in enc_arch_meta.items():
            if k in {"backbone", "use_tiny_offline", "vision_config_dict", "d_model"}:
                enc_cfg[k] = v
    enc_cfg["pretrained"] = False  # weights loaded strictly from checkpoint safetensors
    encoder = build_encoder(enc_cfg, image_size=int(data_cfg.get("image_size", 128)))
    dec_cfg = model_cfg["decoder"]
    if dec_cfg.get("type") == "lstm_attention":
        decoder = LSTMAttentionDecoder(
            vocab_size=int(meta["vocab_size"]),
            d_enc=encoder.d_model,
            d_embed=int(dec_cfg.get("d_embed", 256)),
            d_hidden=int(dec_cfg.get("d_hidden", 512)),
            d_attn=int(dec_cfg.get("d_attn", 256)),
            dropout=float(dec_cfg.get("dropout", 0.3)),
            use_visual_sentinel=bool(dec_cfg.get("use_visual_sentinel", True)),
        )
    else:
        decoder = ModernTransformerDecoder(
            vocab_size=int(meta["vocab_size"]),
            d_model=int(dec_cfg.get("d_model", encoder.d_model)),
            nhead=int(dec_cfg.get("nhead", 8)),
            num_layers=int(dec_cfg.get("num_layers", 4)),
            d_ff=int(dec_cfg.get("d_ff", 768)),
            dropout=float(dec_cfg.get("dropout", 0.1)),
            max_len=int(dec_cfg.get("max_len", 64)),
            arch_variant=str(dec_cfg.get("arch_variant", "modern")),
            weight_tying=bool(dec_cfg.get("weight_tying", True)),
        )

    state = load_file(str(ckpt_dir / "best.safetensors"))
    model = ViCaptioner(
        encoder=encoder,
        decoder=decoder,
        tokenizer=tokenizer,
        model_id=ckpt_dir.name,
        config={
            "image_size": int(data_cfg.get("image_size", 128)),
            "norm": "clip" if enc_cfg.get("type") == "siglip_clip" else "imagenet",
        },
    ).to(device)
    load_state_dict_tied_strict(model, state)
    model.eval()
    return model


def _fmt_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    return f"{n / 1_000:.1f}K"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ViCaption-Pro checkpoints.")
    parser.add_argument("--data_dir", type=str, default="data/demo_canonical")
    parser.add_argument("--checkpoints", nargs="*", default=None, help="Paths to checkpoint directories.")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output_dir", type=str, default="reports/demo_eval")
    parser.add_argument("--beam_size", type=int, default=3)
    parser.add_argument("--max_len", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--include_meteor", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_path = data_dir / f"{args.split}.jsonl"
    if not split_path.exists():
        split_path = data_dir / "val.jsonl"
    samples = load_canonical_jsonl(split_path)
    refs_map = {s.image_id: s.captions for s in samples}

    syl_idf = data_dir / "cider_idf_syllable.pkl"
    word_idf = data_dir / "cider_idf_word.pkl"
    cider_syl = FastCiderD.load_idf(syl_idf) if syl_idf.exists() else FastCiderD(mode="syllable").fit_idf([s.captions for s in samples])
    cider_word = FastCiderD.load_idf(word_idf) if word_idf.exists() else FastCiderD(mode="word").fit_idf([s.captions for s in samples])

    ckpt_dirs: list[Path] = []
    if args.checkpoints:
        ckpt_dirs = [Path(p) for p in args.checkpoints]
    else:
        outputs_root = Path("outputs")
        if outputs_root.exists():
            ckpt_dirs = sorted(p.parent for p in outputs_root.rglob("best.safetensors"))

    rows: list[dict[str, Any]] = []
    if ckpt_dirs:
        for ckpt_dir in ckpt_dirs:
            captioner = _build_captioner_from_ckpt(ckpt_dir, data_dir, device)
            img_size = int(captioner.config.get("image_size", 128))
            norm = str(captioner.config.get("norm", "imagenet"))
            tf = build_image_transforms(image_size=img_size, is_train=False, norm=norm)

            preds_map: dict[str, str] = {}
            conf_map: dict[str, float] = {}
            latencies: list[float] = []
            bsz = max(1, int(args.batch_size))
            for start in range(0, len(samples), bsz):
                chunk = samples[start : start + bsz]
                imgs = []
                for s in chunk:
                    with Image.open(data_dir / s.image_path) as im:
                        imgs.append(tf(im.convert("RGB")))
                x = torch.stack(imgs, dim=0).to(device)
                preds = captioner.generate(
                    x,
                    strategy="beam",
                    beam_size=args.beam_size,
                    max_len=args.max_len,
                    return_heatmaps=False,
                )
                for s, pred in zip(chunk, preds, strict=True):
                    preds_map[s.image_id] = pred.caption or "ảnh"
                    conf_map[s.image_id] = pred.clip_confidence
                    latencies.append(pred.latency_ms)

            metrics = evaluate_all(preds_map, refs_map, cider_syl=cider_syl, cider_word=cider_word, include_meteor=args.include_meteor)
            stats = captioner.count_parameters()
            rows.append(
                {
                    "model_name": captioner.model_id,
                    "metrics": metrics,
                    "latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
                    "params_str": _fmt_params(stats["total"]),
                }
            )
            run_error_analysis(
                samples=samples,
                predictions=preds_map,
                cider_scorer=cider_syl,
                output_dir=out_dir / "qualitative_samples" / captioner.model_id,
                top_k=20,
                clip_confidences=conf_map,
            )
            logger.info("Evaluated %s: BLEU-4=%.2f | CIDEr-D=%.2f", captioner.model_id, metrics["syllable"]["BLEU-4"], metrics["syllable"]["CIDEr-D"])
    else:
        # Oracle sanity demo mode when no checkpoints exist yet
        oracle_preds = {s.image_id: s.captions[0] for s in samples}
        metrics = evaluate_all(oracle_preds, refs_map, cider_syl=cider_syl, cider_word=cider_word, include_meteor=args.include_meteor)
        rows.append(
            {
                "model_name": "oracle_reference_check",
                "metrics": metrics,
                "latency_ms": 0.0,
                "params_str": "0",
            }
        )
        run_error_analysis(samples, oracle_preds, cider_syl, out_dir / "qualitative_samples" / "oracle")

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    md_path = write_benchmark_markdown(rows, out_dir / "benchmark_results.md", mode="syllable")
    logger.info("Saved benchmark report to %s", md_path)


if __name__ == "__main__":
    main()
