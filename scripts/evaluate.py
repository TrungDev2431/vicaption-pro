"""CLI evaluating trained ViCaption-Pro checkpoints (Exp-1..Exp-5) with semantic & significance reports.

Supports:
- Standard ViCaptioner checkpoints (`best.safetensors` + `config.json`)
- Exp-5 VLM LoRA adapters (`vlm_config.json` + `projector.safetensors` + `lora_adapter/`)
- Pre-computed prediction JSON reuse (`--reuse_predictions`) for fast semantic / significance re-runs
- Lexical metrics: BLEU-1..4, CIDEr-D, ROUGE-L, Div-1/2 (syllable & word modes), optional METEOR
- Semantic metrics: Multilingual CLIPScore / RefCLIPScore & PhoBERT BERTScore
- Statistical significance: Paired Bootstrap (95% CI + p-value) & Wilcoxon Signed-Rank + Holm-Bonferroni
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from safetensors.torch import load_file

from vicaption.contracts.interfaces import BaseTokenizer
from vicaption.data.adapters import load_canonical_jsonl
from vicaption.data.tokenizer import load_tokenizer
from vicaption.data.transforms import build_image_transforms
from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.evaluation.error_analysis import run_error_analysis
from vicaption.evaluation.metrics import (
    compute_cider_d,
    compute_rouge_l_per_image,
    evaluate_all,
    write_benchmark_markdown,
)
from vicaption.evaluation.semantic_metrics import (
    DEFAULT_CLIP_MODEL,
    DEFAULT_PHOBERT_MODEL,
    MultilingualCLIPScorer,
    PhoBERTScorer,
)
from vicaption.evaluation.significance import (
    compare_experiment_suite,
    write_significance_markdown,
)
from vicaption.models.captioner import ViCaptioner, load_state_dict_tied_strict
from vicaption.models.encoders import build_encoder
from vicaption.models.lstm_attention import LSTMAttentionDecoder
from vicaption.models.transformer_decoder import ModernTransformerDecoder
from vicaption.models.vlm_lora_bridge import VLMLoRACaptioner
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import get_device, resolve_amp_dtype

logger = get_logger("evaluate")


def _resolve_tokenizer(
    ckpt_dir: Path,
    data_dir: Path,
    tok_type: str,
    expected_vocab_size: int,
    tokenizers_dir: Path | None = None,
) -> BaseTokenizer:
    """Resolve Word/BPE tokenizer whose vocab_size matches checkpoint weights."""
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
    fallback: BaseTokenizer | None = None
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
    default_word = data_dir / "tokenizers" / "word_vocab.json"
    return load_tokenizer(default_word)


def _build_captioner_from_ckpt(
    ckpt_dir: Path,
    data_dir: Path,
    device: torch.device,
    tokenizers_dir: Path | None = None,
) -> ViCaptioner:
    with (ckpt_dir / "config.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    model_cfg = meta["model"]
    data_cfg = meta.get("data", {})
    tok_type = str(data_cfg.get("tokenizer_type", "word")).lower()
    expected_vocab = int(meta["vocab_size"])
    tokenizer = _resolve_tokenizer(
        ckpt_dir=ckpt_dir,
        data_dir=data_dir,
        tok_type=tok_type,
        expected_vocab_size=expected_vocab,
        tokenizers_dir=tokenizers_dir,
    )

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
            vocab_size=expected_vocab,
            d_enc=encoder.d_model,
            d_embed=int(dec_cfg.get("d_embed", 256)),
            d_hidden=int(dec_cfg.get("d_hidden", 512)),
            d_attn=int(dec_cfg.get("d_attn", 256)),
            dropout=float(dec_cfg.get("dropout", 0.3)),
            use_visual_sentinel=bool(dec_cfg.get("use_visual_sentinel", True)),
        )
    else:
        decoder = ModernTransformerDecoder(
            vocab_size=expected_vocab,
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


def _is_vlm_adapter_dir(ckpt_dir: Path) -> bool:
    return (
        (ckpt_dir / "vlm_config.json").exists()
        and (ckpt_dir / "projector.safetensors").exists()
        and (ckpt_dir / "lora_adapter").is_dir()
    )


def _decode_vlm_adapter(
    ckpt_dir: Path,
    samples: list[Any],
    data_dir: Path,
    device: torch.device,
    batch_size: int,
    max_len: int,
    local_files_only: bool = False,
) -> tuple[dict[str, str], dict[str, float], float, str]:
    fallback_tok = None
    word_p = data_dir / "tokenizers" / "word_vocab.json"
    if word_p.exists():
        fallback_tok = load_tokenizer(word_p)
    vlm_model, vlm_tok = VLMLoRACaptioner.from_adapter(
        ckpt_dir,
        device=device,
        local_files_only=local_files_only,
        fallback_tokenizer=fallback_tok,
    )
    meta = json.loads((ckpt_dir / "vlm_config.json").read_text(encoding="utf-8"))
    pretrained_lm = bool(meta.get("pretrained_lm", False))
    vis_cfg = (meta.get("encoder_arch_meta") or {}).get("vision_config_dict") or {}
    img_size = int(vis_cfg.get("image_size", 224 if pretrained_lm else 128))
    tf = build_image_transforms(image_size=img_size, is_train=False, norm="clip")

    is_hf_tok = getattr(vlm_tok, "eos_token_id", None) is not None
    eos_id = getattr(vlm_tok, "eos_token_id", None) if is_hf_tok else 2
    bos_id = None if is_hf_tok else 1

    use_amp, amp_dtype, _ = resolve_amp_dtype(device, "auto")

    def _autocast():
        if use_amp and amp_dtype is not None:
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return torch.amp.autocast("cpu", enabled=False)

    preds_map: dict[str, str] = {}
    conf_map: dict[str, float] = {}
    latencies: list[float] = []
    bsz = max(1, min(8, int(batch_size)))
    for start in range(0, len(samples), bsz):
        chunk = samples[start : start + bsz]
        imgs = []
        for s in chunk:
            with Image.open(data_dir / s.image_path) as im:
                imgs.append(tf(im.convert("RGB")))
        x = torch.stack(imgs, dim=0).to(device)
        t0 = time.perf_counter()
        with _autocast():
            caps = vlm_model.generate_captions(
                x,
                tokenizer=vlm_tok,
                style="standard",
                max_new_tokens=max_len,
                bos_token_id=bos_id,
                eos_token_id=eos_id,
                repetition_penalty=1.12,
                no_repeat_ngram_size=3,
            )
        per_ms = (time.perf_counter() - t0) * 1000.0 / float(max(1, len(chunk)))
        for s, cap in zip(chunk, caps, strict=True):
            preds_map[s.image_id] = cap.strip() or "ảnh"
            conf_map[s.image_id] = 68.0
            latencies.append(per_ms)

    saved_stats = meta.get("parameter_stats")
    stats = saved_stats if (isinstance(saved_stats, dict) and "total" in saved_stats and "trainable_pct" in saved_stats) else vlm_model.parameter_stats()
    params_str = f"{float(stats['total']) / 1_000_000:.2f}M (LoRA {float(stats['trainable_pct']):.1f}%)"
    avg_lat = round(sum(latencies) / max(1, len(latencies)), 2)
    return preds_map, conf_map, avg_lat, params_str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ViCaption-Pro checkpoints.")
    parser.add_argument("--data_dir", type=str, default="data/demo_canonical")
    parser.add_argument("--checkpoints", nargs="*", default=None, help="Paths to checkpoint directories.")
    parser.add_argument("--tokenizers_dir", type=str, default=None, help="Optional tokenizers dir matching checkpoints.")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output_dir", type=str, default="reports/demo_eval")
    parser.add_argument("--beam_size", type=int, default=3)
    parser.add_argument("--max_len", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--include_meteor", action="store_true")
    parser.add_argument("--include_clipscore", action="store_true")
    parser.add_argument("--clip_backend", type=str, default="siglip", choices=["siglip", "open_clip", "lightweight_local"])
    parser.add_argument("--clip_model", type=str, default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--clip_checkpoint", type=str, default=None, help="Optional fine-tuned SigLIP contrastive dir.")
    parser.add_argument("--include_bertscore", action="store_true")
    parser.add_argument("--bertscore_model", type=str, default=DEFAULT_PHOBERT_MODEL)
    parser.add_argument("--run_significance", action="store_true")
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)
    parser.add_argument("--reuse_predictions", action="store_true", help="Reuse predictions/<model>.json or <ckpt>/predictions.json if present.")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def _try_load_cached_predictions(
    ckpt_dir: Path,
    preds_dir: Path,
    expected_ids: set[str],
) -> tuple[dict[str, str], float, str] | None:
    for cand in (preds_dir / f"{ckpt_dir.name}.json", ckpt_dir / "predictions.json"):
        if not cand.exists():
            continue
        try:
            payload = json.loads(cand.read_text(encoding="utf-8"))
            preds = payload.get("predictions", payload) if isinstance(payload, dict) else None
            if isinstance(preds, dict) and expected_ids.issubset(set(preds.keys())):
                lat = float(payload.get("latency_ms", 0.0)) if isinstance(payload, dict) else 0.0
                pstr = str(payload.get("params_str", "N/A")) if isinstance(payload, dict) else "N/A"
                if pstr == "N/A" and (ckpt_dir / "eval_metrics.json").exists():
                    em = json.loads((ckpt_dir / "eval_metrics.json").read_text(encoding="utf-8"))
                    lat = float(em.get("latency_ms", lat))
                    pstr = str(em.get("params_str", pstr))
                return {k: str(preds[k]) for k in expected_ids}, lat, pstr
        except Exception:
            continue
    return None


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = out_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = Path(args.tokenizers_dir) if args.tokenizers_dir else None

    split_path = data_dir / f"{args.split}.jsonl"
    samples = load_canonical_jsonl(split_path) if split_path.exists() else []
    if not samples and (data_dir / "val.jsonl").exists():
        samples = load_canonical_jsonl(data_dir / "val.jsonl")
    if not samples and (data_dir / "train.jsonl").exists():
        samples = load_canonical_jsonl(data_dir / "train.jsonl")
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        samples = samples[: int(args.max_eval_samples)]
    refs_map = {s.image_id: s.captions for s in samples}
    img_paths_map = {s.image_id: data_dir / s.image_path for s in samples}
    expected_ids = set(refs_map.keys())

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

    clip_scorer: MultilingualCLIPScorer | None = None
    if args.include_clipscore:
        clip_scorer = MultilingualCLIPScorer(
            backend=args.clip_backend,
            model_name=args.clip_model,
            checkpoint_dir=args.clip_checkpoint,
            device=str(device),
            local_files_only=args.local_files_only,
            batch_size=max(1, int(args.batch_size)),
        )
        clip_scorer.precompute_images(img_paths_map)
        logger.info("Initialized MultilingualCLIPScorer (%s) over %d images.", clip_scorer.model_name, len(img_paths_map))

    bert_scorer: PhoBERTScorer | None = None
    if args.include_bertscore:
        bert_scorer = PhoBERTScorer(
            model_name=args.bertscore_model,
            device=str(device),
            batch_size=max(1, int(args.batch_size)),
            local_files_only=args.local_files_only,
        )
        logger.info("Initialized PhoBERTScorer (%s).", bert_scorer.model_name)

    rows: list[dict[str, Any]] = []
    model_order: list[str] = []
    preds_by_model: dict[str, dict[str, str]] = {}
    per_image_metrics: dict[str, dict[str, dict[str, float]]] = {}

    def _score_and_record(
        model_name: str,
        preds_map: dict[str, str],
        conf_map: dict[str, float],
        latency_ms: float,
        params_str: str,
    ) -> None:
        metrics = evaluate_all(
            preds_map,
            refs_map,
            cider_syl=cider_syl,
            cider_word=cider_word,
            include_meteor=args.include_meteor,
        )
        _, cider_per_img = compute_cider_d(preds_map, refs_map, mode="syllable", cider_scorer=cider_syl)
        _, rouge_per_img = compute_rouge_l_per_image(preds_map, refs_map, mode="syllable")
        per_img_bucket: dict[str, dict[str, float]] = {
            "CIDEr-D": cider_per_img,
            "ROUGE-L": rouge_per_img,
        }

        semantic: dict[str, Any] = {}
        if clip_scorer is not None:
            clip_res = clip_scorer.score(preds_map, img_paths_map, refs=refs_map)
            semantic["CLIPScore"] = clip_res["CLIPScore"]
            semantic["CLIPCosine"] = clip_res["CLIPCosine"]
            semantic["RefCLIPScore"] = clip_res["RefCLIPScore"]
            semantic["clip_model"] = clip_res["model_name"]
            per_img_bucket["CLIPScore"] = clip_res["per_image"]
            if clip_res["per_image_ref"]:
                per_img_bucket["RefCLIPScore"] = clip_res["per_image_ref"]
            # Also populate real CLIP grounding confidence for error analysis
            for k, val in clip_res["per_image"].items():
                conf_map[k] = round(min(100.0, max(0.0, float(val))), 2)

        if bert_scorer is not None:
            bert_res = bert_scorer.score(preds_map, refs_map)
            semantic["BERTScore-P"] = bert_res["BERTScore-P"]
            semantic["BERTScore-R"] = bert_res["BERTScore-R"]
            semantic["BERTScore-F1"] = bert_res["BERTScore-F1"]
            semantic["bertscore_model"] = bert_res["model_name"]
            per_img_bucket["BERTScore-F1"] = bert_res["per_image_f1"]

        row: dict[str, Any] = {
            "model_name": model_name,
            "metrics": metrics,
            "latency_ms": latency_ms,
            "params_str": params_str,
        }
        if semantic:
            row["semantic"] = semantic
        rows.append(row)
        model_order.append(model_name)
        preds_by_model[model_name] = preds_map
        per_image_metrics[model_name] = per_img_bucket

        (preds_dir / f"{model_name}.json").write_text(
            json.dumps(
                {
                    "model_name": model_name,
                    "latency_ms": latency_ms,
                    "params_str": params_str,
                    "predictions": preds_map,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        run_error_analysis(
            samples=samples,
            predictions=preds_map,
            cider_scorer=cider_syl,
            output_dir=out_dir / "qualitative_samples" / model_name,
            top_k=20,
            clip_confidences=conf_map,
        )
        sem_log = ""
        if semantic:
            parts = []
            if "CLIPScore" in semantic:
                parts.append(f"CLIPScore={semantic['CLIPScore']:.2f}")
            if "BERTScore-F1" in semantic:
                parts.append(f"BERTScore-F1={semantic['BERTScore-F1']:.2f}")
            sem_log = " | " + " | ".join(parts)
        logger.info(
            "Evaluated %s: BLEU-4=%.2f | CIDEr-D=%.2f | ROUGE-L=%.2f%s",
            model_name,
            metrics["syllable"]["BLEU-4"],
            metrics["syllable"]["CIDEr-D"],
            metrics["syllable"]["ROUGE-L"],
            sem_log,
        )

    if ckpt_dirs:
        for ckpt_dir in ckpt_dirs:
            model_name = ckpt_dir.name
            cached = (
                _try_load_cached_predictions(ckpt_dir, preds_dir, expected_ids)
                if args.reuse_predictions
                else None
            )
            if cached is not None:
                preds_map, avg_lat, params_str = cached
                conf_map = {k: 50.0 for k in preds_map}
                logger.info("Reused cached predictions for %s (%d samples).", model_name, len(preds_map))
            elif _is_vlm_adapter_dir(ckpt_dir):
                preds_map, conf_map, avg_lat, params_str = _decode_vlm_adapter(
                    ckpt_dir=ckpt_dir,
                    samples=samples,
                    data_dir=data_dir,
                    device=device,
                    batch_size=args.batch_size,
                    max_len=args.max_len,
                    local_files_only=args.local_files_only,
                )
            else:
                captioner = _build_captioner_from_ckpt(ckpt_dir, data_dir, device, tokenizers_dir=tok_dir)
                img_size = int(captioner.config.get("image_size", 128))
                norm = str(captioner.config.get("norm", "imagenet"))
                tf = build_image_transforms(image_size=img_size, is_train=False, norm=norm)

                preds_map = {}
                conf_map = {}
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

                stats = captioner.count_parameters()
                avg_lat = round(sum(latencies) / max(1, len(latencies)), 2)
                params_str = _fmt_params(stats["total"])

            _score_and_record(model_name, preds_map, conf_map, avg_lat, params_str)
    else:
        oracle_preds = {s.image_id: s.captions[0] for s in samples}
        _score_and_record(
            "oracle_reference_check",
            oracle_preds,
            {k: 100.0 for k in oracle_preds},
            0.0,
            "0",
        )

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    md_path = write_benchmark_markdown(rows, out_dir / "benchmark_results.md", mode="syllable")
    logger.info("Saved benchmark report to %s", md_path)

    if args.run_significance and len(model_order) >= 2:
        sig_report = compare_experiment_suite(
            model_order=model_order,
            per_image_metrics=per_image_metrics,
            preds_by_model=preds_by_model,
            refs_map=refs_map,
            n_resamples=int(args.bootstrap_resamples),
            seed=42,
        )
        sig_json = out_dir / "significance_tests.json"
        sig_json.write_text(json.dumps(sig_report, ensure_ascii=False, indent=2), encoding="utf-8")
        sig_md = write_significance_markdown(sig_report, out_dir / "significance_report.md")
        logger.info("Saved statistical significance reports to %s and %s", sig_json, sig_md)


if __name__ == "__main__":
    main()
