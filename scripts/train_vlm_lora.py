"""Standalone trainer for Exp-5: SigLIP-2 + MLP/Perceiver Projector + Vietnamese LM (LoRA).

Supports grounded Multi-Style SFT across all 4 production styles (`standard`,
`accessibility`, `ecommerce_seo`, `detailed`) derived strictly from verified human
Vietnamese captions, exports complete weights (`encoder_proj.safetensors` +
`projector.safetensors` + `lora_adapter/`), and saves full test predictions +
multi-style qualitative comparisons.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from vicaption.data.adapters import load_canonical_jsonl
from vicaption.data.tokenizer import ViWordTokenizer
from vicaption.data.transforms import build_image_transforms
from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.evaluation.error_analysis import run_error_analysis
from vicaption.evaluation.metrics import evaluate_all, write_benchmark_markdown
from vicaption.models.encoders import SigLIPCLIPEncoder
from vicaption.models.vlm_lora_bridge import STYLE_PROMPTS, VLMLoRACaptioner
from vicaption.training.optim import build_warmup_cosine_scheduler
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import get_device, resolve_amp_dtype, seed_worker, set_seed

logger = get_logger("train_vlm_lora")

_SEO_FILLER_PREFIX_RE = re.compile(
    r"^(?:hình ảnh|bức ảnh|ảnh chụp|trong bức ảnh này|trong ảnh này|có một cảnh|khung cảnh)\s+(?:cho thấy|ghi lại|chụp|mô tả|về|là)?\s*",
    flags=re.IGNORECASE,
)
_SEO_LEADIN_RE = re.compile(
    r"^(?:có một vài|có một|có nhiều|đây là khung cảnh|đây là hình ảnh|đây là|ở trong bức ảnh có|trong bức ảnh có|ở trên)\s+",
    flags=re.IGNORECASE,
)
_SPATIAL_ACTION_CUES: tuple[str, ...] = (
    "trên",
    "dưới",
    "trước",
    "sau",
    "bên",
    "cạnh",
    "giữa",
    "trong",
    "ngoài",
    "đang",
    "cầm",
    "mặc",
    "đứng",
    "ngồi",
    "chạy",
    "nhìn",
    "chơi",
    "màu",
)


def _clean_sentence_end(text: str) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    return s.rstrip(". ").strip()


def _format_seo_alt_text(captions: list[str]) -> str:
    """Create crisp Vietnamese SEO alt-text from the most concise human caption (zero hallucination)."""
    ranked = sorted(
        (_clean_sentence_end(c) for c in captions if c.strip()),
        key=lambda c: (len(c.split()), len(c)),
    )
    if not ranked:
        return "ảnh minh họa"
    base = _SEO_FILLER_PREFIX_RE.sub("", ranked[0]).strip()
    if len(base.split()) < 3:
        base = ranked[0]
    stripped = _SEO_LEADIN_RE.sub("", base).strip()
    if len(stripped.split()) >= 3:
        base = stripped
    formatted = base[0].upper() + base[1:] if base else ranked[0]
    if not formatted.lower().startswith("ảnh"):
        formatted = f"Ảnh: {formatted}"
    return formatted


def _format_accessibility_caption(captions: list[str]) -> str:
    """Select spatial/action-richest human caption and format as direct visual narration."""
    clean_caps = [_clean_sentence_end(c) for c in captions if c.strip()]
    if not clean_caps:
        return "Trong ảnh là một khung cảnh."

    def _spatial_score(c: str) -> tuple[int, int]:
        toks = c.lower().split()
        hits = sum(1 for cue in _SPATIAL_ACTION_CUES if cue in toks)
        return (hits, len(toks))

    best = max(clean_caps, key=_spatial_score)
    if best.lower().startswith("trong ảnh"):
        return f"{best[0].upper() + best[1:]}."
    return f"Trong ảnh, {best}."


def _format_detailed_caption(captions: list[str]) -> str:
    """Combine two complementary human captions of the same image for rich grounded detail."""
    clean_caps = [_clean_sentence_end(c) for c in captions if c.strip()]
    if not clean_caps:
        return "mô tả chi tiết bức ảnh."
    if len(clean_caps) == 1:
        return f"{clean_caps[0]}."

    # Pick longest caption + most lexically complementary second caption (lowest Jaccard overlap)
    primary = max(clean_caps, key=lambda c: len(c.split()))
    p_set = set(primary.lower().split())

    def _novelty(c: str) -> tuple[float, int]:
        c_set = set(c.lower().split())
        if not c_set:
            return (0.0, 0)
        overlap = len(p_set & c_set) / float(max(1, len(p_set | c_set)))
        return (1.0 - overlap, len(c_set))

    others = [c for c in clean_caps if c.lower() != primary.lower()]
    if not others:
        return f"{primary}."
    secondary = max(others, key=_novelty)
    return f"{primary}; cụ thể hơn, {secondary}."


def build_multistyle_sft_pairs(
    samples: list[Any],
    images_root: Path,
    *,
    multi_style: bool = True,
    max_standard_per_image: int = 2,
) -> list[tuple[Path, str, str]]:
    """Build `(image_path, prompt_text, target_caption)` pairs for single- or multi-style SFT."""
    pairs: list[tuple[Path, str, str]] = []
    for s in samples:
        p = images_root / s.image_path
        caps = [c for c in s.captions if c.strip()]
        if not caps:
            continue
        if not multi_style:
            for cap in caps:
                pairs.append((p, STYLE_PROMPTS["standard"], cap))
            continue

        # Multi-style mix: 2 standard + 1 accessibility + 1 ecommerce_seo + 1 detailed = 5 grounded pairs/image
        for cap in caps[: max(1, int(max_standard_per_image))]:
            pairs.append((p, STYLE_PROMPTS["standard"], cap))
        pairs.append((p, STYLE_PROMPTS["accessibility"], _format_accessibility_caption(caps)))
        pairs.append((p, STYLE_PROMPTS["ecommerce_seo"], _format_seo_alt_text(caps)))
        pairs.append((p, STYLE_PROMPTS["detailed"], _format_detailed_caption(caps)))
    return pairs


class _VLMCaptionDataset(Dataset):
    def __init__(
        self,
        samples: list[Any],
        images_root: Path,
        transform: Any,
        tokenizer: Any,
        max_len: int = 80,
        is_hf_tok: bool = False,
        multi_style: bool = True,
        max_standard_per_image: int = 2,
    ) -> None:
        self.items = build_multistyle_sft_pairs(
            samples,
            images_root,
            multi_style=multi_style,
            max_standard_per_image=max_standard_per_image,
        )
        self.transform = transform
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.is_hf_tok = is_hf_tok

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_path, prompt_text, caption = self.items[idx]
        with Image.open(img_path) as im:
            img_t = self.transform(im.convert("RGB"))

        if self.is_hf_tok:
            p_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
            c_ids = self.tokenizer.encode(caption, add_special_tokens=False)
            eos_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
            c_ids = [*c_ids, eos_id]
        else:
            p_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
            c_ids = self.tokenizer.encode(caption, add_special_tokens=True)[1:]  # skip BOS, keep EOS
            eos_id = int(c_ids[-1]) if c_ids else 2

        # Preserve EOS token (and at least 1 supervised label) whenever prompt+caption exceeds max_len
        if len(p_ids) + len(c_ids) > self.max_len:
            if len(p_ids) >= self.max_len:
                p_ids = p_ids[: max(0, self.max_len - 1)]
                c_ids = [eos_id]
            else:
                max_cap = self.max_len - len(p_ids)
                c_ids = [eos_id] if max_cap <= 1 else [*c_ids[: max_cap - 1], eos_id]

        input_ids = (p_ids + c_ids)[: self.max_len]
        # Mask prompt tokens with -100 so loss only supervises Vietnamese caption tokens
        labels = ([-100] * min(len(p_ids), len(input_ids)) + c_ids)[: len(input_ids)]
        return {
            "image": img_t,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _make_collate(pad_id: int):
    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images = torch.stack([b["image"] for b in batch], dim=0)
        max_l = max(int(b["input_ids"].size(0)) for b in batch)
        input_ids = torch.full((len(batch), max_l), fill_value=pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_l), fill_value=-100, dtype=torch.long)
        for i, b in enumerate(batch):
            n = int(b["input_ids"].size(0))
            input_ids[i, :n] = b["input_ids"]
            labels[i, :n] = b["labels"]
        return {"images": images, "input_ids": input_ids, "labels": labels}

    return _collate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Exp-5 SigLIP-2 + LoRA Vietnamese LM (Multi-Style SFT).")
    parser.add_argument("--data_dir", type=str, default="data/demo_canonical")
    parser.add_argument("--output_dir", type=str, default="outputs/exp5_siglip_lora_vlm")
    parser.add_argument("--vision_backbone", type=str, default="google/siglip2-base-patch16-224")
    parser.add_argument("--lm_model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--projector_type", type=str, default="mlp2x_gelu", choices=["mlp2x_gelu", "perceiver"])
    parser.add_argument("--num_queries", type=int, default=32)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--max_len", type=int, default=112)
    parser.add_argument("--max_new_tokens", type=int, default=40)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no_multi_style", action="store_true", help="Disable Multi-Style SFT (train standard prompt only).")
    parser.add_argument("--max_standard_per_image", type=int, default=2)
    parser.add_argument("--fast_dev_run", action="store_true")
    parser.add_argument("--append_eval_json", type=str, default=None)
    parser.add_argument("--append_eval_md", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    multi_style = not args.no_multi_style

    train_samples = load_canonical_jsonl(data_dir / "train.jsonl")
    test_path = data_dir / "test.jsonl"
    eval_samples = load_canonical_jsonl(test_path) if test_path.exists() else []
    if not eval_samples and (data_dir / "val.jsonl").exists():
        eval_samples = load_canonical_jsonl(data_dir / "val.jsonl")
    if not eval_samples:
        eval_samples = train_samples[: min(16, len(train_samples))]

    if args.fast_dev_run:
        pretrained = False
        image_size = 128
        epochs = 1
        max_steps: int | None = 4
        batch_size = min(args.batch_size, 4)
        max_new_tokens = 12
        word_tok_path = data_dir / "tokenizers" / "word_vocab.json"
        if word_tok_path.exists():
            tokenizer: Any = ViWordTokenizer.load(word_tok_path)
        else:
            tokenizer = ViWordTokenizer().fit([c for s in train_samples for c in s.captions], min_freq=1)
        is_hf_tok = False
        pad_id = 0
        eos_id = 2
        offline_vocab = tokenizer.vocab_size
    else:
        from transformers import AutoTokenizer

        pretrained = True
        image_size = args.image_size
        epochs = args.epochs
        max_steps = None
        batch_size = args.batch_size
        tokenizer = AutoTokenizer.from_pretrained(args.lm_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        is_hf_tok = True
        pad_id = int(tokenizer.pad_token_id or 0)
        eos_id = int(tokenizer.eos_token_id or 0)
        offline_vocab = 256
        max_new_tokens = args.max_new_tokens

    train_tf = build_image_transforms(image_size=image_size, is_train=True, horizontal_flip=False, norm="clip")
    eval_tf = build_image_transforms(image_size=image_size, is_train=False, norm="clip")

    train_ds = _VLMCaptionDataset(
        samples=train_samples,
        images_root=data_dir,
        transform=train_tf,
        tokenizer=tokenizer,
        max_len=args.max_len,
        is_hf_tok=is_hf_tok,
        multi_style=multi_style,
        max_standard_per_image=args.max_standard_per_image,
    )
    logger.info(
        "VLM SFT Dataset: %d training pairs (multi_style=%s, styles=%s)",
        len(train_ds),
        multi_style,
        list(STYLE_PROMPTS.keys()) if multi_style else ["standard"],
    )
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=_make_collate(pad_id),
        worker_init_fn=seed_worker,
    )

    encoder = SigLIPCLIPEncoder(
        backbone_name=args.vision_backbone,
        pretrained=pretrained,
        d_model=256 if not pretrained else 768,
        dropout=0.0,
        image_size=image_size,
        use_tiny_offline=not pretrained,
    )
    model = VLMLoRACaptioner(
        encoder=encoder,
        lm_model_name=args.lm_model,
        pretrained_lm=pretrained,
        projector_type=args.projector_type,
        num_queries=min(args.num_queries, 8 if args.fast_dev_run else args.num_queries),
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        offline_vocab_size=offline_vocab,
    ).to(device)

    stats = model.parameter_stats()
    logger.info(
        "Initialized VLMLoRACaptioner | total=%s | trainable=%s (%.2f%%)",
        f"{stats['total']:,}",
        f"{stats['trainable']:,}",
        stats["trainable_pct"],
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    steps_per_ep = len(loader) if max_steps is None else min(len(loader), max_steps)
    total_opt_steps = max(1, math.ceil(steps_per_ep / max(1, args.grad_accum)) * epochs)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        warmup_steps=max(1, int(total_opt_steps * 0.05)),
        total_steps=total_opt_steps,
    )

    use_amp, amp_dtype, use_scaler = resolve_amp_dtype(device, "auto")
    scaler = torch.amp.GradScaler("cuda") if (use_scaler and device.type == "cuda") else None
    logger.info(
        "VLM-LoRA AMP: enabled=%s dtype=%s grad_scaler=%s | device=%s",
        use_amp,
        amp_dtype,
        scaler is not None,
        device,
    )

    def _autocast_ctx():
        if use_amp and amp_dtype is not None:
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return torch.amp.autocast("cpu", enabled=False)

    history_path = out_dir / "metrics_history.jsonl"
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        n_steps = 0
        for step_idx, batch in enumerate(loader):
            if max_steps is not None and step_idx >= max_steps:
                break
            images = batch["images"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with _autocast_ctx():
                out = model(images=images, input_ids=input_ids, labels=labels)
                raw_loss = out["loss"]
                loss = raw_loss / float(max(1, args.grad_accum))

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if ((step_idx + 1) % max(1, args.grad_accum) == 0) or ((step_idx + 1) == steps_per_ep):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float(raw_loss.detach().cpu().item())
            n_steps += 1

        avg_loss = total_loss / max(1, n_steps)
        logger.info("Epoch %d/%d [VLM-LoRA] | train_loss=%.4f", epoch + 1, epochs, avg_loss)
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch + 1, "train_loss": round(avg_loss, 5)}) + "\n")

    model.save_adapter(out_dir)
    enc_proj_file = out_dir / "encoder_proj.safetensors"
    proj_file = out_dir / "projector.safetensors"
    if not enc_proj_file.exists() or not proj_file.exists():
        raise RuntimeError(f"Expected encoder_proj.safetensors & projector.safetensors missing in {out_dir}")
    # Verify exact on-disk safetensors parity so a v3-style broken visual bridge can never ship silently
    from safetensors.torch import load_file as _load_st

    disk_ep = _load_st(str(enc_proj_file))
    for k, v in model.encoder.proj.state_dict().items():
        if k not in disk_ep or not torch.allclose(v.detach().cpu(), disk_ep[k]):
            raise RuntimeError(f"encoder_proj.safetensors parity mismatch on key '{k}' in {out_dir}")
    disk_pr = _load_st(str(proj_file))
    for k, v in model.projector.state_dict().items():
        if k not in disk_pr or not torch.allclose(v.detach().cpu(), disk_pr[k]):
            raise RuntimeError(f"projector.safetensors parity mismatch on key '{k}' in {out_dir}")

    # Record multi_style training flag inside vlm_config.json
    cfg_path = out_dir / "vlm_config.json"
    vlm_meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    vlm_meta["multi_style_sft"] = multi_style
    vlm_meta["trained_styles"] = list(STYLE_PROMPTS.keys()) if multi_style else ["standard"]
    cfg_path.write_text(json.dumps(vlm_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved & parity-verified full VLM LoRA adapter (encoder_proj + projector + lora_adapter) to %s", out_dir)

    # Evaluate standard prompt on full test/val split (fair comparison with Exp-1..Exp-4)
    model.eval()
    preds_map: dict[str, str] = {}
    refs_map = {s.image_id: s.captions for s in eval_samples}
    latencies: list[float] = []
    eval_bsz = max(1, min(8, batch_size))
    for start in range(0, len(eval_samples), eval_bsz):
        chunk = eval_samples[start : start + eval_bsz]
        imgs = []
        for s in chunk:
            with Image.open(data_dir / s.image_path) as im:
                imgs.append(eval_tf(im.convert("RGB")))
        x = torch.stack(imgs, dim=0).to(device)
        t0 = time.perf_counter()
        with _autocast_ctx():
            caps = model.generate_captions(
                x,
                tokenizer=tokenizer,
                style="standard",
                max_new_tokens=max_new_tokens,
                bos_token_id=1 if not is_hf_tok else None,
                eos_token_id=eos_id,
                repetition_penalty=1.12,
                no_repeat_ngram_size=3,
            )
        per_ms = (time.perf_counter() - t0) * 1000.0 / float(max(1, len(chunk)))
        for s, cap in zip(chunk, caps, strict=True):
            preds_map[s.image_id] = cap or "ảnh"
            latencies.append(per_ms)

    # Generate side-by-side Multi-Style qualitative showcase on up to 10 test images
    multistyle_showcase: list[dict[str, Any]] = []
    for s in eval_samples[: min(10, len(eval_samples))]:
        with Image.open(data_dir / s.image_path) as im:
            x1 = eval_tf(im.convert("RGB")).unsqueeze(0).to(device)
        styles_out: dict[str, str] = {}
        for style_key in STYLE_PROMPTS:
            with _autocast_ctx():
                out_cap = model.generate_captions(
                    x1,
                    tokenizer=tokenizer,
                    style=style_key,
                    max_new_tokens=max_new_tokens + (16 if style_key == "detailed" else 0),
                    bos_token_id=1 if not is_hf_tok else None,
                    eos_token_id=eos_id,
                    repetition_penalty=1.12,
                    no_repeat_ngram_size=3,
                )[0]
            styles_out[style_key] = out_cap
        multistyle_showcase.append(
            {
                "image_id": s.image_id,
                "domain": s.domain,
                "reference": s.captions[0] if s.captions else "",
                "styles": styles_out,
            }
        )
    (out_dir / "multistyle_samples.json").write_text(
        json.dumps(multistyle_showcase, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    avg_lat = round(sum(latencies) / max(1, len(latencies)), 2)
    params_str = f"{stats['total'] / 1_000_000:.2f}M (LoRA {stats['trainable_pct']:.1f}%)"
    (out_dir / "predictions.json").write_text(
        json.dumps(
            {
                "model_name": out_dir.name,
                "latency_ms": avg_lat,
                "params_str": params_str,
                "predictions": preds_map,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    syl_idf = data_dir / "cider_idf_syllable.pkl"
    word_idf = data_dir / "cider_idf_word.pkl"
    cider_syl = FastCiderD.load_idf(syl_idf) if syl_idf.exists() else FastCiderD(mode="syllable").fit_idf([s.captions for s in train_samples])
    cider_word = FastCiderD.load_idf(word_idf) if word_idf.exists() else FastCiderD(mode="word").fit_idf([s.captions for s in train_samples])
    metrics = evaluate_all(preds_map, refs_map, cider_syl=cider_syl, cider_word=cider_word)
    row = {
        "model_name": out_dir.name,
        "metrics": metrics,
        "latency_ms": avg_lat,
        "params_str": params_str,
    }
    with (out_dir / "eval_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(row, f, ensure_ascii=False, indent=2)
    run_error_analysis(eval_samples, preds_map, cider_syl, out_dir / "qualitative_samples", top_k=20)
    logger.info("VLM-LoRA Eval: BLEU-4=%.2f | CIDEr-D=%.2f", metrics["syllable"]["BLEU-4"], metrics["syllable"]["CIDEr-D"])

    if args.append_eval_json:
        jp = Path(args.append_eval_json)
        rows = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else []
        rows = [r for r in rows if r.get("model_name") != row["model_name"]]
        rows.append(row)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.append_eval_md:
            write_benchmark_markdown(rows, args.append_eval_md, mode="syllable")


if __name__ == "__main__":
    main()
