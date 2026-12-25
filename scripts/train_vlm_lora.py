"""Standalone trainer for Exp-5: SigLIP-2 + MLP/Perceiver Projector + Vietnamese LM (LoRA)."""

from __future__ import annotations

import argparse
import json
import math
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


class _VLMCaptionDataset(Dataset):
    def __init__(
        self,
        samples: list[Any],
        images_root: Path,
        transform: Any,
        tokenizer: Any,
        prompt_text: str,
        max_len: int = 64,
        is_hf_tok: bool = False,
    ) -> None:
        self.items: list[tuple[Path, str]] = []
        for s in samples:
            p = images_root / s.image_path
            for cap in s.captions:
                self.items.append((p, cap))
        self.transform = transform
        self.tokenizer = tokenizer
        self.prompt_text = prompt_text
        self.max_len = max_len
        self.is_hf_tok = is_hf_tok

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_path, caption = self.items[idx]
        with Image.open(img_path) as im:
            img_t = self.transform(im.convert("RGB"))

        if self.is_hf_tok:
            p_ids = self.tokenizer.encode(self.prompt_text, add_special_tokens=False)
            c_ids = self.tokenizer.encode(caption, add_special_tokens=False)
            eos_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
            c_ids = [*c_ids, eos_id]
        else:
            p_ids = self.tokenizer.encode(self.prompt_text, add_special_tokens=False)
            c_ids = self.tokenizer.encode(caption, add_special_tokens=True)[1:]  # skip BOS, keep EOS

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
    parser = argparse.ArgumentParser(description="Train Exp-5 SigLIP-2 + LoRA Vietnamese LM.")
    parser.add_argument("--data_dir", type=str, default="data/demo_canonical")
    parser.add_argument("--output_dir", type=str, default="outputs/exp5_siglip_lora_vlm")
    parser.add_argument("--vision_backbone", type=str, default="google/siglip2-base-patch16-224")
    parser.add_argument("--lm_model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--projector_type", type=str, default="mlp2x_gelu", choices=["mlp2x_gelu", "perceiver"])
    parser.add_argument("--num_queries", type=int, default=32)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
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

    train_samples = load_canonical_jsonl(data_dir / "train.jsonl")
    test_path = data_dir / "test.jsonl"
    eval_samples = load_canonical_jsonl(test_path if test_path.exists() else data_dir / "val.jsonl")

    if args.fast_dev_run:
        pretrained = False
        image_size = 128
        epochs = 1
        max_steps = 4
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
    prompt_text = STYLE_PROMPTS["standard"]

    train_ds = _VLMCaptionDataset(
        samples=train_samples,
        images_root=data_dir,
        transform=train_tf,
        tokenizer=tokenizer,
        prompt_text=prompt_text,
        max_len=args.max_len,
        is_hf_tok=is_hf_tok,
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
    logger.info("Saved lightweight VLM LoRA adapter to %s", out_dir)

    # Evaluate on test/val split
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
            )
        per_ms = (time.perf_counter() - t0) * 1000.0 / float(max(1, len(chunk)))
        for s, cap in zip(chunk, caps, strict=True):
            preds_map[s.image_id] = cap or "ảnh"
            latencies.append(per_ms)

    syl_idf = data_dir / "cider_idf_syllable.pkl"
    word_idf = data_dir / "cider_idf_word.pkl"
    cider_syl = FastCiderD.load_idf(syl_idf) if syl_idf.exists() else FastCiderD(mode="syllable").fit_idf([s.captions for s in train_samples])
    cider_word = FastCiderD.load_idf(word_idf) if word_idf.exists() else FastCiderD(mode="word").fit_idf([s.captions for s in train_samples])
    metrics = evaluate_all(preds_map, refs_map, cider_syl=cider_syl, cider_word=cider_word)
    row = {
        "model_name": out_dir.name,
        "metrics": metrics,
        "latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "params_str": f"{stats['total'] / 1_000_000:.2f}M (LoRA {stats['trainable_pct']:.1f}%)",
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
