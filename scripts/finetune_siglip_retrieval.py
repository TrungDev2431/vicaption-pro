"""CLI to fine-tune SigLIP-2 with Symmetric InfoNCE on Vietnamese image-text pairs.

Trains strictly on `train.jsonl`, selects best checkpoint by held-out `val.jsonl`
Dense R@1, evaluates Zero-Shot vs Fine-Tuned on held-out `test.jsonl`, and saves
a compact FP16 delta (`contrastive_delta.safetensors`) compatible with
`MultilingualVisualTextEmbedder(..., checkpoint_dir=...)`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from vicaption.data.adapters import load_canonical_jsonl
from vicaption.retrieval.contrastive import (
    ContrastiveImageTextDataset,
    build_tiny_offline_siglip,
    configure_contrastive_trainable_params,
    evaluate_siglip_dense_retrieval,
    init_log_temperature,
    save_contrastive_delta,
    symmetric_infonce_loss,
)
from vicaption.retrieval.embedder import _unwrap_feature_tensor
from vicaption.training.optim import build_warmup_cosine_scheduler
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import get_device, resolve_amp_dtype, seed_worker, set_seed

logger = get_logger("finetune_siglip")


def _pil_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image_ids": [b["image_id"] for b in batch],
        "images": [b["image"] for b in batch],
        "texts": [b["text"] for b in batch],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Contrastive fine-tuning of SigLIP-2 for Vietnamese retrieval.")
    parser.add_argument("--data_dir", type=str, default="data/demo_canonical")
    parser.add_argument("--output_dir", type=str, default="outputs/siglip_contrastive")
    parser.add_argument("--model_name", type=str, default="google/siglip2-base-patch16-224")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--head_lr", type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--unfreeze_vision_layers", type=int, default=4)
    parser.add_argument("--unfreeze_text_layers", type=int, default=4)
    parser.add_argument("--max_text_len", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--fast_dev_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_canonical_jsonl(data_dir / "train.jsonl")
    val_path = data_dir / "val.jsonl"
    test_path = data_dir / "test.jsonl"
    val_samples = load_canonical_jsonl(val_path) if val_path.exists() else train_samples[: min(16, len(train_samples))]
    test_samples = load_canonical_jsonl(test_path) if test_path.exists() else val_samples

    if args.fast_dev_run:
        epochs = 2
        batch_size = min(8, max(2, len(train_samples)))
        max_steps: int | None = 4
        num_workers = 0
        unfreeze_v = 1
        unfreeze_t = 1
        model, processor = build_tiny_offline_siglip(image_size=64, vocab_size=256, hidden_size=64)
        model = model.to(device)
        max_text_len = 24
    else:
        from transformers import AutoModel, AutoProcessor

        epochs = args.epochs
        batch_size = args.batch_size
        max_steps = None
        num_workers = args.num_workers
        unfreeze_v = args.unfreeze_vision_layers
        unfreeze_t = args.unfreeze_text_layers
        processor = AutoProcessor.from_pretrained(args.model_name)
        model = AutoModel.from_pretrained(args.model_name).to(device)
        max_text_len = args.max_text_len

    param_stats = configure_contrastive_trainable_params(
        model,
        unfreeze_vision_layers=unfreeze_v,
        unfreeze_text_layers=unfreeze_t,
    )
    logger.info(
        "SigLIP-2 Contrastive | total=%s | trainable=%s (%.2f%%) | device=%s",
        f"{param_stats['total']:,}",
        f"{param_stats['trainable']:,}",
        100.0 * param_stats["trainable"] / max(1, param_stats["total"]),
        device,
    )

    # Zero-shot baseline BEFORE fine-tuning (on val & held-out test)
    val_before = evaluate_siglip_dense_retrieval(
        model, processor, val_samples, data_dir, device, batch_size=min(64, batch_size), max_text_len=max_text_len
    )
    test_before = evaluate_siglip_dense_retrieval(
        model, processor, test_samples, data_dir, device, batch_size=min(64, batch_size), max_text_len=max_text_len
    )
    logger.info("Zero-shot Val  Dense: %s", val_before)
    logger.info("Zero-shot Test Dense: %s", test_before)

    train_ds = ContrastiveImageTextDataset(train_samples, data_dir, is_train=True, seed=args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_ds) > batch_size,
        num_workers=num_workers,
        collate_fn=_pil_collate,
        worker_init_fn=seed_worker,
    )

    log_temp = init_log_temperature(init_scale=20.0, device=device)

    head_params: list[torch.nn.Parameter] = []
    body_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(tag in name for tag in ("head", "projection", "post_layernorm", "final_layer_norm")):
            head_params.append(p)
        else:
            body_params.append(p)

    param_groups = [
        {"params": body_params, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": head_params, "lr": args.head_lr, "weight_decay": args.weight_decay * 0.5},
        {"params": [log_temp], "lr": args.head_lr, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))
    steps_per_ep = len(train_loader) if max_steps is None else min(len(train_loader), max_steps)
    total_steps = max(1, steps_per_ep * epochs)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        warmup_steps=max(1, int(total_steps * 0.1)),
        total_steps=total_steps,
    )

    use_amp, amp_dtype, use_scaler = resolve_amp_dtype(device, "auto")
    scaler = torch.amp.GradScaler("cuda") if (use_scaler and device.type == "cuda") else None

    def _autocast():
        if use_amp and amp_dtype is not None:
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return torch.amp.autocast("cpu", enabled=False)

    best_val_r1 = -1.0
    best_val_r5 = -1.0
    history: list[dict[str, Any]] = []
    all_trainable = [*body_params, *head_params, log_temp]

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n_steps = 0
        for step_idx, batch in enumerate(train_loader):
            if max_steps is not None and step_idx >= max_steps:
                break
            if len(batch["images"]) < 2:
                continue

            img_in = processor(images=batch["images"], return_tensors="pt")
            txt_in = processor(
                text=batch["texts"],
                padding="max_length",
                max_length=max_text_len,
                truncation=True,
                return_tensors="pt",
            )
            img_in = {k: v.to(device, non_blocking=True) for k, v in img_in.items()}
            txt_in = {k: v.to(device, non_blocking=True) for k, v in txt_in.items()}

            optimizer.zero_grad(set_to_none=True)
            with _autocast():
                raw_img = model.get_image_features(**img_in)
                raw_txt = model.get_text_features(**txt_in)
                img_f = _unwrap_feature_tensor(raw_img)
                txt_f = _unwrap_feature_tensor(raw_txt)
                loss = symmetric_infonce_loss(
                    img_f,
                    txt_f,
                    log_temp,
                    label_smoothing=args.label_smoothing,
                )

            if not torch.isfinite(loss):
                continue

            stepped = True
            if scaler is not None:
                scale_before = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= scale_before
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                optimizer.step()
            if stepped:
                scheduler.step()

            total_loss += float(loss.detach().cpu().item())
            n_steps += 1

        avg_loss = total_loss / max(1, n_steps)
        val_metrics = evaluate_siglip_dense_retrieval(
            model, processor, val_samples, data_dir, device, batch_size=min(64, batch_size), max_text_len=max_text_len
        )
        ep_row = {
            "epoch": epoch + 1,
            "train_loss": round(avg_loss, 5),
            "logit_scale": round(float(log_temp.detach().exp().clamp(5.0, 100.0).item()), 2),
            "val": val_metrics,
        }
        history.append(ep_row)
        logger.info(
            "Epoch %d/%d [Contrastive] | loss=%.4f | scale=%.1f | Val R@1=%.2f R@5=%.2f R@10=%.2f MedR=%.1f",
            epoch + 1,
            epochs,
            avg_loss,
            ep_row["logit_scale"],
            val_metrics["R@1"],
            val_metrics["R@5"],
            val_metrics["R@10"],
            val_metrics["MedianRank"],
        )

        # Save best Val checkpoint (tie-break on R@5; always write on first epoch if missing)
        delta_exists = (out_dir / "contrastive_delta.safetensors").exists()
        is_better = (
            not delta_exists
            or (val_metrics["R@1"] > best_val_r1)
            or (val_metrics["R@1"] == best_val_r1 and val_metrics["R@5"] > best_val_r5)
        )
        if is_better:
            best_val_r1 = val_metrics["R@1"]
            best_val_r5 = val_metrics["R@5"]
            save_contrastive_delta(
                model,
                out_dir,
                meta={
                    "base_model": args.model_name,
                    "fast_dev_run": bool(args.fast_dev_run),
                    "best_epoch": epoch + 1,
                    "unfreeze_vision_layers": unfreeze_v,
                    "unfreeze_text_layers": unfreeze_t,
                    "param_stats": param_stats,
                    "val_before": val_before,
                    "val_best": val_metrics,
                },
                dtype=torch.float32 if args.fast_dev_run else torch.float16,
            )

    # Reload best Val delta weights and run final held-out Test evaluation ONCE
    from vicaption.retrieval.contrastive import load_contrastive_delta_into

    load_contrastive_delta_into(model, out_dir)
    test_after = evaluate_siglip_dense_retrieval(
        model, processor, test_samples, data_dir, device, batch_size=min(64, batch_size), max_text_len=max_text_len
    )
    logger.info(
        "Held-out Test Dense Retrieval | BEFORE: R@1=%.2f R@5=%.2f MedR=%.1f -> AFTER: R@1=%.2f R@5=%.2f R@10=%.2f MedR=%.1f",
        test_before["R@1"],
        test_before["R@5"],
        test_before["MedianRank"],
        test_after["R@1"],
        test_after["R@5"],
        test_after["R@10"],
        test_after["MedianRank"],
    )

    eval_summary = {
        "base_model": args.model_name,
        "num_train_images": len(train_samples),
        "num_val_images": len(val_samples),
        "num_test_images": len(test_samples),
        "val_before": val_before,
        "val_best_r1": best_val_r1,
        "test_before": test_before,
        "test_after": test_after,
        "delta_test_r1": round(test_after["R@1"] - test_before["R@1"], 2),
        "history": history,
    }
    (out_dir / "contrastive_eval.json").write_text(
        json.dumps(eval_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # Also update contrastive_config.json with final test before/after
    cfg_p = out_dir / "contrastive_config.json"
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["test_before"] = test_before
        cfg["test_after"] = test_after
        cfg["delta_test_r1"] = eval_summary["delta_test_r1"]
        cfg_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
