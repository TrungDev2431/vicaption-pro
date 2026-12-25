"""Unified Stage 1 (XE) and Stage 2 (Multi-Sample SCST) trainer for ViCaption-Pro."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_model
from torch.utils.data import DataLoader

from vicaption.contracts.interfaces import BaseTokenizer
from vicaption.contracts.types import BOS_ID, EOS_ID, PAD_ID, EncoderOutput
from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.models.captioner import load_state_dict_tied_strict
from vicaption.training.ema import ModelEMA
from vicaption.training.losses import (
    DoublyStochasticAttentionLoss,
    LabelSmoothingCrossEntropy,
    MultiSampleSCSTLoss,
)
from vicaption.training.optim import build_differential_optimizer, build_warmup_cosine_scheduler
from vicaption.utils.logging_utils import ExperimentTracker, get_logger
from vicaption.utils.reproducibility import resolve_amp_dtype

logger = get_logger("trainer")


class CaptionTrainer:
    """Production-ready PyTorch trainer with AMP, Grad Accum, EMA, and SCST support."""

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        tokenizer: BaseTokenizer,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        cfg: dict[str, Any],
        device: torch.device,
        output_dir: str | Path,
        cider_scorer: FastCiderD | None = None,
    ) -> None:
        self.device = device
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.model = nn.ModuleDict({"encoder": encoder, "decoder": decoder}).to(device)
        self.encoder = self.model["encoder"]
        self.decoder = self.model["decoder"]

        train_cfg = cfg.get("train", {})
        self.stage = str(train_cfg.get("stage", "xe")).lower()
        self.epochs = int(train_cfg.get("epochs", 2))
        self.freeze_encoder_epochs = int(train_cfg.get("freeze_encoder_epochs", 1))
        self.unfreeze_top_stages = int(train_cfg.get("unfreeze_top_stages", 2))
        self.lr_encoder = float(train_cfg.get("lr_encoder", 1e-5))
        self.lr_decoder = float(train_cfg.get("lr_decoder", 3e-4))
        self.weight_decay = float(train_cfg.get("weight_decay", 0.01))
        self.warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
        self.grad_accum_steps = max(1, int(train_cfg.get("grad_accum_steps", 1)))
        self.grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))
        self.max_steps_per_epoch = train_cfg.get("max_steps_per_epoch")
        self.eval_max_len = int(train_cfg.get("eval_max_len", 28))
        self.ss_start = int(train_cfg.get("scheduled_sampling_start_epoch", 5))
        self.ss_max_prob = float(train_cfg.get("scheduled_sampling_max_prob", 0.25))

        self.use_amp, self.amp_dtype, use_scaler = resolve_amp_dtype(
            device, str(train_cfg.get("amp", "auto"))
        )
        self.scaler = torch.amp.GradScaler("cuda") if (use_scaler and device.type == "cuda") else None
        if device.type == "cuda":
            cc = torch.cuda.get_device_capability()
            logger.info(
                "AMP: enabled=%s dtype=%s grad_scaler=%s | cuda_cc=%s | cudnn(det=%s, bench=%s)",
                self.use_amp,
                self.amp_dtype,
                self.scaler is not None,
                cc,
                torch.backends.cudnn.deterministic,
                torch.backends.cudnn.benchmark,
            )

        smoothing = float(train_cfg.get("label_smoothing", 0.1))
        ds_lambda = float(cfg.get("model", {}).get("decoder", {}).get("doubly_stochastic_lambda", 0.0))
        self.xe_criterion = LabelSmoothingCrossEntropy(smoothing=smoothing, ignore_index=PAD_ID)
        self.ds_criterion = DoublyStochasticAttentionLoss(lambda_ds=ds_lambda)

        self.cider_scorer = cider_scorer or FastCiderD(mode="syllable")
        self.scst_criterion = None
        if self.stage == "scst":
            self.scst_criterion = MultiSampleSCSTLoss(
                cider_scorer=self.cider_scorer,
                tokenizer=self.tokenizer,
                num_samples=int(train_cfg.get("scst_num_samples", 5)),
                temperature=float(train_cfg.get("scst_temperature", 1.0)),
                max_len=int(train_cfg.get("scst_max_len", 20)),
                xe_anchor_weight=float(train_cfg.get("scst_xe_anchor_weight", 0.1)),
            )

        self.early_stopping_patience = int(train_cfg.get("early_stopping_patience", 0))
        self.cleanup_resume_on_finish = bool(train_cfg.get("cleanup_resume_on_finish", False))
        self.resume_from = train_cfg.get("resume_from")

        # Load init_checkpoint BEFORE initializing ModelEMA so shadow weights match pretrained state
        init_ckpt = train_cfg.get("init_checkpoint")
        if init_ckpt and not self.resume_from:
            self._load_init_weights(init_ckpt)

        ema_decay = float(train_cfg.get("ema_decay", 0.999))
        self.ema = ModelEMA(self.model, decay=ema_decay) if ema_decay > 0.0 else None

        self.tracker = ExperimentTracker(
            output_dir=self.output_dir,
            run_name=str(cfg.get("model", {}).get("name", "run")),
            wandb_mode=str(train_cfg.get("wandb_mode", "disabled")),
            config=cfg,
        )

    def _load_init_weights(self, ckpt_path: str | Path) -> None:
        p = Path(ckpt_path)
        if p.suffix == ".safetensors":
            state = load_file(str(p))
        else:
            raw = torch.load(str(p), map_location="cpu", weights_only=True)
            state = raw.get("model_state_dict", raw)
        load_state_dict_tied_strict(self.model, state)
        logger.info("Loaded init weights from %s (strict verified)", p)

    def _encoder_has_trainable_params(self) -> bool:
        return any(p.requires_grad for p in self.encoder.parameters())

    def _encode_batch(self, batch: dict[str, Any]) -> EncoderOutput:
        if "images" in batch:
            images = batch["images"].to(self.device, non_blocking=True)
            if self._encoder_has_trainable_params():
                return self.encoder(images)
            with torch.no_grad():
                return self.encoder(images)
        grid = batch["grid_features"].to(self.device, non_blocking=True)
        glob = batch["global_feature"].to(self.device, non_blocking=True)
        return EncoderOutput(grid_features=grid, global_feature=glob, spatial_hw=batch["spatial_hw"])

    def _scheduled_sampling_prob(self, epoch: int) -> float:
        if epoch < self.ss_start or self.ss_max_prob <= 0.0:
            return 0.0
        span = max(1, self.epochs - self.ss_start)
        progress = min(1.0, float(epoch - self.ss_start + 1) / float(span))
        return progress * self.ss_max_prob

    def _build_opt_and_sched(self, remaining_epochs: int):
        steps_per_epoch = len(self.train_loader)
        if self.max_steps_per_epoch is not None:
            steps_per_epoch = min(steps_per_epoch, int(self.max_steps_per_epoch))
        opt_steps = max(1, math.ceil(steps_per_epoch / self.grad_accum_steps) * remaining_epochs)
        optimizer = build_differential_optimizer(
            self.model,
            lr_encoder=self.lr_encoder,
            lr_decoder=self.lr_decoder,
            weight_decay=self.weight_decay,
        )
        scheduler = build_warmup_cosine_scheduler(
            optimizer,
            warmup_steps=max(1, int(opt_steps * self.warmup_ratio)),
            total_steps=opt_steps,
        )
        return optimizer, scheduler

    def _save_checkpoint(
        self,
        path: Path,
        epoch: int,
        val_metrics: dict[str, float],
        *,
        use_ema: bool = False,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        best_cider: float = -1.0,
        global_step: int = 0,
    ) -> None:
        if path.suffix == ".safetensors":
            applied_ema = use_ema and self.ema is not None
            if applied_ema:
                self.ema.apply_shadow(self.model)
            try:
                save_model(self.model, str(path))
            finally:
                if applied_ema:
                    self.ema.restore(self.model)
        else:
            state_cpu = {k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()}
            payload: dict[str, Any] = {
                "epoch": epoch,
                "best_cider": float(best_cider),
                "global_step": int(global_step),
                "model_state_dict": state_cpu,
                "val_metrics": val_metrics,
                "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "ema_state_dict": self.ema.state_dict() if self.ema is not None else None,
                "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            }
            torch.save(payload, str(path))

        config_path = self.output_dir / "config.json"
        if path.suffix == ".safetensors" or not config_path.exists():
            enc_arch_meta = (
                self.encoder.export_arch_meta()
                if hasattr(self.encoder, "export_arch_meta")
                else {}
            )
            meta = {
                "epoch": epoch,
                "stage": self.stage,
                "vocab_size": int(self.decoder.vocab_size),
                "model": self.cfg.get("model", {}),
                "encoder_arch_meta": enc_arch_meta,
                "data": self.cfg.get("data", {}),
                "val_metrics": val_metrics,
                "used_ema_for_best": bool(use_ema and self.ema is not None),
            }
            with config_path.open("w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

    def _autocast_ctx(self):
        if self.use_amp and self.amp_dtype is not None:
            return torch.amp.autocast("cuda", dtype=self.amp_dtype)
        return torch.amp.autocast("cpu", enabled=False)

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        if self.val_loader is None:
            return {"val_loss": 0.0, "cider_d": 0.0}
        self.model.eval()
        if self.ema is not None:
            self.ema.apply_shadow(self.model)

        total_loss = 0.0
        n_batches = 0
        preds_map: dict[str, str] = {}
        refs_map: dict[str, list[str]] = {}

        try:
            for step_idx, batch in enumerate(self.val_loader):
                if self.max_steps_per_epoch is not None and step_idx >= int(self.max_steps_per_epoch):
                    break
                with self._autocast_ctx():
                    enc_out = self._encode_batch(batch)
                    input_ids = batch["input_ids"].to(self.device)
                    target_ids = batch["target_ids"].to(self.device)
                    dec_out = self.decoder(enc_out, input_ids)
                    loss = self.xe_criterion(dec_out.logits, target_ids)
                total_loss += float(loss.item())
                n_batches += 1

                # Greedy decode for fast val CIDEr-D checkpoint selection
                bsz = enc_out.grid_features.size(0)
                state = self.decoder.init_state(enc_out)
                prev_tok = torch.full((bsz,), BOS_ID, dtype=torch.long, device=self.device)
                generated: list[list[int]] = [[] for _ in range(bsz)]
                finished = [False] * bsz
                with self._autocast_ctx():
                    for _ in range(self.eval_max_len):
                        logits_t, state, _ = self.decoder.step(
                            prev_tok, state, enc_out, return_attn_weights=False
                        )
                        next_tok = logits_t.argmax(dim=-1)
                        next_list = next_tok.cpu().tolist()
                        for i, tok_id in enumerate(next_list):
                            if not finished[i]:
                                if tok_id == EOS_ID:
                                    finished[i] = True
                                else:
                                    generated[i].append(int(tok_id))
                        prev_tok = next_tok
                        if all(finished):
                            break

                for i, img_id in enumerate(batch["image_ids"]):
                    preds_map[img_id] = self.tokenizer.decode(generated[i], skip_special_tokens=True)
                    refs_map[img_id] = batch["raw_captions"][i]
        finally:
            if self.ema is not None:
                self.ema.restore(self.model)

        cider_score, _ = self.cider_scorer.compute_score(preds_map, refs_map)
        return {
            "val_loss": total_loss / max(1, n_batches),
            "cider_d": cider_score,
        }

    def train(self) -> dict[str, Any]:
        best_cider = -1.0
        history: list[dict[str, Any]] = []
        global_step = 0
        start_epoch = 0
        epochs_without_improve = 0
        skipped_nonfinite = 0

        # Freeze backbone initially
        if hasattr(self.encoder, "freeze_backbone") and self.freeze_encoder_epochs > 0:
            self.encoder.freeze_backbone()
        optimizer, scheduler = self._build_opt_and_sched(self.epochs)

        if self.resume_from and Path(self.resume_from).exists():
            ckpt = torch.load(str(self.resume_from), map_location="cpu", weights_only=False)
            start_epoch = int(ckpt.get("epoch", 0))
            best_cider = float(ckpt.get("best_cider", -1.0))
            global_step = int(ckpt.get("global_step", 0))
            if (
                start_epoch >= self.freeze_encoder_epochs
                and self.unfreeze_top_stages > 0
                and hasattr(self.encoder, "unfreeze_top_stages")
            ):
                self.encoder.unfreeze_top_stages(self.unfreeze_top_stages)
                optimizer, scheduler = self._build_opt_and_sched(max(1, self.epochs - start_epoch))
            self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
            if ckpt.get("optimizer_state_dict") is not None:
                try:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                except Exception:
                    logger.warning("Could not restore optimizer state; continuing with fresh optimizer.")
            if ckpt.get("scheduler_state_dict") is not None:
                try:
                    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                except Exception:
                    logger.warning("Could not restore scheduler state; continuing with fresh scheduler.")
            if self.ema is not None and ckpt.get("ema_state_dict") is not None:
                self.ema.shadow = {k: v.to(self.device) for k, v in ckpt["ema_state_dict"].items()}
            if self.scaler is not None and ckpt.get("scaler_state_dict") is not None:
                self.scaler.load_state_dict(ckpt["scaler_state_dict"])
            logger.info("Resumed training from %s at epoch %d (best_cider=%.4f)", self.resume_from, start_epoch, best_cider)

        total_epoch_steps = len(self.train_loader)
        if self.max_steps_per_epoch is not None:
            total_epoch_steps = min(total_epoch_steps, int(self.max_steps_per_epoch))

        for epoch in range(start_epoch, self.epochs):
            if (
                epoch == self.freeze_encoder_epochs
                and epoch > start_epoch
                and self.unfreeze_top_stages > 0
                and hasattr(self.encoder, "unfreeze_top_stages")
            ):
                self.encoder.unfreeze_top_stages(self.unfreeze_top_stages)
                optimizer, scheduler = self._build_opt_and_sched(max(1, self.epochs - epoch))
                logger.info("Epoch %d: unfroze top %d encoder stages", epoch + 1, self.unfreeze_top_stages)

            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            ss_prob = self._scheduled_sampling_prob(epoch)
            running_loss = 0.0
            n_steps = 0

            for step_idx, batch in enumerate(self.train_loader):
                if self.max_steps_per_epoch is not None and step_idx >= int(self.max_steps_per_epoch):
                    break

                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                target_ids = batch["target_ids"].to(self.device, non_blocking=True)
                attn_mask = batch["attention_mask"].to(self.device, non_blocking=True)

                with self._autocast_ctx():
                    enc_out = self._encode_batch(batch)
                    if self.stage == "scst" and self.scst_criterion is not None:
                        raw_loss, _ = self.scst_criterion(
                            decoder=self.decoder,
                            encoder_out=enc_out,
                            input_ids=input_ids,
                            target_ids=target_ids,
                            raw_captions=batch["raw_captions"],
                        )
                    else:
                        dec_out = self.decoder(
                            enc_out,
                            input_ids,
                            scheduled_sampling_prob=ss_prob,
                        )
                        xe = self.xe_criterion(dec_out.logits, target_ids)
                        ds = self.ds_criterion(dec_out.attn_weights, attn_mask)
                        raw_loss = xe + ds
                    loss = raw_loss / float(self.grad_accum_steps)

                if not torch.isfinite(loss):
                    skipped_nonfinite += 1
                    logger.warning("Non-finite loss at epoch %d step %d; skipping batch (count=%d)", epoch + 1, step_idx + 1, skipped_nonfinite)
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                is_step_boundary = ((step_idx + 1) % self.grad_accum_steps == 0) or (
                    (step_idx + 1) == total_epoch_steps
                )
                if is_step_boundary:
                    if self.scaler is not None:
                        self.scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                        self.scaler.step(optimizer)
                        self.scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    if self.ema is not None:
                        self.ema.update(self.model)
                    global_step += 1

                running_loss += float(raw_loss.detach().cpu().item())
                n_steps += 1

            train_loss = running_loss / max(1, n_steps)
            val_metrics = self.evaluate()
            record = {
                "epoch": epoch + 1,
                "stage": self.stage,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_metrics["val_loss"], 5),
                "val_cider_d": round(val_metrics["cider_d"], 5),
                "ss_prob": round(ss_prob, 3),
                "skipped_nonfinite": skipped_nonfinite,
            }
            history.append(record)
            self.tracker.log(record, step=global_step)
            logger.info(
                "Epoch %d/%d [%s] | train_loss=%.4f | val_loss=%.4f | val_cider_d=%.4f",
                epoch + 1,
                self.epochs,
                self.stage,
                train_loss,
                val_metrics["val_loss"],
                val_metrics["cider_d"],
            )

            improved = val_metrics["cider_d"] >= best_cider
            if improved:
                best_cider = val_metrics["cider_d"]
                epochs_without_improve = 0
                self._save_checkpoint(
                    self.output_dir / "best.safetensors",
                    epoch + 1,
                    val_metrics,
                    use_ema=True,
                    best_cider=best_cider,
                    global_step=global_step,
                )
            else:
                epochs_without_improve += 1

            self._save_checkpoint(
                self.output_dir / "last_resume.pt",
                epoch + 1,
                val_metrics,
                optimizer=optimizer,
                scheduler=scheduler,
                best_cider=best_cider,
                global_step=global_step,
            )

            if self.early_stopping_patience > 0 and epochs_without_improve >= self.early_stopping_patience:
                logger.info(
                    "Early stopping triggered at epoch %d (no improvement for %d epochs)",
                    epoch + 1,
                    self.early_stopping_patience,
                )
                break

        if self.cleanup_resume_on_finish:
            resume_p = self.output_dir / "last_resume.pt"
            if resume_p.exists():
                resume_p.unlink()

        self.tracker.close()
        return {"best_val_cider_d": best_cider, "history": history, "output_dir": str(self.output_dir)}
