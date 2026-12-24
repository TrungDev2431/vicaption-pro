"""Hydra training entrypoint for Stage 1 (XE) and Stage 2 (Multi-Sample SCST)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from vicaption.data.adapters import load_canonical_jsonl
from vicaption.data.dataset import ViCaptionDataset, caption_collate_fn
from vicaption.data.tokenizer import load_tokenizer
from vicaption.data.transforms import build_image_transforms
from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.models.encoders import build_encoder
from vicaption.models.lstm_attention import LSTMAttentionDecoder
from vicaption.models.transformer_decoder import ModernTransformerDecoder
from vicaption.training.trainer import CaptionTrainer
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import get_device, seed_worker, set_seed

logger = get_logger("train")


def build_decoder(dec_cfg: dict[str, Any], vocab_size: int, d_enc: int):
    dec_type = str(dec_cfg.get("type", "lstm_attention")).lower()
    if dec_type == "lstm_attention":
        return LSTMAttentionDecoder(
            vocab_size=vocab_size,
            d_enc=d_enc,
            d_embed=int(dec_cfg.get("d_embed", 256)),
            d_hidden=int(dec_cfg.get("d_hidden", 512)),
            d_attn=int(dec_cfg.get("d_attn", 256)),
            dropout=float(dec_cfg.get("dropout", 0.3)),
            use_visual_sentinel=bool(dec_cfg.get("use_visual_sentinel", True)),
        )
    if dec_type == "transformer":
        return ModernTransformerDecoder(
            vocab_size=vocab_size,
            d_model=int(dec_cfg.get("d_model", d_enc)),
            nhead=int(dec_cfg.get("nhead", 8)),
            num_layers=int(dec_cfg.get("num_layers", 4)),
            d_ff=int(dec_cfg.get("d_ff", 768)),
            dropout=float(dec_cfg.get("dropout", 0.1)),
            max_len=int(dec_cfg.get("max_len", 64)),
            arch_variant=str(dec_cfg.get("arch_variant", "modern")),
            weight_tying=bool(dec_cfg.get("weight_tying", True)),
        )
    raise ValueError(f"Unsupported decoder type: {dec_type}")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    plain_cfg: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    set_seed(int(plain_cfg.get("seed", 42)))
    device = get_device(str(plain_cfg.get("device", "auto")))

    data_cfg = plain_cfg["data"]
    model_cfg = plain_cfg["model"]
    train_cfg = plain_cfg["train"]

    if bool(train_cfg.get("fast_dev_run", False)):
        model_cfg["encoder"]["pretrained"] = False
        model_cfg["encoder"]["use_tiny_offline"] = True
        data_cfg["image_size"] = 128
        train_cfg["epochs"] = 2
        train_cfg["max_steps_per_epoch"] = 4
        train_cfg["eval_max_len"] = 12
        train_cfg["scst_max_len"] = 10
        train_cfg["scst_num_samples"] = 3
        train_cfg["freeze_encoder_epochs"] = 1
        data_cfg["batch_size"] = min(int(data_cfg.get("batch_size", 8)), 8)

    data_root = Path(data_cfg["root"])
    train_samples = load_canonical_jsonl(data_root / "train.jsonl")
    val_path = data_root / "val.jsonl"
    val_samples = load_canonical_jsonl(val_path) if val_path.exists() else []

    tok_path = data_cfg.get("tokenizer_path")
    if tok_path:
        tokenizer = load_tokenizer(tok_path)
    else:
        tok_type = str(data_cfg.get("tokenizer_type", "word")).lower()
        default_tok = (
            data_root / "tokenizers" / "word_vocab.json"
            if tok_type == "word"
            else data_root / "tokenizers" / "bpe_tokenizer"
        )
        if not default_tok.exists():
            default_tok = data_root / "tokenizers" / "word_vocab.json"
        tokenizer = load_tokenizer(default_tok)

    enc_cfg = model_cfg["encoder"]
    norm = "clip" if enc_cfg.get("type") == "siglip_clip" else "imagenet"
    image_size = int(data_cfg.get("image_size", 224))
    train_tf = build_image_transforms(
        image_size=image_size,
        is_train=True,
        horizontal_flip=bool(data_cfg.get("horizontal_flip", False)),
        norm=norm,
    )
    val_tf = build_image_transforms(image_size=image_size, is_train=False, norm=norm)

    mode = str(data_cfg.get("mode", "rgb"))
    cache_dir = data_cfg.get("feature_cache_dir")
    # In SCST, each unique image already has all 5 ground-truth refs in batch["raw_captions"], so 5x faster!
    stage_name = str(train_cfg.get("stage", "xe")).lower()
    train_ds = ViCaptionDataset(
        samples=train_samples,
        tokenizer=tokenizer,
        images_root=data_root,
        transform=train_tf,
        max_caption_len=int(data_cfg.get("max_caption_len", 32)),
        mode=mode,  # type: ignore[arg-type]
        feature_cache_dir=cache_dir,
        sample_all_captions=(stage_name != "scst"),
    )
    val_ds = (
        ViCaptionDataset(
            samples=val_samples,
            tokenizer=tokenizer,
            images_root=data_root,
            transform=val_tf,
            max_caption_len=int(data_cfg.get("max_caption_len", 32)),
            mode=mode,  # type: ignore[arg-type]
            feature_cache_dir=cache_dir,
            sample_all_captions=False,
        )
        if val_samples
        else None
    )

    bsz = int(data_cfg.get("batch_size", 16))
    num_workers = int(plain_cfg.get("num_workers", 0))
    use_pin_mem = device.type == "cuda"
    use_persistent = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=bsz,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_mem,
        persistent_workers=use_persistent,
        collate_fn=caption_collate_fn,
        worker_init_fn=seed_worker,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=bsz,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin_mem,
            persistent_workers=use_persistent,
            collate_fn=caption_collate_fn,
        )
        if val_ds is not None
        else None
    )

    encoder = build_encoder(enc_cfg, image_size=image_size)
    decoder = build_decoder(model_cfg["decoder"], vocab_size=tokenizer.vocab_size, d_enc=encoder.d_model)

    idf_path = data_cfg.get("cider_idf_path") or (data_root / "cider_idf_syllable.pkl")
    if Path(idf_path).exists():
        cider_scorer = FastCiderD.load_idf(idf_path)
    else:
        cider_scorer = FastCiderD(mode="syllable").fit_idf([s.captions for s in train_samples])

    output_dir = Path(str(plain_cfg.get("output_dir", "outputs/run")))
    logger.info("Starting %s [stage=%s] on device=%s | vocab=%d", model_cfg["name"], train_cfg["stage"], device, tokenizer.vocab_size)
    trainer = CaptionTrainer(
        encoder=encoder,
        decoder=decoder,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=plain_cfg,
        device=device,
        output_dir=output_dir,
        cider_scorer=cider_scorer,
    )
    result = trainer.train()
    logger.info("Finished training. Best Val CIDEr-D=%.4f | Saved to %s", result["best_val_cider_d"], result["output_dir"])


if __name__ == "__main__":
    main()
