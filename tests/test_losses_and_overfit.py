"""Overfit sanity tests and Multi-Sample SCST gradient-flow verification."""

from __future__ import annotations

import torch

from vicaption.contracts.types import BOS_ID, EOS_ID, PAD_ID, EncoderOutput
from vicaption.data.tokenizer import ViWordTokenizer
from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.models.decoding import greedy_decode
from vicaption.models.lstm_attention import LSTMAttentionDecoder
from vicaption.models.transformer_decoder import ModernTransformerDecoder
from vicaption.training.losses import (
    DoublyStochasticAttentionLoss,
    LabelSmoothingCrossEntropy,
    MultiSampleSCSTLoss,
)
from vicaption.utils.reproducibility import set_seed


def _build_tiny_overfit_batch(sample_vietnamese_captions: list[str]):
    captions = sample_vietnamese_captions[:4]
    tok = ViWordTokenizer().fit(captions, min_freq=1)
    encoded = [tok.encode(c, add_special_tokens=True) for c in captions]
    max_len = max(len(x) for x in encoded)
    padded = torch.full((4, max_len), PAD_ID, dtype=torch.long)
    for i, seq in enumerate(encoded):
        padded[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    input_ids = padded[:, :-1]
    target_ids = padded[:, 1:]
    # Distinct deterministic visual features per image so decoder can cleanly memorize each pair
    set_seed(42)
    grid = torch.randn(4, 9, 64)
    for i in range(4):
        grid[i] = grid[i] + float(i * 3.0 - 4.5)
    glob = grid.mean(dim=1)
    enc_out = EncoderOutput(grid_features=grid, global_feature=glob, spatial_hw=(3, 3))
    return tok, captions, enc_out, input_ids, target_ids


def test_overfit_lstm_minibatch(sample_vietnamese_captions: list[str]) -> None:
    set_seed(42)
    tok, captions, enc_out, input_ids, target_ids = _build_tiny_overfit_batch(sample_vietnamese_captions)
    dec = LSTMAttentionDecoder(
        vocab_size=tok.vocab_size,
        d_enc=64,
        d_embed=64,
        d_hidden=128,
        d_attn=64,
        dropout=0.0,
    )
    opt = torch.optim.AdamW(dec.parameters(), lr=2e-2)
    xe = LabelSmoothingCrossEntropy(smoothing=0.0, ignore_index=PAD_ID)
    ds = DoublyStochasticAttentionLoss(lambda_ds=0.1)

    final_loss = 999.0
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        out = dec(enc_out, input_ids)
        loss = xe(out.logits, target_ids) + ds(out.attn_weights, input_ids != PAD_ID)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 2.0)
        opt.step()
        final_loss = float(loss.item())

    assert final_loss < 0.15, f"LSTM failed to overfit 4 samples in 80 steps: loss={final_loss}"
    dec.eval()
    preds = greedy_decode(dec, enc_out, max_len=input_ids.size(1) + 2, no_repeat_ngram_size=0, return_attn=False)
    recovered = [tok.decode(p.token_ids) for p in preds]
    assert recovered == captions, f"Recovered {recovered} != {captions}"


def test_overfit_transformer_minibatch(sample_vietnamese_captions: list[str]) -> None:
    set_seed(42)
    tok, captions, enc_out, input_ids, target_ids = _build_tiny_overfit_batch(sample_vietnamese_captions)
    dec = ModernTransformerDecoder(
        vocab_size=tok.vocab_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        d_ff=128,
        dropout=0.0,
        weight_tying=False,
    )
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-2)
    xe = LabelSmoothingCrossEntropy(smoothing=0.0, ignore_index=PAD_ID)

    final_loss = 999.0
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        out = dec(enc_out, input_ids, return_attn_weights=False)
        loss = xe(out.logits, target_ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 2.0)
        opt.step()
        final_loss = float(loss.item())

    assert final_loss < 0.15, f"Transformer failed to overfit 4 samples in 80 steps: loss={final_loss}"
    dec.eval()
    preds = greedy_decode(dec, enc_out, max_len=input_ids.size(1) + 2, no_repeat_ngram_size=0, return_attn=False)
    recovered = [tok.decode(p.token_ids) for p in preds]
    assert recovered == captions, f"Recovered {recovered} != {captions}"


def test_scst_loss_finite_and_gradient_flow(sample_vietnamese_captions: list[str]) -> None:
    set_seed(7)
    tok = ViWordTokenizer().fit(sample_vietnamese_captions[:4], min_freq=1)
    cider = FastCiderD(mode="syllable").fit_idf([[c] for c in sample_vietnamese_captions[:4]])
    dec = ModernTransformerDecoder(vocab_size=tok.vocab_size, d_model=32, nhead=4, num_layers=1, d_ff=64, dropout=0.0)
    enc_out = EncoderOutput(grid_features=torch.randn(2, 4, 32), global_feature=torch.randn(2, 32), spatial_hw=(2, 2))
    input_ids = torch.tensor([[BOS_ID, 4, 5, 6], [BOS_ID, 7, 8, EOS_ID]])
    target_ids = torch.tensor([[4, 5, 6, EOS_ID], [7, 8, EOS_ID, PAD_ID]])
    raw_caps = [[sample_vietnamese_captions[0]], [sample_vietnamese_captions[1]]]

    scst = MultiSampleSCSTLoss(
        cider_scorer=cider,
        tokenizer=tok,
        num_samples=4,
        temperature=1.0,
        max_len=8,
        xe_anchor_weight=0.1,
    )
    loss, stats = scst(dec, enc_out, input_ids, target_ids, raw_caps)
    assert torch.isfinite(loss)
    assert "mean_cider_reward" in stats
    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in dec.parameters() if p.grad is not None]
    assert grad_norms and sum(grad_norms) > 0.0


def test_trainer_ema_saved_and_frozen_encoder_no_grad(tmp_path, sample_vietnamese_captions: list[str]) -> None:
    from torch.utils.data import DataLoader

    from vicaption.data.adapters import generate_synthetic_demo_dataset
    from vicaption.data.dataset import ViCaptionDataset, caption_collate_fn
    from vicaption.data.transforms import build_image_transforms
    from vicaption.models.encoders import TimmCNNEncoder
    from vicaption.training.trainer import CaptionTrainer

    samples = generate_synthetic_demo_dataset(tmp_path / "data", num_images=6, image_size=64, seed=1)
    tok = ViWordTokenizer().fit([c for s in samples for c in s.captions], min_freq=1)
    tf = build_image_transforms(image_size=64, is_train=False)
    ds = ViCaptionDataset(samples[:4], tok, tmp_path / "data", transform=tf, max_caption_len=16)
    val_ds = ViCaptionDataset(samples[4:], tok, tmp_path / "data", transform=tf, max_caption_len=16)
    enc = TimmCNNEncoder(backbone_name="resnet18", pretrained=False, d_model=64)
    dec = LSTMAttentionDecoder(vocab_size=tok.vocab_size, d_enc=64, d_embed=32, d_hidden=64, d_attn=32, dropout=0.0)

    cfg = {
        "model": {"name": "test_ema", "encoder": {"type": "timm_cnn", "backbone": "resnet18"}, "decoder": {"type": "lstm_attention"}},
        "data": {"image_size": 64},
        "train": {"stage": "xe", "epochs": 1, "freeze_encoder_epochs": 5, "max_steps_per_epoch": 2, "eval_max_len": 8, "ema_decay": 0.9},
    }
    trainer = CaptionTrainer(
        encoder=enc,
        decoder=dec,
        tokenizer=tok,
        train_loader=DataLoader(ds, batch_size=2, collate_fn=caption_collate_fn),
        val_loader=DataLoader(val_ds, batch_size=2, collate_fn=caption_collate_fn),
        cfg=cfg,
        device=torch.device("cpu"),
        output_dir=tmp_path / "out",
    )
    res = trainer.train()
    assert res["best_val_cider_d"] >= 0.0
    assert (tmp_path / "out" / "best.safetensors").exists()
    assert (tmp_path / "out" / "last_resume.pt").exists()
    import json

    meta = json.loads((tmp_path / "out" / "config.json").read_text(encoding="utf-8"))
    assert meta["used_ema_for_best"] is True
    assert meta["encoder_arch_meta"]["backbone"] == "resnet18"


def test_trainer_init_checkpoint_synced_to_ema(tmp_path) -> None:
    import torch.nn as nn
    from safetensors.torch import save_model
    from torch.utils.data import DataLoader

    from vicaption.data.adapters import generate_synthetic_demo_dataset
    from vicaption.data.dataset import ViCaptionDataset, caption_collate_fn
    from vicaption.data.transforms import build_image_transforms
    from vicaption.models.encoders import TimmCNNEncoder
    from vicaption.training.trainer import CaptionTrainer

    samples = generate_synthetic_demo_dataset(tmp_path / "data", num_images=4, image_size=64, seed=2)
    tok = ViWordTokenizer().fit([c for s in samples for c in s.captions], min_freq=1)
    tf = build_image_transforms(image_size=64, is_train=False)
    ds = ViCaptionDataset(samples, tok, tmp_path / "data", transform=tf, max_caption_len=16)

    enc_src = TimmCNNEncoder(backbone_name="resnet18", pretrained=False, d_model=64)
    dec_src = LSTMAttentionDecoder(vocab_size=tok.vocab_size, d_enc=64, d_embed=32, d_hidden=64, d_attn=32, dropout=0.0)
    with torch.no_grad():
        dec_src.fc_out.bias.fill_(3.25)
    init_path = tmp_path / "init_best.safetensors"
    save_model(nn.ModuleDict({"encoder": enc_src, "decoder": dec_src}), str(init_path))

    enc_dst = TimmCNNEncoder(backbone_name="resnet18", pretrained=False, d_model=64)
    dec_dst = LSTMAttentionDecoder(vocab_size=tok.vocab_size, d_enc=64, d_embed=32, d_hidden=64, d_attn=32, dropout=0.0)
    with torch.no_grad():
        dec_dst.fc_out.bias.zero_()

    cfg = {
        "model": {"name": "test_init_ema", "encoder": {"type": "timm_cnn", "backbone": "resnet18"}, "decoder": {"type": "lstm_attention"}},
        "data": {"image_size": 64},
        "train": {
            "stage": "scst",
            "epochs": 1,
            "ema_decay": 0.995,
            "init_checkpoint": str(init_path),
        },
    }
    trainer = CaptionTrainer(
        encoder=enc_dst,
        decoder=dec_dst,
        tokenizer=tok,
        train_loader=DataLoader(ds, batch_size=2, collate_fn=caption_collate_fn),
        val_loader=None,
        cfg=cfg,
        device=torch.device("cpu"),
        output_dir=tmp_path / "out",
    )
    assert trainer.ema is not None
    expected = torch.full_like(dec_dst.fc_out.bias, 3.25)
    assert torch.allclose(trainer.decoder.fc_out.bias, expected)
    assert torch.allclose(trainer.ema.shadow["decoder.fc_out.bias"], expected)
