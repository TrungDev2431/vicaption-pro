"""Model architecture tests: LSTM-Attention, Modern Transformer, Causal Mask, KV-Cache, SigLIP, LoRA."""

from __future__ import annotations

import torch

from vicaption.contracts.types import BOS_ID, EOS_ID, EncoderOutput
from vicaption.data.tokenizer import ViWordTokenizer
from vicaption.models.captioner import ViCaptioner
from vicaption.models.decoding import beam_search_decode, clip_rerank_candidates, greedy_decode
from vicaption.models.encoders import SigLIPCLIPEncoder, TimmCNNEncoder, ViTEncoder
from vicaption.models.lstm_attention import LSTMAttentionDecoder
from vicaption.models.transformer_decoder import ModernTransformerDecoder
from vicaption.models.vlm_lora_bridge import VLMLoRACaptioner


def _make_dummy_enc(bsz: int = 2, h: int = 4, w: int = 4, d_model: int = 64) -> EncoderOutput:
    return EncoderOutput(
        grid_features=torch.randn(bsz, h * w, d_model),
        global_feature=torch.randn(bsz, d_model),
        spatial_hw=(h, w),
    )


def test_lstm_encoder_decoder_shapes_and_attention_normalization() -> None:
    enc = TimmCNNEncoder(backbone_name="resnet18", pretrained=False, d_model=64)
    dec = LSTMAttentionDecoder(vocab_size=50, d_enc=64, d_embed=32, d_hidden=64, d_attn=32)
    images = torch.randn(2, 3, 128, 128)
    enc_out = enc(images)
    assert enc_out.grid_features.shape == (2, enc_out.spatial_hw[0] * enc_out.spatial_hw[1], 64)
    assert enc_out.global_feature.shape == (2, 64)

    input_ids = torch.tensor([[BOS_ID, 4, 5, 6], [BOS_ID, 7, 8, 9]], dtype=torch.long)
    out = dec(enc_out, input_ids)
    assert out.logits.shape == (2, 4, 50)
    assert out.attn_weights.shape == (2, 4, enc_out.grid_features.size(1))
    assert torch.allclose(out.attn_weights.sum(dim=-1), torch.ones(2, 4), atol=1e-5)

    # Verify step() matches forward() under eval mode
    enc.eval()
    dec.eval()
    with torch.no_grad():
        full_out = dec(enc_out, input_ids)
        state = dec.init_state(enc_out)
        step_logits = []
        for t in range(input_ids.size(1)):
            lt, state, _ = dec.step(input_ids[:, t], state, enc_out)
            step_logits.append(lt)
        stacked = torch.stack(step_logits, dim=1)
    assert torch.allclose(full_out.logits, stacked, atol=1e-5)


def test_vit_encoder_shapes() -> None:
    enc = ViTEncoder(
        backbone_name="vit_tiny_patch16_224",
        pretrained=False,
        d_model=64,
        image_size=128,
    )
    out = enc(torch.randn(2, 3, 128, 128))
    h, w = out.spatial_hw
    assert out.grid_features.shape == (2, h * w, 64)
    assert out.global_feature.shape == (2, 64)


def test_transformer_causal_mask_no_future_leakage() -> None:
    torch.manual_seed(0)
    dec = ModernTransformerDecoder(
        vocab_size=60,
        d_model=64,
        nhead=4,
        num_layers=2,
        d_ff=128,
        dropout=0.0,
        arch_variant="modern",
    )
    dec.eval()
    enc_out = _make_dummy_enc(bsz=2, h=4, w=4, d_model=64)
    seq_a = torch.tensor([[BOS_ID, 4, 5, 6, 7, 8], [BOS_ID, 9, 10, 11, 12, 13]])
    seq_b = seq_a.clone()
    seq_b[:, 4:] = torch.tensor([[40, 41], [42, 43]])

    with torch.no_grad():
        out_a = dec(enc_out, seq_a, use_cache=False, return_attn_weights=True)
        out_b = dec(enc_out, seq_b, use_cache=False, return_attn_weights=True)

    assert torch.allclose(out_a.attn_weights.sum(dim=-1), torch.ones(2, 6), atol=1e-5)
    diff = (out_a.logits[:, :4, :] - out_b.logits[:, :4, :]).abs().max().item()
    assert diff < 1e-5, f"Future token leaked into past logits! max diff={diff}"


def test_transformer_kv_cache_exact_parity() -> None:
    torch.manual_seed(1)
    dec = ModernTransformerDecoder(
        vocab_size=60,
        d_model=64,
        nhead=4,
        num_layers=2,
        d_ff=128,
        dropout=0.0,
        arch_variant="modern",
    )
    dec.eval()
    enc_out = _make_dummy_enc(bsz=2, h=4, w=4, d_model=64)
    seq = torch.tensor([[BOS_ID, 5, 12, 7, 22, 9], [BOS_ID, 8, 4, 15, 6, 11]])

    with torch.no_grad():
        full_out = dec(enc_out, seq, use_cache=False, return_attn_weights=False)
        state = dec.init_state(enc_out)
        step_logits = []
        for t in range(seq.size(1)):
            lt, state, _ = dec.step(seq[:, t], state, enc_out, return_attn_weights=False)
            step_logits.append(lt)
        cached_logits = torch.stack(step_logits, dim=1)

    max_diff = (full_out.logits - cached_logits).abs().max().item()
    assert max_diff < 1e-4, f"KV-cache parity mismatch: max_diff={max_diff}"

    # Verify greedy_decode runs cleanly with KV-cache
    preds = greedy_decode(dec, enc_out, max_len=8, no_repeat_ngram_size=3, return_attn=True)
    assert len(preds) == 2
    assert len(preds[0].attn_steps) == len(preds[0].token_ids)


def test_transformer_beam_search_and_captioner_heatmaps(
    sample_vietnamese_captions: list[str],
) -> None:
    tok = ViWordTokenizer().fit(sample_vietnamese_captions, min_freq=1)
    enc = TimmCNNEncoder(backbone_name="resnet18", pretrained=False, d_model=64)
    dec = ModernTransformerDecoder(
        vocab_size=tok.vocab_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        d_ff=128,
        dropout=0.0,
    )
    captioner = ViCaptioner(encoder=enc, decoder=dec, tokenizer=tok, model_id="test_tf")
    images = torch.randn(2, 3, 128, 128)
    preds = captioner.generate(images, strategy="beam", beam_size=3, max_len=8, no_repeat_ngram_size=3)
    assert len(preds) == 2
    for p in preds:
        assert len(p.token_heatmaps) == len(p.tokens)
        assert p.latency_ms >= 0.0
        assert 0.0 <= p.clip_confidence <= 100.0

    # Verify no-repeat trigram blocking & CLIP reranking helper
    enc_out = enc(images[:1])
    beams = beam_search_decode(dec, enc_out, beam_size=3, max_len=10, no_repeat_ngram_size=3)
    assert len(beams) == 1 and len(beams[0]) >= 1
    img_emb = torch.tensor([1.0, 0.0, 0.0, 0.0])

    def mock_text_emb(texts: list[str]) -> torch.Tensor:
        out = []
        for idx, _ in enumerate(texts):
            v = [0.1, 1.0, 0.0, 0.0] if idx == 0 else [1.0, 0.0, 0.0, 0.0]
            t = torch.tensor(v, dtype=torch.float32)
            out.append(t / t.norm())
        return torch.stack(out, dim=0)

    reranked = clip_rerank_candidates(
        image_embed=img_emb,
        candidates=beams[0],
        decode_fn=lambda ids: tok.decode(ids),
        text_embed_fn=mock_text_emb,
        beta=0.9,
    )
    if len(reranked) >= 2:
        assert reranked[0].clip_score >= reranked[1].clip_score


def test_siglip_encoder_and_vlm_lora_bridge() -> None:
    siglip = SigLIPCLIPEncoder(pretrained=False, d_model=64, image_size=64, patch_size=16)
    images = torch.randn(2, 3, 64, 64)
    enc_out = siglip(images)
    assert enc_out.grid_features.shape == (2, 16, 64)
    assert enc_out.spatial_hw == (4, 4)

    vlm = VLMLoRACaptioner(
        encoder=siglip,
        pretrained_lm=False,
        projector_type="perceiver",
        num_queries=8,
        lora_r=4,
        lora_alpha=8,
        offline_vocab_size=128,
    )
    stats = vlm.parameter_stats()
    assert 0 < stats["trainable"] < stats["total"]

    input_ids = torch.tensor([[BOS_ID, 5, 6, 7], [BOS_ID, 8, 9, EOS_ID]], dtype=torch.long)
    out = vlm(images=images, input_ids=input_ids, labels=input_ids)
    assert torch.isfinite(out["loss"])
    assert out["logits"].shape == (2, 4, 128)
    assert out["resampler_attn"].shape == (2, 8, 16)

    # Test generation & lightweight adapter save
    import tempfile
    from pathlib import Path

    class _DummyTok:
        eos_token_id = EOS_ID
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [4, 5, 6]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"w{i}" for i in ids)

    caps = vlm.generate_captions(images, tokenizer=_DummyTok(), max_new_tokens=5, eos_token_id=EOS_ID)
    assert len(caps) == 2 and all(isinstance(c, str) for c in caps)

    with tempfile.TemporaryDirectory() as td:
        saved = vlm.save_adapter(Path(td) / "vlm_out")
        assert (saved / "projector.safetensors").exists()
        assert (saved / "vlm_config.json").exists()
        assert (saved / "lora_adapter").is_dir()


def test_strict_checkpoint_reload_parity_and_arch_meta(tmp_path) -> None:
    import torch.nn as nn
    from safetensors.torch import load_file, save_model

    from vicaption.models.encoders import build_encoder

    # 1. SigLIP encoder exact offline reconstruction via export_arch_meta()
    siglip_orig = SigLIPCLIPEncoder(pretrained=False, d_model=64, image_size=64, patch_size=16)
    dec_orig = ModernTransformerDecoder(vocab_size=50, d_model=64, nhead=4, num_layers=2, d_ff=128, dropout=0.0)
    bundle_orig = nn.ModuleDict({"encoder": siglip_orig, "decoder": dec_orig}).eval()
    ckpt_path = tmp_path / "best.safetensors"
    save_model(bundle_orig, str(ckpt_path))

    arch_meta = siglip_orig.export_arch_meta()
    arch_meta["pretrained"] = False
    siglip_rebuilt = build_encoder(arch_meta, image_size=64)
    dec_rebuilt = ModernTransformerDecoder(vocab_size=50, d_model=64, nhead=4, num_layers=2, d_ff=128, dropout=0.0)
    bundle_rebuilt = nn.ModuleDict({"encoder": siglip_rebuilt, "decoder": dec_rebuilt}).eval()

    from vicaption.models.captioner import load_state_dict_tied_strict

    state = load_file(str(ckpt_path))
    load_state_dict_tied_strict(bundle_rebuilt, state)

    x_img = torch.randn(1, 3, 64, 64)
    x_ids = torch.tensor([[BOS_ID, 4, 5]], dtype=torch.long)
    with torch.no_grad():
        out_orig = bundle_orig["decoder"](bundle_orig["encoder"](x_img), x_ids)
        out_rebuilt = bundle_rebuilt["decoder"](bundle_rebuilt["encoder"](x_img), x_ids)
    assert torch.allclose(out_orig.logits, out_rebuilt.logits, atol=1e-6)

    # 2. Verify build_encoder does NOT silently replace backbone when use_tiny_offline=False
    cnn = build_encoder({"type": "timm_cnn", "backbone": "resnet18", "fallback_backbone": "nonexistent_x", "pretrained": False, "use_tiny_offline": False, "d_model": 64})
    assert cnn.export_arch_meta()["backbone"] == "resnet18"


def test_timm_cnn_encoder_cudnn_engine_fallback() -> None:
    enc = TimmCNNEncoder(backbone_name="resnet18", pretrained=False, d_model=64)
    orig_backbone = enc.backbone
    calls = {"count": 0}

    def _flaky_forward(x: torch.Tensor):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("GET was unable to find an engine to execute this computation")
        return orig_backbone(x)

    orig_enabled = torch.backends.cudnn.enabled
    try:
        torch.backends.cudnn.enabled = True
        enc._run_backbone = _flaky_forward  # type: ignore[method-assign]
        out = enc(torch.randn(1, 3, 64, 64))
        assert out.grid_features.shape[0] == 1
        assert calls["count"] == 2
        assert torch.backends.cudnn.enabled is False
    finally:
        torch.backends.cudnn.enabled = orig_enabled
