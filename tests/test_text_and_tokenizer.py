"""Unit tests for Vietnamese normalization, segmentation, reproducibility, and tokenizers."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import torch

from vicaption.contracts.types import BOS_ID, EOS_ID, PAD_ID, UNK_ID
from vicaption.data.tokenizer import ViSubwordTokenizer, ViWordTokenizer, load_tokenizer
from vicaption.utils.reproducibility import get_device, resolve_amp_dtype, set_seed
from vicaption.utils.text_vn import (
    detokenize_vietnamese,
    normalize_vietnamese_text,
    segment_vietnamese_words,
    tokenize_for_eval,
)


def test_normalize_vietnamese_nfc_and_tone_style() -> None:
    decomposed = unicodedata.normalize("NFD", "Hoà bình và thuỷ điện trên bãi biển!")
    normalized = normalize_vietnamese_text(decomposed)
    assert normalized == unicodedata.normalize("NFC", normalized)
    assert "hòa" in normalized
    assert "thủy" in normalized
    assert normalized.endswith("!")


def test_segment_and_detokenize_roundtrip() -> None:
    raw = "Một cầu thủ đang chơi bóng đá trên sân cỏ."
    segmented = segment_vietnamese_words(raw)
    assert isinstance(segmented, str) and len(segmented) > 0
    assert "bóng_đá" in segmented or "cầu_thủ" in segmented or "sân_cỏ" in segmented
    restored = detokenize_vietnamese(segmented)
    assert restored == "một cầu thủ đang chơi bóng đá trên sân cỏ."


def test_tokenize_for_eval_syllable_and_word() -> None:
    text = "Người đàn ông đang chạy trên bãi biển!"
    syl_tokens = tokenize_for_eval(text, mode="syllable")
    word_tokens = tokenize_for_eval(text, mode="word")
    assert "đang" in syl_tokens
    assert "!" not in syl_tokens
    assert len(word_tokens) <= len(syl_tokens)
    assert len(word_tokens) > 0


def test_set_seed_determinism_and_device_helpers() -> None:
    set_seed(123)
    a = torch.randn(4, 4)
    set_seed(123)
    b = torch.randn(4, 4)
    assert torch.allclose(a, b)

    dev = get_device("auto")
    assert isinstance(dev, torch.device)
    use_amp, dtype, scaler = resolve_amp_dtype(torch.device("cpu"), "auto")
    assert (use_amp, dtype, scaler) == (False, None, False)


def test_vi_word_tokenizer_roundtrip_and_persistence(
    sample_vietnamese_captions: list[str],
    tmp_path: Path,
) -> None:
    tok = ViWordTokenizer().fit(sample_vietnamese_captions, min_freq=1)
    assert tok.encode("", add_special_tokens=True) == [BOS_ID, EOS_ID]
    sample = sample_vietnamese_captions[0]
    ids = tok.encode(sample, add_special_tokens=True)
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    assert tok.decode(ids) == sample

    # Unknown words map to UNK_ID
    oov_ids = tok.encode("từ_lạ_không_tồn_tại", add_special_tokens=False)
    assert UNK_ID in oov_ids

    save_path = tmp_path / "word_vocab.json"
    tok.save(save_path)
    loaded = load_tokenizer(save_path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.decode(loaded.encode(sample)) == sample
    assert loaded.id_to_token(PAD_ID) == "<pad>"


def test_vi_subword_bpe_tokenizer_roundtrip_and_persistence(
    sample_vietnamese_captions: list[str],
    tmp_path: Path,
) -> None:
    tok = ViSubwordTokenizer.train_bpe(sample_vietnamese_captions, vocab_size=300, min_freq=1)
    sample = sample_vietnamese_captions[3]
    ids = tok.encode(sample, add_special_tokens=True)
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    decoded = tok.decode(ids)
    assert "người phụ nữ" in decoded
    assert "áo dài" in decoded

    save_dir = tmp_path / "bpe_tok"
    tok.save(save_dir)
    loaded = load_tokenizer(save_dir)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.decode(loaded.encode(sample)) == decoded


def test_resolve_amp_dtype_disables_emulated_bf16_on_t4(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (7, 5))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: including_emulation,
    )

    assert resolve_amp_dtype(torch.device("cuda"), "auto") == (True, torch.float16, True)
    assert resolve_amp_dtype(torch.device("cuda"), "bf16") == (True, torch.float16, True)


def test_resolve_amp_dtype_enables_native_bf16_on_ampere(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (8, 0))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: True,
    )

    assert resolve_amp_dtype(torch.device("cuda"), "auto") == (True, torch.bfloat16, False)


def test_set_seed_cudnn_deterministic_default() -> None:
    try:
        set_seed(123)
        if hasattr(torch.backends, "cudnn"):
            assert torch.backends.cudnn.deterministic is False
            assert torch.backends.cudnn.benchmark is True
        set_seed(123, deterministic=True)
        if hasattr(torch.backends, "cudnn"):
            assert torch.backends.cudnn.deterministic is True
            assert torch.backends.cudnn.benchmark is False
    finally:
        set_seed(42, deterministic=False)
