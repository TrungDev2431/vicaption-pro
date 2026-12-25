"""Unit & integration tests for Gói A: Vietnamese cleaning, Exp-5 LoRA, Tab 4 Top-20, Security, RRF."""

from __future__ import annotations

import io
import json
import stat
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from vicaption.api import main as api_main
from vicaption.api.services import ViCaptionService
from vicaption.contracts.types import CanonicalSample
from vicaption.data.adapters import (
    _extract_captions_from_hf_row,
    clean_canonical_dataset,
    generate_synthetic_demo_dataset,
    load_canonical_jsonl,
    load_coco_style_json,
    save_canonical_jsonl,
)
from vicaption.data.tokenizer import ViWordTokenizer
from vicaption.models.encoders import SigLIPCLIPEncoder
from vicaption.models.vlm_lora_bridge import STYLE_PROMPTS, VLMLoRACaptioner
from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
from vicaption.retrieval.indexer import HybridSearchIndex
from vicaption.retrieval.searcher import HybridImageSearcher
from vicaption.ui.app import _format_qualitative_payload, build_demo
from vicaption.utils.security import (
    UploadSecurityError,
    create_private_temp_file,
    detect_image_magic,
    iter_safe_zip_images,
    parse_cors_origins,
    read_file_bounded,
    sanitize_csv_cell,
    validate_and_load_image,
    validate_zip_member_path,
)
from vicaption.utils.text_vn import (
    count_caption_words,
    detokenize_vietnamese,
    fix_vietnamese_tone_placement,
    is_valid_caption,
    normalize_vietnamese_text,
)


def _make_png_bytes(width: int = 32, height: int = 32, color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_vietnamese_tone_fix_closed_qu_and_open_syllables() -> None:
    # Closed syllables (previously corrupted by blind .replace)
    raw = "cầu thủ mặc áo khóac đứng ngòai sân hòan tòan lọai bỏ sóat bóng hòang hôn"
    fixed = fix_vietnamese_tone_placement(raw)
    assert "khoác" in fixed
    assert "ngoài" in fixed
    assert "hoàn" in fixed
    assert "toàn" in fixed
    assert "loại" in fixed
    assert "soát" in fixed
    assert "hoàng" in fixed
    assert "ngòai" not in fixed and "khóac" not in fixed and "hòan" not in fixed

    # Closed uy syllables + qu- consonant cluster
    fixed_qu = normalize_vietnamese_text("Vận động viên qùy gối khụyu chân cạnh xe búyt đánh qủa bóng")
    assert "quỳ" in fixed_qu
    assert "khuỵu" in fixed_qu
    assert "buýt" in fixed_qu
    assert "quả" in fixed_qu
    assert "qùy" not in fixed_qu and "khụyu" not in fixed_qu and "qủa" not in fixed_qu

    # Open syllables normalize to consistent canonical style including before underscore
    assert normalize_vietnamese_text("Hoà bình toà nhà thuỷ điện hoá học") == "hòa bình tòa nhà thủy điện hóa học"
    assert fix_vietnamese_tone_placement("toà_nhà cao tầng và ngòai_trời") == "tòa_nhà cao tầng và ngoài_trời"

    # Detokenization repairs legacy model outputs automatically
    assert detokenize_vietnamese("người đàn_ông đang qùy ngòai sân .") == "người đàn ông đang quỳ ngoài sân."

    # Uppercase, mixed-case, closed oă, and qu+i syllables
    assert fix_vietnamese_tone_placement("NGÒAI SÂN QÙY GỐI TOÀ NHÀ KHÓAC ÁO KHỤYU CHÂN HÒAN TÒAN") == (
        "NGOÀI SÂN QUỲ GỐI TÒA NHÀ KHOÁC ÁO KHUỴU CHÂN HOÀN TOÀN"
    )
    assert fix_vietnamese_tone_placement("họăc là ngọăc ngòăn qùi xuống") == "hoặc là ngoặc ngoằn quì xuống"


def test_caption_validity_and_clean_canonical_dataset(tmp_path: Path) -> None:
    assert not is_valid_caption("")
    assert not is_valid_caption("ng")
    assert not is_valid_caption("`")
    assert not is_valid_caption("]")
    assert not is_valid_caption("hai từ")
    assert not is_valid_caption("123 456 789")
    assert count_caption_words("một cầu thủ đang chạy .") == 5
    assert is_valid_caption("một cầu thủ đang chạy .")

    # Ingestion adapters filter <3-word garbage captions
    caps, _ = _extract_captions_from_hf_row({"captions": ["ng", "`", "một cầu thủ chạy ngòai sân"]})
    assert caps == ["một cầu thủ chạy ngoài sân"]

    coco_path = tmp_path / "ann.json"
    coco_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
                "annotations": [
                    {"image_id": 1, "caption": "ng"},
                    {"image_id": 1, "caption": "cầu thủ đang qùy ngòai sân"},
                    {"image_id": 2, "caption": "]"},
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_coco_style_json(coco_path, tmp_path, dataset_name="t")
    assert len(loaded) == 1
    assert loaded[0].captions == ["cầu thủ đang quỳ ngoài sân"]

    # End-to-end clean_canonical_dataset
    data_dir = tmp_path / "canon"
    data_dir.mkdir()
    train_samples = [
        CanonicalSample(
            image_id="img_good",
            image_path="images/1.jpg",
            split="train",
            captions=["một cầu thủ đang qùy ngòai sân .", "ng"],
            captions_segmented=["một cầu_thủ đang qùy ngòai sân .", "ng"],
            domain="sports",
        ),
        CanonicalSample(
            image_id="img_garbage",
            image_path="images/2.jpg",
            split="train",
            captions=["`"],
            captions_segmented=["`"],
            domain="sports",
        ),
    ]
    test_samples = [
        CanonicalSample(
            image_id="img_test_ok",
            image_path="images/3.jpg",
            split="test",
            captions=["người đàn ông mặc áo khóac đứng khụyu chân ."],
            captions_segmented=["người đàn_ông mặc áo_khóac đứng khụyu chân ."],
            domain="sports",
        ),
        CanonicalSample(
            image_id="img_test_bad",
            image_path="images/4.jpg",
            split="test",
            captions=["]"],
            captions_segmented=["]"],
            domain="sports",
        ),
    ]
    save_canonical_jsonl(train_samples, data_dir / "train.jsonl")
    save_canonical_jsonl(test_samples, data_dir / "test.jsonl")

    report = clean_canonical_dataset(data_dir, min_words=3, rebuild_artifacts=True, bpe_vocab_size=120)
    assert report["before_images"] == 4
    assert report["after_images"] == 2
    assert len(report["dropped_garbage_captions"]) == 3
    assert len(report["dropped_empty_images"]) == 2
    assert report["fixed_captions"] == 2

    clean_train = load_canonical_jsonl(data_dir / "train.jsonl")
    clean_test = load_canonical_jsonl(data_dir / "test.jsonl")
    assert clean_train[0].captions == ["một cầu thủ đang quỳ ngoài sân ."]
    assert clean_test[0].captions == ["người đàn ông mặc áo khoác đứng khuỵu chân ."]
    assert (data_dir / "tokenizers" / "word_vocab.json").exists()
    assert (data_dir / "tokenizers" / "bpe_tokenizer" / "tokenizer.json").exists()
    assert (data_dir / "cider_idf_syllable.pkl").exists()


def test_vlm_lora_adapter_roundtrip_and_multistyle_api(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_dir = tmp_path / "data"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=6, image_size=96, seed=7)
    save_canonical_jsonl(samples[:4], data_dir / "train.jsonl")
    save_canonical_jsonl(samples[4:6], data_dir / "test.jsonl")
    tok_dir = data_dir / "tokenizers"
    tok_dir.mkdir(parents=True, exist_ok=True)
    word_tok = ViWordTokenizer().fit([c for s in samples for c in s.captions], min_freq=1)
    word_tok.save(tok_dir / "word_vocab.json")

    # Train/save a real offline VLMLoRACaptioner adapter in exp5_siglip_lora_vlm
    adapter_dir = tmp_path / "outputs" / "exp5_siglip_lora_vlm"
    enc = SigLIPCLIPEncoder(pretrained=False, d_model=128, dropout=0.0, image_size=64, use_tiny_offline=True)
    vlm = VLMLoRACaptioner(
        encoder=enc,
        pretrained_lm=False,
        projector_type="mlp2x_gelu",
        num_queries=8,
        offline_vocab_size=word_tok.vocab_size,
    )
    vlm.save_adapter(adapter_dir)

    # Strict reload round-trip (projector + encoder.proj + frozen unused global_proj)
    assert not any(p.requires_grad for p in vlm.encoder.global_proj.parameters())
    assert (adapter_dir / "encoder_proj.safetensors").exists()
    reloaded, _ = VLMLoRACaptioner.from_adapter(
        adapter_dir, device="cpu", local_files_only=True, fallback_tokenizer=word_tok
    )
    assert reloaded.encoder_proj_loaded is True
    for k, orig_t in vlm.projector.state_dict().items():
        assert torch.allclose(orig_t, reloaded.projector.state_dict()[k])
    for k, orig_t in vlm.encoder.proj.state_dict().items():
        assert torch.allclose(orig_t, reloaded.encoder.proj.state_dict()[k])

    # Legacy v3 adapter without encoder_proj.safetensors uses identity fallback safely
    (adapter_dir / "encoder_proj.safetensors").unlink()
    reloaded_legacy, _ = VLMLoRACaptioner.from_adapter(
        adapter_dir, device="cpu", local_files_only=True, fallback_tokenizer=word_tok
    )
    assert reloaded_legacy.encoder_proj_loaded is False
    # Restore encoder_proj.safetensors for service test
    vlm.save_adapter(adapter_dir)

    # Verify generate_prediction runs encoder only once (no duplicate ViT pass)
    enc_calls = {"n": 0}
    orig_enc_fwd = reloaded.encoder.forward

    def _counting_fwd(x: torch.Tensor):
        enc_calls["n"] += 1
        return orig_enc_fwd(x)

    reloaded.encoder.forward = _counting_fwd  # type: ignore[method-assign]
    _ = reloaded.generate_prediction(torch.randn(1, 3, 64, 64), tokenizer=word_tok, max_new_tokens=4)
    assert enc_calls["n"] == 1

    # Wire into ViCaptionService + FastAPI
    svc = ViCaptionService(
        data_dir=data_dir,
        outputs_dir=tmp_path / "outputs",
        search_index_dir=tmp_path / "idx",
        reports_dir=tmp_path / "reports",
        embedder_backend="lightweight_local",
        device="cpu",
        allow_hf_download=False,
    )
    assert svc.has_vlm_adapter() is True
    monkeypatch.setattr(api_main, "_SERVICE", svc)
    client = TestClient(api_main.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["vlm_lora_ready"] is True
    assert "vlm_lora" in r_health.json()["available_models"]
    assert r_health.headers.get("x-content-type-options") == "nosniff"
    assert r_health.headers.get("x-frame-options") == "DENY"

    r_styles = client.get("/api/v1/styles")
    assert r_styles.status_code == 200
    assert len(r_styles.json()["styles"]) == 4

    png_bytes = _make_png_bytes(64, 64)
    for style_id in ("standard", "accessibility", "ecommerce_seo", "detailed"):
        r_cap = client.post(
            "/api/v1/caption",
            files={"file": ("sample.png", png_bytes, "image/png")},
            data={"model_id": "vlm_lora", "style": style_id, "beam_size": "1", "with_tts": "false"},
        )
        assert r_cap.status_code == 200
        body = r_cap.json()
        assert body["model_id"] == "vlm_lora"
        assert body["style"] == style_id
        assert body["style_mode"] == "vlm_lora_prompt"
        assert body["style_prompt"] == STYLE_PROMPTS[style_id]
        assert len(body["tokens"]) == len(body["token_heatmaps"])
        assert r_cap.headers.get("cache-control") == "no-store"
    assert svc.vlm_source() == "trained_lora"


def test_qualitative_top20_best_worst_api_and_ui(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=6, image_size=64, seed=11)
    save_canonical_jsonl(samples[:4], data_dir / "train.jsonl")
    save_canonical_jsonl(samples[4:6], data_dir / "test.jsonl")

    reports_dir = tmp_path / "reports"
    q_dir = reports_dir / "qualitative_samples" / "exp4_siglip_transformer_scst"
    q_dir.mkdir(parents=True, exist_ok=True)
    best_items = [
        {
            "image_id": samples[4].image_id,
            "domain": "sports",
            "cider_d": 450.0 - i,
            "clip_confidence": 81.5,
            "prediction": f"dự đoán tốt {i}",
            "reference": samples[4].captions[0],
            "error_tags": [],
        }
        for i in range(22)
    ]
    worst_items = [
        {
            "image_id": samples[5].image_id,
            "domain": "sports",
            "cider_d": float(i),
            "clip_confidence": 25.0,
            "prediction": f"dự đoán lỗi {i}",
            "reference": samples[5].captions[0],
            "error_tags": ["semantic_mismatch"],
        }
        for i in range(22)
    ]
    (q_dir / "error_analysis.json").write_text(
        json.dumps(
            {
                "num_samples": 453,
                "error_category_counts": {"repetition": 12, "semantic_mismatch": 25},
                "best_samples": best_items,
                "worst_samples": worst_items,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    svc = ViCaptionService(
        data_dir=data_dir,
        outputs_dir=tmp_path / "empty_outputs",
        search_index_dir=tmp_path / "empty_idx",
        reports_dir=reports_dir,
        embedder_backend="lightweight_local",
        device="cpu",
    )
    monkeypatch.setattr(api_main, "_SERVICE", svc)
    client = TestClient(api_main.app)

    r_best = client.get("/api/v1/qualitative", params={"model_name": "exp4_siglip_transformer_scst", "view": "best", "limit": 20})
    assert r_best.status_code == 200
    best_json = r_best.json()
    assert len(best_json["samples"]) == 20
    assert best_json["samples"][0]["rank"] == 1
    assert Path(best_json["samples"][0]["image_path"]).exists()

    r_worst = client.get("/api/v1/qualitative", params={"view": "worst", "limit": 10})
    assert r_worst.status_code == 200
    assert len(r_worst.json()["samples"]) == 10
    assert r_worst.json()["samples"][0]["error_tags"] == ["semantic_mismatch"]

    md, gal, rows = _format_qualitative_payload(svc, "exp4_siglip_transformer_scst", view="worst", limit=20)
    assert "Top-20 Worst" in md
    assert len(gal) == 20
    assert len(rows) == 20

    demo = build_demo(service=svc)
    assert demo is not None


def test_upload_and_zip_security_hardening(tmp_path: Path, monkeypatch) -> None:
    # 1. Direct unit tests for security helpers
    with pytest.raises(UploadSecurityError) as exc_info:
        validate_and_load_image(b"<svg onload=alert(1)></svg>")
    assert exc_info.value.status_code == 415

    with pytest.raises(UploadSecurityError) as exc_info2:
        validate_and_load_image(b"")
    assert exc_info2.value.status_code == 400

    with pytest.raises(UploadSecurityError) as exc_dim:
        validate_and_load_image(_make_png_bytes(128, 128), max_dimension=64)
    assert exc_dim.value.status_code == 400

    for bad_path in ("../etc/passwd.png", "/abs/evil.png", "C:\\evil.png", "dir/../../x.png", "a\x00.png"):
        with pytest.raises(UploadSecurityError):
            validate_zip_member_path(bad_path)

    # Zip Slip archive rejected
    slip_buf = io.BytesIO()
    with zipfile.ZipFile(slip_buf, "w") as zf:
        zf.writestr("../escape.png", _make_png_bytes())
    with pytest.raises(UploadSecurityError):
        iter_safe_zip_images(slip_buf.getvalue())

    # Symlink entry rejected
    sym_buf = io.BytesIO()
    with zipfile.ZipFile(sym_buf, "w") as zf:
        zinfo = zipfile.ZipInfo("link.png")
        zinfo.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zinfo, "/etc/passwd")
    with pytest.raises(UploadSecurityError):
        iter_safe_zip_images(sym_buf.getvalue())

    # ZIP bomb (tiny compressed payload expanding > 2 MiB with high ratio)
    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bomb.png", b"\x00" * (2 * 1024 * 1024))
    with pytest.raises(UploadSecurityError):
        iter_safe_zip_images(bomb_buf.getvalue(), max_compression_ratio=20.0)

    # Too many entries rejected
    many_buf = io.BytesIO()
    tiny_png = _make_png_bytes(8, 8)
    with zipfile.ZipFile(many_buf, "w") as zf:
        for i in range(5):
            zf.writestr(f"img_{i}.png", tiny_png)
    with pytest.raises(UploadSecurityError):
        iter_safe_zip_images(many_buf.getvalue(), max_entries=3)

    # CSV formula injection neutralization & CORS parsing
    assert sanitize_csv_cell("=HYPERLINK(\"http://evil\")").startswith("'")
    assert sanitize_csv_cell("+cmd|' /C calc'!A0").startswith("'")
    assert sanitize_csv_cell("normal_product.png") == "normal_product.png"
    assert "*" not in parse_cors_origins("*, https://example.com")
    assert "https://example.com" in parse_cors_origins("*, https://example.com")

    # 2. FastAPI endpoint rejection checks (415, 400, 413)
    data_dir = tmp_path / "api_data"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=4, image_size=64, seed=9)
    save_canonical_jsonl(samples, data_dir / "train.jsonl")
    svc = ViCaptionService(
        data_dir=data_dir,
        outputs_dir=tmp_path / "empty_out",
        search_index_dir=tmp_path / "empty_idx",
        embedder_backend="lightweight_local",
        device="cpu",
    )
    monkeypatch.setattr(api_main, "_SERVICE", svc)
    client = TestClient(api_main.app)

    r_html = client.post(
        "/api/v1/caption",
        files={"file": ("fake.png", b"<html><script>alert(1)</script></html>", "image/png")},
        data={"model_id": "lstm_attention", "style": "standard"},
    )
    assert r_html.status_code == 415

    r_bad_model = client.post(
        "/api/v1/caption",
        files={"file": ("ok.png", tiny_png, "image/png")},
        data={"model_id": "nonexistent_model", "style": "standard"},
    )
    assert r_bad_model.status_code == 400

    r_bad_voice = client.post(
        "/api/v1/caption",
        files={"file": ("ok.png", tiny_png, "image/png")},
        data={"model_id": "lstm_attention", "style": "standard", "with_tts": "true", "voice": "evil-voice"},
    )
    assert r_bad_voice.status_code == 400

    r_bad_zip = client.post(
        "/api/v1/batch-caption",
        files={"file": ("evil.zip", slip_buf.getvalue(), "application/zip")},
        data={"model_id": "lstm_attention", "style": "ecommerce_seo"},
    )
    assert r_bad_zip.status_code == 400
    assert "traversal" in r_bad_zip.json()["detail"].lower()

    # CSV injection filename inside valid ZIP gets sanitized in output CSV
    csv_inj_zip = io.BytesIO()
    with zipfile.ZipFile(csv_inj_zip, "w") as zf:
        zf.writestr("=cmd.png", tiny_png)
    r_inj = client.post(
        "/api/v1/batch-caption",
        files={"file": ("ok.zip", csv_inj_zip.getvalue(), "application/zip")},
        data={"model_id": "lstm_attention", "style": "ecommerce_seo"},
    )
    assert r_inj.status_code == 200
    assert r_inj.json()["csv_preview"][0]["filename"] == "'=cmd.png"


def test_safe_json_bm25_index_and_rrf_prefetch(tmp_path: Path) -> None:
    data_dir = tmp_path / "idx_data"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=8, image_size=64, seed=3)
    emb = MultilingualVisualTextEmbedder(backend="lightweight_local", dim=128)
    idx = HybridSearchIndex.build_from_samples(samples, data_dir, emb)
    idx_dir = tmp_path / "saved_idx"
    idx.save(idx_dir)
    assert (idx_dir / "bm25_tokens.json").exists()
    assert not (idx_dir / "bm25_tokens.pkl").exists()

    reloaded = HybridSearchIndex.load(idx_dir)
    assert len(reloaded) == 8

    # Hybrid RRF with bounded prefetch returns top-K with sports at rank 1
    searcher_ok = HybridImageSearcher(reloaded, emb)
    hits_ok = searcher_ok.search_by_text("cầu thủ bóng đá sân cỏ", top_k=4, mode="hybrid_rrf", prefetch_limit=5)
    assert len(hits_ok) == 4
    assert hits_ok[0]["domain"] == "sports"

    # Dim mismatch fallback in hybrid_rrf still serves exact BM25 match cleanly without crashing
    reloaded.embeddings = np.zeros((8, 768), dtype=np.float32)
    searcher = HybridImageSearcher(reloaded, emb)
    hits = searcher.search_by_text("cầu thủ bóng đá sân cỏ", top_k=4, mode="hybrid_rrf", prefetch_limit=5)
    assert len(hits) >= 1
    assert hits[0]["domain"] == "sports"


def test_security_magic_formats_bounded_file_and_perceiver_vlm(tmp_path: Path, monkeypatch) -> None:
    # JPEG, WEBP, BMP magic detection & clean decode
    for fmt in ("JPEG", "WEBP", "BMP"):
        buf = io.BytesIO()
        Image.new("RGB", (24, 24), color=(10, 80, 140)).save(buf, format=fmt)
        raw = buf.getvalue()
        assert detect_image_magic(raw) == fmt
        img = validate_and_load_image(raw)
        assert img.mode == "RGB" and img.size == (24, 24)

    # read_file_bounded edge cases: missing, empty, oversized, valid
    with pytest.raises(UploadSecurityError) as exc_missing:
        read_file_bounded(tmp_path / "nope.zip", max_bytes=1024)
    assert exc_missing.value.status_code == 400

    empty_f = tmp_path / "empty.zip"
    empty_f.write_bytes(b"")
    with pytest.raises(UploadSecurityError) as exc_empty:
        read_file_bounded(empty_f, max_bytes=1024)
    assert exc_empty.value.status_code == 400

    big_f = tmp_path / "big.zip"
    big_f.write_bytes(b"A" * 2048)
    with pytest.raises(UploadSecurityError) as exc_big:
        read_file_bounded(big_f, max_bytes=1024)
    assert exc_big.value.status_code == 413

    ok_f = tmp_path / "ok.bin"
    ok_f.write_bytes(b"hello")
    assert read_file_bounded(ok_f, max_bytes=1024) == b"hello"

    # Unique private temp files do not collide
    t1 = create_private_temp_file("vicap_test_", ".tmp")
    t2 = create_private_temp_file("vicap_test_", ".tmp")
    try:
        assert t1 != t2 and t1.exists() and t2.exists()
    finally:
        t1.unlink(missing_ok=True)
        t2.unlink(missing_ok=True)

    # HTTP 413 on oversized upload via monkeypatched MAX_IMAGE_UPLOAD_BYTES
    data_dir = tmp_path / "sdata"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=4, image_size=64, seed=21)
    save_canonical_jsonl(samples, data_dir / "train.jsonl")
    svc = ViCaptionService(
        data_dir=data_dir,
        outputs_dir=tmp_path / "no_out",
        search_index_dir=tmp_path / "no_idx",
        embedder_backend="lightweight_local",
        device="cpu",
    )
    monkeypatch.setattr(api_main, "_SERVICE", svc)
    monkeypatch.setattr(api_main, "MAX_IMAGE_UPLOAD_BYTES", 32)
    client = TestClient(api_main.app)
    r_413 = client.post(
        "/api/v1/caption",
        files={"file": ("big.png", _make_png_bytes(64, 64), "image/png")},
        data={"model_id": "lstm_attention", "style": "standard"},
    )
    assert r_413.status_code == 413

    # PerceiverResampler VLM save/from_adapter round-trip
    tok = ViWordTokenizer().fit([c for s in samples for c in s.captions], min_freq=1)
    enc = SigLIPCLIPEncoder(pretrained=False, d_model=128, dropout=0.0, image_size=64, use_tiny_offline=True)
    vlm_perc = VLMLoRACaptioner(
        encoder=enc,
        pretrained_lm=False,
        projector_type="perceiver",
        num_queries=6,
        offline_vocab_size=tok.vocab_size,
    )
    perc_dir = tmp_path / "perc_adapter"
    vlm_perc.save_adapter(perc_dir)
    reloaded, _ = VLMLoRACaptioner.from_adapter(
        perc_dir, device="cpu", local_files_only=True, fallback_tokenizer=tok
    )
    assert reloaded.projector_type == "perceiver"
    assert reloaded.num_queries == 6
    pred = reloaded.generate_prediction(torch.randn(1, 3, 64, 64), tokenizer=tok, style="accessibility", max_new_tokens=6)
    assert isinstance(pred.caption, str) and len(pred.tokens) == len(pred.token_heatmaps)


def test_security_and_retrieval_adversarial_regressions(tmp_path: Path, monkeypatch) -> None:
    import os

    # 1. Per-member ZIP compression ratio catches non-image padding bypass (~700:1 valid BMP)
    bmp_buf = io.BytesIO()
    Image.new("RGB", (1024, 1024), (128, 128, 128)).save(bmp_buf, format="BMP")
    pad_bmp_zip = io.BytesIO()
    with zipfile.ZipFile(pad_bmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pad.txt", os.urandom(1_000_000))
        zf.writestr("bomb.bmp", bmp_buf.getvalue())
    with pytest.raises(UploadSecurityError) as exc_pad:
        iter_safe_zip_images(pad_bmp_zip.getvalue(), max_compression_ratio=20.0)
    assert exc_pad.value.status_code == 400
    assert "compression ratio" in exc_pad.value.public_message.lower()

    # 2. Total non-image ZIP entries cap blocks 600+ junk .txt DoS
    tiny_png = _make_png_bytes(8, 8)
    junk_zip = io.BytesIO()
    with zipfile.ZipFile(junk_zip, "w") as zf:
        for i in range(600):
            zf.writestr(f"junk_{i}.txt", b"x")
        zf.writestr("ok.png", tiny_png)
    with pytest.raises(UploadSecurityError) as exc_junk:
        iter_safe_zip_images(junk_zip.getvalue(), max_entries=10)
    assert exc_junk.value.status_code == 400

    # 3. Control chars / newlines rejected in ZIP paths & sanitized in CSV cells
    with pytest.raises(UploadSecurityError):
        validate_zip_member_path("good.png\n=1+1.png")
    assert sanitize_csv_cell("\n=HYPERLINK(\"http://evil\")").startswith("'")
    assert "\n" not in sanitize_csv_cell("a.png\n=1+1")

    # 4. Small byte limit formats cleanly (never "0 MiB")
    with pytest.raises(UploadSecurityError) as exc_small:
        validate_and_load_image(tiny_png, max_bytes=32)
    assert "32 bytes" in exc_small.value.public_message
    assert "0 MiB" not in exc_small.value.public_message

    # 5. HybridSearchIndex.load repairs legacy Vietnamese tones and ignores bm25_tokens.pkl (zero pickle RCE)
    data_dir = tmp_path / "ret_data"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=6, image_size=64, seed=4)
    emb = MultilingualVisualTextEmbedder(backend="lightweight_local", dim=64)
    idx = HybridSearchIndex.build_from_samples(samples, data_dir, emb)
    idx_dir = tmp_path / "ret_idx"
    idx.save(idx_dir)

    # Inject legacy old-tone typos into bm25_tokens.json and confirm load() repairs them
    (idx_dir / "bm25_tokens.json").write_text(
        json.dumps([["qùy", "khụyu", "ngòai"], *idx.bm25_tokens[1:]], ensure_ascii=False),
        encoding="utf-8",
    )
    repaired_idx = HybridSearchIndex.load(idx_dir)
    assert repaired_idx.bm25_tokens[0] == ["quỳ", "khuỵu", "ngoài"]
    hits_clean = HybridImageSearcher(repaired_idx, emb).search_by_text("quỳ khuỵu", top_k=3, mode="bm25")
    assert hits_clean[0]["score"] > 0.0

    # Remove bm25_tokens.json and place malicious/corrupt bm25_tokens.pkl -> load() must NOT call pickle.load!
    (idx_dir / "bm25_tokens.json").unlink()
    (idx_dir / "bm25_tokens.pkl").write_bytes(b"NOT_A_VALID_PICKLE_RCE_BAIT")
    safe_rebuilt = HybridSearchIndex.load(idx_dir)
    assert len(safe_rebuilt) == 6

    # 6. Strict prefetch_limit bound holds even when top_k == len(index) (evaluate_retrieval path)
    rng = np.random.default_rng(7)
    n_docs = 60
    mat = rng.standard_normal((n_docs, 16)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=-1, keepdims=True)
    meta = [
        {
            "image_id": f"doc_{i}",
            "image_path": f"{i}.jpg",
            "rel_path": f"{i}.jpg",
            "domain": "sports",
            "generated_caption": f"token_{i} sân bóng",
        }
        for i in range(n_docs)
    ]
    bm25_docs = [[f"token_{i}", "sân", "bóng"] for i in range(n_docs)]
    big_idx = HybridSearchIndex(embeddings=mat, metadata=meta, bm25_tokens=bm25_docs)

    class _NegEmb(MultilingualVisualTextEmbedder):
        def __init__(self) -> None:
            self.backend = "lightweight_local"
            self.model_name = "neg"
            self.dim = 16

        def encode_texts(self, texts: list[str]) -> np.ndarray:
            return -mat[0:1]

    s_pref = HybridImageSearcher(big_idx, _NegEmb())
    full_hits = s_pref.search_by_text("token_0 sân", top_k=n_docs, mode="hybrid_rrf", prefetch_limit=5)
    assert len(full_hits) == n_docs
    doc0 = next(h for h in full_hits if h["image_id"] == "doc_0")
    assert doc0["dense_score"] == 0.0  # doc_0 ranked last in dense -> excluded by prefetch_limit=5!

    # 7. Service isolation, get_model("vlm_lora") guard, offline_demo style_mode, and Gradio allowlists
    svc_empty = ViCaptionService(
        data_dir=tmp_path / "none_data",
        outputs_dir=tmp_path / "none_outputs",
        search_index_dir=tmp_path / "none_idx",
        reports_dir=tmp_path / "none_reports",
        embedder_backend="lightweight_local",
        device="cpu",
        allow_hf_download=False,
    )
    assert svc_empty.list_qualitative_models() == []
    with pytest.raises(ValueError, match="get_vlm_model"):
        svc_empty.get_model("vlm_lora")

    monkeypatch.setattr(api_main, "_SERVICE", svc_empty)
    client = TestClient(api_main.app)
    r_demo = client.post(
        "/api/v1/caption",
        files={"file": ("ok.png", tiny_png, "image/png")},
        data={"model_id": "vlm_lora", "style": "standard"},
    )
    assert r_demo.status_code == 200
    assert r_demo.json()["style_mode"] == "vlm_lora_offline_demo"
    assert r_demo.headers.get("content-security-policy") == "default-src 'none'"

    # Gradio callbacks reject forged voice & model_id
    demo = build_demo(service=svc_empty)
    fn_map = {getattr(fn.fn, "__name__", str(k)): fn.fn for k, fn in demo.fns.items()}
    im_rgb = Image.new("RGB", (32, 32), (10, 20, 30))
    cap_err = fn_map["_caption_action"](im_rgb, "lstm_attention", "standard", 1, 0.35, False, True, "evil-voice")
    assert "voice" in cap_err[1].lower()
    batch_err = fn_map["_batch_zip_fn"](str(tmp_path / "x.zip"), "evil_model")
    assert "model_id" in batch_err[0].lower()


