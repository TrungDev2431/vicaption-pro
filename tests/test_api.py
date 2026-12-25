"""End-to-end API & Gradio Studio smoke tests using FastAPI TestClient."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from vicaption.api import main as api_main
from vicaption.api.services import ViCaptionService
from vicaption.data.adapters import generate_synthetic_demo_dataset
from vicaption.ui.app import build_demo


def test_fastapi_endpoints_and_gradio_build(
    tmp_path: Path,
    synthetic_rgb_image_bytes: bytes,
    monkeypatch,
) -> None:
    data_dir = tmp_path / "demo_data"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=8, image_size=96, seed=5)
    from vicaption.data.adapters import save_canonical_jsonl

    save_canonical_jsonl(samples[:4], data_dir / "train.jsonl")
    save_canonical_jsonl(samples[4:6], data_dir / "val.jsonl")
    save_canonical_jsonl(samples[6:8], data_dir / "test.jsonl")

    svc = ViCaptionService(
        data_dir=data_dir,
        outputs_dir=tmp_path / "empty_outputs",
        search_index_dir=tmp_path / "empty_index",
        embedder_backend="lightweight_local",
        device="cpu",
    )
    monkeypatch.setattr(api_main, "_SERVICE", svc)

    client = TestClient(api_main.app)

    # /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["index_size"] == 8

    # /api/v1/caption (first call live, second call cached!)
    r_cap1 = client.post(
        "/api/v1/caption",
        files={"file": ("test.png", synthetic_rgb_image_bytes, "image/png")},
        data={"model_id": "lstm_attention", "style": "standard", "beam_size": "2", "with_tts": "false"},
    )
    assert r_cap1.status_code == 200
    cap1 = r_cap1.json()
    assert cap1["cached"] is False
    assert len(cap1["tokens"]) == len(cap1["token_heatmaps"])

    r_cap2 = client.post(
        "/api/v1/caption",
        files={"file": ("test.png", synthetic_rgb_image_bytes, "image/png")},
        data={"model_id": "lstm_attention", "style": "standard", "beam_size": "2", "with_tts": "false"},
    )
    assert r_cap2.status_code == 200
    assert r_cap2.json()["cached"] is True

    # /api/v1/arena
    r_arena = client.post(
        "/api/v1/arena",
        files={"file": ("test.png", synthetic_rgb_image_bytes, "image/png")},
        data={"beam_size": "1"},
    )
    assert r_arena.status_code == 200
    assert len(r_arena.json()["results"]) == 3

    # /api/v1/search & /api/v1/search-image
    r_search = client.post(
        "/api/v1/search",
        json={"query": "bóng đá trên sân cỏ", "top_k": 4, "mode": "hybrid_rrf"},
    )
    assert r_search.status_code == 200
    assert len(r_search.json()["hits"]) == 4

    r_img_search = client.post(
        "/api/v1/search-image",
        files={"file": ("query.png", synthetic_rgb_image_bytes, "image/png")},
        data={"top_k": "3"},
    )
    assert r_img_search.status_code == 200
    assert len(r_img_search.json()["hits"]) == 3

    # /api/v1/batch-caption
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("prod_1.png", synthetic_rgb_image_bytes)
        zf.writestr("prod_2.png", synthetic_rgb_image_bytes)
    r_batch = client.post(
        "/api/v1/batch-caption",
        files={"file": ("batch.zip", zbuf.getvalue(), "application/zip")},
        data={"model_id": "lstm_attention", "style": "ecommerce_seo"},
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["total_images"] == 2
    assert "alt_text_vi" in r_batch.json()["csv_content"]

    # Gradio 4-tab studio build smoke test
    demo = build_demo(service=svc)
    assert demo is not None


def test_service_loads_bpe_checkpoint_and_remaps_kaggle_search_paths(tmp_path: Path) -> None:
    import json

    import torch.nn as nn
    from safetensors.torch import save_model

    from vicaption.data.adapters import save_canonical_jsonl
    from vicaption.data.tokenizer import ViSubwordTokenizer, ViWordTokenizer
    from vicaption.models.encoders import build_encoder
    from vicaption.models.transformer_decoder import ModernTransformerDecoder
    from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
    from vicaption.retrieval.indexer import HybridSearchIndex

    data_dir = tmp_path / "data"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=6, image_size=64, seed=12)
    save_canonical_jsonl(samples, data_dir / "train.jsonl")
    tok_dir = data_dir / "tokenizers"
    tok_dir.mkdir(parents=True, exist_ok=True)
    all_caps = [c for s in samples for c in s.captions]
    word_tok = ViWordTokenizer().fit(all_caps, min_freq=1)
    word_tok.save(tok_dir / "word_vocab.json")
    bpe_tok = ViSubwordTokenizer.train_bpe(all_caps, vocab_size=240, min_freq=1)
    bpe_tok.save(tok_dir / "bpe_tokenizer")

    # Save a tiny exp2b BPE checkpoint
    ckpt_dir = tmp_path / "outputs" / "exp2b_cnn_transformer_bpe_xe"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    enc = build_encoder({"type": "timm_cnn", "backbone": "resnet18", "pretrained": False, "d_model": 64})
    dec = ModernTransformerDecoder(vocab_size=bpe_tok.vocab_size, d_model=64, nhead=4, num_layers=1, d_ff=128, dropout=0.0)
    save_model(nn.ModuleDict({"encoder": enc, "decoder": dec}), str(ckpt_dir / "best.safetensors"))
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": bpe_tok.vocab_size,
                "model": {
                    "encoder": {"type": "timm_cnn", "backbone": "resnet18", "d_model": 64},
                    "decoder": {"type": "transformer", "d_model": 64, "nhead": 4, "num_layers": 1, "d_ff": 128, "max_len": 64, "arch_variant": "modern", "weight_tying": True},
                },
                "encoder_arch_meta": enc.export_arch_meta(),
                "data": {"image_size": 64, "tokenizer_type": "subword"},
            }
        ),
        encoding="utf-8",
    )

    # Save a search index whose image_path points to a missing Kaggle /tmp path
    idx_dir = tmp_path / "search_index"
    embedder = MultilingualVisualTextEmbedder(backend="lightweight_local", dim=128)
    idx = HybridSearchIndex.build_from_samples(samples, data_dir, embedder)
    idx.save(idx_dir)
    meta_path = idx_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for item in meta["items"]:
        item["image_path"] = f"/tmp/kaggle_missing/{item['rel_path']}"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    svc = ViCaptionService(
        data_dir=data_dir,
        outputs_dir=tmp_path / "outputs",
        search_index_dir=idx_dir,
        embedder_backend="lightweight_local",
        device="cpu",
    )
    assert Path(svc.searcher.index.metadata[0]["image_path"]).exists()
    model = svc.get_model("modern_transformer")
    assert model.tokenizer.vocab_size == bpe_tok.vocab_size
    from PIL import Image

    with Image.open(data_dir / samples[0].image_path) as im:
        pred, cached = svc.predict_caption(im, model_id="modern_transformer", beam_size=1, max_len=8, use_clip_rerank=False)
    assert not cached and isinstance(pred.caption, str)
