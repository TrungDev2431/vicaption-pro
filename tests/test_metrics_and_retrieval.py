"""Unit tests for Vietnamese metrics (BLEU/CIDEr-D/ROUGE-L), Attention XAI, and Hybrid Search."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from vicaption.data.adapters import generate_synthetic_demo_dataset
from vicaption.evaluation.attention_viz import render_attention_overlay, render_token_grid
from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.evaluation.error_analysis import run_error_analysis
from vicaption.evaluation.metrics import compute_bleu, compute_rouge_l, evaluate_all
from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
from vicaption.retrieval.indexer import HybridSearchIndex
from vicaption.retrieval.searcher import HybridImageSearcher


def test_metrics_exact_vietnamese_match_and_unicode() -> None:
    refs = {
        "img1": ["một cầu thủ đang chơi bóng đá trên sân cỏ"],
        "img2": ["một chú chó màu trắng đang chạy trên bãi biển"],
    }
    preds = {
        "img1": "Một cầu thủ đang chơi bóng đá trên sân cỏ.",
        "img2": "một chú chó màu trắng đang chạy trên bãi biển",
    }
    bleu = compute_bleu(preds, refs, mode="syllable")
    assert bleu["BLEU-1"] == 100.0
    assert bleu["BLEU-4"] == 100.0
    assert compute_rouge_l(preds, refs, mode="syllable") == 100.0

    # Ensure FastCiderD IDF roundtrip & positive score
    cider = FastCiderD(mode="syllable").fit_idf(list(refs.values()))
    all_res = evaluate_all(preds, refs, cider_syl=cider)
    assert all_res["syllable"]["CIDEr-D"] > 0.0
    assert all_res["word"]["BLEU-4"] == 100.0
    assert all_res["syllable"]["Div-1"] > 0.0


def test_attention_viz_and_error_analysis(tmp_path: Path) -> None:
    samples = generate_synthetic_demo_dataset(tmp_path, num_images=8, image_size=96, seed=3)
    with Image.open(tmp_path / samples[0].image_path) as im:
        overlay = render_attention_overlay(im, [[0.1, 0.9], [0.2, 0.4]])
        assert overlay.size == im.size
        assert overlay.mode == "RGB"
        grid_img = render_token_grid(
            im,
            tokens=["cầu thủ", "bóng đá"],
            token_heatmaps=[[[0.1, 0.9], [0.2, 0.4]], [[0.8, 0.1], [0.3, 0.2]]],
            save_path=tmp_path / "grid.png",
        )
        assert grid_img.mode == "RGB"
        assert (tmp_path / "grid.png").exists()

    cider = FastCiderD(mode="syllable").fit_idf([s.captions for s in samples])
    preds = {s.image_id: ("bóng bóng bóng bóng" if i == 0 else s.captions[0]) for i, s in enumerate(samples)}
    summary = run_error_analysis(samples, preds, cider, output_dir=tmp_path / "err", top_k=4)
    assert summary["num_samples"] == 8
    assert summary["error_category_counts"].get("repetition", 0) >= 1
    assert (tmp_path / "err" / "qualitative_report.md").exists()


def test_retrieval_hybrid_rrf_and_persistence(tmp_path: Path) -> None:
    samples = generate_synthetic_demo_dataset(tmp_path, num_images=16, image_size=96, seed=9)
    embedder = MultilingualVisualTextEmbedder(backend="lightweight_local", dim=128)
    idx = HybridSearchIndex.build_from_samples(samples, images_root=tmp_path, embedder=embedder)
    assert len(idx) == 16
    norms = np.linalg.norm(idx.embeddings, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    index_dir = tmp_path / "search_idx"
    idx.save(index_dir)
    loaded_idx = HybridSearchIndex.load(index_dir)
    assert len(loaded_idx) == 16

    searcher = HybridImageSearcher(loaded_idx, embedder)
    for mode in ("dense", "bm25", "hybrid_rrf"):
        hits = searcher.search_by_text("cầu thủ đang chơi bóng đá trên sân cỏ", top_k=5, mode=mode)  # type: ignore[arg-type]
        assert len(hits) == 5
        assert hits[0]["score"] >= hits[-1]["score"]

    # Reverse image-to-image search returns the identical image as Rank 1
    with Image.open(tmp_path / samples[2].image_path) as im:
        rev_hits = searcher.search_by_image(im, top_k=3)
    assert rev_hits[0]["image_id"] == samples[2].image_id

    # Evaluate Recall@K
    eval_metrics = searcher.evaluate_retrieval(samples[:6])
    assert "hybrid_rrf" in eval_metrics and "dense" in eval_metrics
    assert eval_metrics["hybrid_rrf"]["R@10"] >= 0.0


def test_embedder_unwrap_feature_tensor_compat() -> None:
    from types import SimpleNamespace

    import torch

    from vicaption.retrieval.embedder import _unwrap_feature_tensor

    t = torch.randn(2, 16)
    assert torch.equal(_unwrap_feature_tensor(t), t)
    pooled = torch.randn(2, 16)
    assert torch.equal(_unwrap_feature_tensor(SimpleNamespace(pooler_output=pooled)), pooled)
    lhs = torch.randn(2, 4, 16)
    assert torch.allclose(_unwrap_feature_tensor(SimpleNamespace(last_hidden_state=lhs)), lhs.mean(dim=1))


def test_hybrid_rrf_ignores_zero_bm25_and_dense_tiebreak(tmp_path: Path) -> None:
    samples = generate_synthetic_demo_dataset(tmp_path, num_images=12, image_size=96, seed=11)
    embedder = MultilingualVisualTextEmbedder(backend="lightweight_local", dim=128)
    idx = HybridSearchIndex.build_from_samples(samples, images_root=tmp_path, embedder=embedder)
    searcher = HybridImageSearcher(idx, embedder)

    oov_query = "xyzzyquxkhongtontai"
    dense_hits = searcher.search_by_text(oov_query, top_k=5, mode="dense")
    hybrid_hits = searcher.search_by_text(oov_query, top_k=5, mode="hybrid_rrf")
    assert all(h["bm25_score"] == 0.0 for h in hybrid_hits)
    assert hybrid_hits[0]["image_id"] == dense_hits[0]["image_id"]
