"""Unit & integration tests for Gói B (CLIPScore, PhoBERT BERTScore, Bootstrap/Wilcoxon, ONNX INT8)
and Gói C (Multi-domain UIT-ViIC+KTVIC, O(N) pHash dedup, Multi-Style SFT, SigLIP-2 Contrastive,
and Leakage-Free Hybrid Search).

All tests run 100% offline with zero network downloads.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from vicaption.data.adapters import (
    HF_COMBINED_PRESETS,
    generate_synthetic_demo_dataset,
    parse_hf_rows_to_canonical,
    save_canonical_jsonl,
)
from vicaption.data.deduplication import (
    _union_near_duplicates,
    _UnionFind,
    assign_leakage_free_splits,
    hamming_distance_hex,
    verify_zero_leakage,
)
from vicaption.evaluation.metrics import (
    compute_bleu,
    compute_rouge_l,
    compute_rouge_l_per_image,
    write_benchmark_markdown,
)
from vicaption.evaluation.semantic_metrics import (
    MultilingualCLIPScorer,
    PhoBERTScorer,
    _is_gated_or_auth_error,
)
from vicaption.evaluation.significance import (
    apply_holm_bonferroni,
    bootstrap_ci,
    compare_experiment_suite,
    corpus_bleu4_bootstrap_ci,
    paired_bootstrap_corpus_bleu4,
    paired_bootstrap_test,
    wilcoxon_signed_rank_test,
    write_significance_markdown,
)
from vicaption.retrieval.contrastive import (
    build_tiny_offline_siglip,
    compute_retrieval_metrics_from_embeddings,
    configure_contrastive_trainable_params,
    init_log_temperature,
    load_contrastive_delta_into,
    save_contrastive_delta,
    symmetric_infonce_loss,
)
from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
from vicaption.retrieval.indexer import HybridSearchIndex
from vicaption.retrieval.searcher import HybridImageSearcher

# ---------------------------------------------------------------------------
# Gói B Tests: CLIPScore, PhoBERT BERTScore, Bootstrap/Wilcoxon, ONNX INT8
# ---------------------------------------------------------------------------


def test_multilingual_clipscore_and_refclipscore_offline(tmp_path: Path) -> None:
    samples = generate_synthetic_demo_dataset(tmp_path, num_images=8, image_size=64, seed=17)
    emb = MultilingualVisualTextEmbedder(backend="lightweight_local", dim=128)

    encode_calls = {"n": 0}
    orig_encode = emb.encode_images

    def _counting_encode(imgs: list[Image.Image]) -> np.ndarray:
        encode_calls["n"] += len(imgs)
        return orig_encode(imgs)

    emb.encode_images = _counting_encode  # type: ignore[method-assign]

    scorer = MultilingualCLIPScorer(embedder=emb, batch_size=4)
    img_paths = {s.image_id: tmp_path / s.image_path for s in samples}
    refs = {s.image_id: s.captions for s in samples}
    good_preds = {s.image_id: s.captions[0] for s in samples}
    bad_preds = {s.image_id: "xyzzy không liên quan hoàn toàn" for s in samples}

    res_good = scorer.score(good_preds, img_paths, refs=refs)
    res_bad = scorer.score(bad_preds, img_paths, refs=refs)

    # Images encoded strictly once across two model evaluations via cache
    assert encode_calls["n"] == len(samples)
    assert set(res_good["per_image"].keys()) == set(img_paths.keys())
    assert res_good["CLIPScore"] > res_bad["CLIPScore"]
    assert res_good["RefCLIPScore"] is not None
    assert res_good["RefCLIPScore"] > (res_bad["RefCLIPScore"] or 0.0)

    # Empty input edge case
    empty_res = scorer.score({}, {}, refs={})
    assert empty_res["CLIPScore"] == 0.0
    assert empty_res["per_image"] == {}


def test_phobert_bertscore_segmentation_and_multiref_offline() -> None:
    seen_segmented: list[str] = []

    def _mock_token_encoder(seg_texts: list[str]) -> list[np.ndarray]:
        seen_segmented.extend(seg_texts)
        vocab = {"cầu_thủ": 0, "đang": 1, "chơi": 2, "bóng_đá": 3, "trên": 4, "sân_cỏ": 5, "con": 6, "mèo": 7}
        out: list[np.ndarray] = []
        for s in seg_texts:
            toks = s.split()
            if not toks:
                out.append(np.zeros((0, 8), dtype=np.float32))
                continue
            mat = np.zeros((len(toks), 8), dtype=np.float32)
            for i, tok in enumerate(toks):
                idx = vocab.get(tok, abs(hash(tok)) % 8)
                mat[i, idx] = 1.0
            out.append(mat)
        return out

    scorer = PhoBERTScorer(model_name="mock-phobert", token_embed_fn=_mock_token_encoder)
    refs = {
        "img1": ["cầu thủ đang chơi bóng đá trên sân cỏ", "một người đứng"],
        "img2": ["con mèo đang ngồi"],
    }
    exact_preds = {
        "img1": "Cầu thủ đang chơi bóng đá trên sân cỏ.",
        "img2": "con mèo đang ngồi",
    }
    res_exact = scorer.score(exact_preds, refs)
    assert res_exact["BERTScore-F1"] == 100.0
    assert res_exact["BERTScore-P"] == 100.0
    assert res_exact["BERTScore-R"] == 100.0
    assert set(res_exact["per_image_f1"].keys()) == {"img1", "img2"}
    # Confirm Vietnamese compound word segmentation occurred prior to encoding
    assert any("_" in t for t in seen_segmented)

    # Empty prediction returns 0.0 cleanly (no division by zero)
    res_empty = scorer.score({"img1": "", "img2": ""}, refs)
    assert res_empty["BERTScore-F1"] == 0.0

    # Gated error detection helper
    assert _is_gated_or_auth_error(RuntimeError("403 Client Error: Cannot access gated repo"))
    assert not _is_gated_or_auth_error(ValueError("unrelated error"))


def test_bootstrap_wilcoxon_holm_and_markdown_report(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n = 60
    a = rng.normal(120.0, 15.0, size=n)
    b = a + rng.normal(12.0, 4.0, size=n)  # strong consistent improvement

    ci_a = bootstrap_ci(a, n_resamples=1000, seed=42)
    assert ci_a["ci_low"] <= ci_a["mean"] <= ci_a["ci_high"]
    assert ci_a["n"] == n

    # Edge cases: empty & single element
    assert bootstrap_ci([], n_resamples=100)["n"] == 0
    assert bootstrap_ci([42.0], n_resamples=100)["ci_low"] == 42.0

    boot_diff = paired_bootstrap_test(a, b, n_resamples=2000, seed=42)
    assert boot_diff["delta"] > 8.0
    assert boot_diff["ci_low"] > 0.0
    assert boot_diff["p_value"] < 0.01
    assert boot_diff["significant_005"] is True

    wilc = wilcoxon_signed_rank_test(a, b)
    assert wilc["p_value"] < 0.01
    assert wilc["significant_005"] is True
    assert wilc["wins_b"] > wilc["wins_a"]
    assert wilc["cohens_d"] > 0.5

    # Identical arrays: zero diffs handled cleanly without ValueError
    wilc_tie = wilcoxon_signed_rank_test(a, a)
    assert wilc_tie["p_value"] == 1.0
    assert wilc_tie["ties"] == n
    boot_tie = paired_bootstrap_test(a, a, n_resamples=500)
    assert boot_tie["p_value"] == 1.0

    with pytest.raises(ValueError):
        wilcoxon_signed_rank_test(a[:10], b[:5])

    # Holm-Bonferroni correction
    adj = apply_holm_bonferroni([0.001, 0.04, 0.02, 0.5])
    assert adj[0] == pytest.approx(0.004, abs=1e-6)
    assert adj[2] == pytest.approx(0.06, abs=1e-6)
    assert adj[1] == pytest.approx(0.08, abs=1e-6)
    assert adj[3] == pytest.approx(0.5, abs=1e-6)

    # Corpus BLEU-4 bootstrap parity with compute_bleu
    refs = {f"i{i}": ["một cầu thủ đang chơi bóng đá trên sân cỏ xanh"] for i in range(25)}
    preds_a = {f"i{i}": "một cầu thủ đang chơi trên sân" for i in range(25)}
    preds_b = {f"i{i}": "một cầu thủ đang chơi bóng đá trên sân cỏ xanh" for i in range(25)}
    exact_b4 = compute_bleu(preds_b, refs, mode="syllable")["BLEU-4"]
    ci_b4 = corpus_bleu4_bootstrap_ci(preds_b, refs, n_resamples=500, seed=42)
    assert ci_b4["mean"] == pytest.approx(exact_b4, abs=0.05)

    p_b4 = paired_bootstrap_corpus_bleu4(preds_a, preds_b, refs, n_resamples=500, seed=42)
    assert p_b4["delta"] > 20.0
    assert p_b4["p_value"] < 0.05

    # ROUGE-L per-image parity with corpus mean
    mean_r, per_r = compute_rouge_l_per_image(preds_a, refs, mode="syllable")
    assert mean_r == compute_rouge_l(preds_a, refs, mode="syllable")
    assert len(per_r) == 25

    # Full experiment suite + Markdown rendering
    ids = [f"i{i}" for i in range(25)]
    per_img_suite = {
        "exp1_cnn_lstm_attn_xe": {"CIDEr-D": {k: float(100 + i % 5) for i, k in enumerate(ids)}},
        "exp4_siglip_transformer_scst": {"CIDEr-D": {k: float(125 + i % 5) for i, k in enumerate(ids)}},
    }
    report = compare_experiment_suite(
        model_order=["exp1_cnn_lstm_attn_xe", "exp4_siglip_transformer_scst"],
        per_image_metrics=per_img_suite,
        preds_by_model={"exp1_cnn_lstm_attn_xe": preds_a, "exp4_siglip_transformer_scst": preds_b},
        refs_map=refs,
        n_resamples=500,
        seed=42,
    )
    assert report["num_images"] == 25
    assert len(report["pairwise"]) == 1
    sig_md = write_significance_markdown(report, tmp_path / "significance_report.md")
    md_text = sig_md.read_text(encoding="utf-8")
    assert "95% Bootstrap Confidence Intervals" in md_text
    assert "Wilcoxon p (Holm)" in md_text

    # Extended benchmark markdown with semantic columns
    bench_md = write_benchmark_markdown(
        [
            {
                "model_name": "exp4_siglip_transformer_scst",
                "metrics": {
                    "syllable": {"BLEU-1": 75.0, "BLEU-2": 65.0, "BLEU-3": 56.0, "BLEU-4": 49.9, "CIDEr-D": 137.7, "ROUGE-L": 67.0, "Div-1": 1.7, "Div-2": 4.1},
                    "word": {"BLEU-1": 70.8, "BLEU-4": 39.7, "CIDEr-D": 112.6, "ROUGE-L": 61.5},
                },
                "semantic": {"CLIPScore": 42.5, "RefCLIPScore": 58.1, "BERTScore-F1": 78.9},
                "latency_ms": 183.5,
                "params_str": "98.08M",
            }
        ],
        tmp_path / "benchmark_results.md",
    )
    bench_txt = bench_md.read_text(encoding="utf-8")
    assert "CLIPScore" in bench_txt and "BERTScore-F1" in bench_txt and "78.90" in bench_txt


def test_onnx_export_int8_and_benchmark_offline(tmp_path: Path) -> None:
    out_dir = tmp_path / "onnx_test"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/export_onnx.py",
            "--backbone",
            "resnet18",
            "--d_model",
            "64",
            "--image_size",
            "64",
            "--no_pretrained",
            "--warmup_runs",
            "1",
            "--benchmark_runs",
            "2",
            "--output_dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"export_onnx failed: {proc.stdout}\n{proc.stderr}"
    assert (out_dir / "encoder.onnx").exists()
    assert (out_dir / "encoder_int8.onnx").exists()
    assert (out_dir / "onnx_benchmark.md").exists()

    rep = json.loads((out_dir / "onnx_export_report.json").read_text(encoding="utf-8"))
    assert rep["int8_size_mb"] is not None
    assert rep["int8_size_mb"] < rep["fp32_size_mb"]
    assert rep["fp32_cosine_grid"] > 0.999
    assert rep["benchmark"]["onnx_int8"]["mean_ms"] > 0.0
    assert rep["int8_quality_status"] in {"pass_high_fidelity", "degraded_outlier_sensitive"}


# ---------------------------------------------------------------------------
# Gói C Tests: Multi-Domain, O(N) pHash Dedup, Multi-Style SFT, Contrastive, Leakage-Free Search
# ---------------------------------------------------------------------------


def test_multidomain_uit_viic_ktvic_no_filename_collision_and_pigeonhole_dedup(tmp_path: Path) -> None:
    assert "uit_viic_ktvic" in HF_COMBINED_PRESETS
    assert HF_COMBINED_PRESETS["uit_viic_ktvic"] == ["uit_viic", "ktvic"]

    img_a = Image.new("RGB", (64, 64), color=(20, 140, 40))
    ImageDraw.Draw(img_a).ellipse([10, 10, 50, 50], fill=(240, 240, 240))
    img_b = Image.new("RGB", (64, 64), color=(190, 80, 40))
    ImageDraw.Draw(img_b).rectangle([5, 25, 58, 55], fill=(40, 120, 220))

    shared_dir = tmp_path / "combined"
    uit = parse_hf_rows_to_canonical(
        [{"image_uid": "000000000001", "image": img_a, "caption_vi": ["một cầu thủ đang đá bóng trên sân cỏ"]}],
        output_dir=shared_dir,
        dataset_name="uit_viic",
        domain="sports",
        split_name="train",
    )
    ktv = parse_hf_rows_to_canonical(
        [{"image_uid": "000000000001", "image": img_b, "caption_vi": ["ba chiếc thuyền đang di chuyển trên dòng sông"]}],
        output_dir=shared_dir,
        dataset_name="ktvic",
        domain="general",
        split_name="train",
    )
    assert uit[0].image_id != ktv[0].image_id
    assert uit[0].image_path != ktv[0].image_path
    assert (shared_dir / uit[0].image_path).exists()
    assert (shared_dir / ktv[0].image_path).exists()
    # Both saved files remain visually distinct (zero overwrite)
    with Image.open(shared_dir / uit[0].image_path) as pa, Image.open(shared_dir / ktv[0].image_path) as pb:
        assert not np.allclose(np.asarray(pa, dtype=np.float32), np.asarray(pb, dtype=np.float32))

    # Verify Pigeonhole multi-band near-duplicate finder matches brute force 100%
    rng = np.random.default_rng(7)
    base_ints = [int(rng.integers(0, 1 << 63)) for _ in range(120)]
    # Plant near-duplicates at Hamming distances 1, 2, 3, 4
    planted = [base_ints[0] ^ 0b1, base_ints[1] ^ 0b101, base_ints[2] ^ 0b10101, base_ints[3] ^ 0b1010101]
    all_hashes = [f"{v:016x}" for v in [*base_ints, *planted]]
    by_exact = {h: [i] for i, h in enumerate(all_hashes)}

    uf_fast = _UnionFind(len(all_hashes))
    _union_near_duplicates(all_hashes, by_exact, uf_fast, hamming_threshold=4)

    uf_brute = _UnionFind(len(all_hashes))
    for i in range(len(all_hashes)):
        for j in range(i + 1, len(all_hashes)):
            if hamming_distance_hex(all_hashes[i], all_hashes[j]) <= 4:
                uf_brute.union(i, j)

    for i in range(len(all_hashes)):
        for j in range(i + 1, len(all_hashes)):
            assert (uf_fast.find(i) == uf_fast.find(j)) == (uf_brute.find(i) == uf_brute.find(j))

    # Domain-stratified leakage-free splits across 2 domains
    synth_dir = tmp_path / "strat"
    synth = generate_synthetic_demo_dataset(synth_dir, num_images=24, image_size=64, seed=5)
    for idx, s in enumerate(synth):
        s.domain = "sports" if idx % 2 == 0 else "general"
    splits = assign_leakage_free_splits(synth, synth_dir, ratios=(0.75, 0.125, 0.125), hamming_threshold=4, seed=42)
    ok, leak = verify_zero_leakage(splits, synth_dir)
    assert ok, f"Leakage detected: {leak}"
    for sp_name in ("train", "val", "test"):
        doms = {s.domain for s in splits[sp_name]}
        assert doms == {"sports", "general"}, f"Missing domain in {sp_name}: {doms}"


def test_multistyle_vlm_sft_fast_dev_run_saves_encoder_proj(tmp_path: Path) -> None:
    data_dir = tmp_path / "vlm_data"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=10, image_size=64, seed=13)
    save_canonical_jsonl(samples[:7], data_dir / "train.jsonl")
    save_canonical_jsonl(samples[7:], data_dir / "test.jsonl")

    # Unit-check grounded multi-style builder directly
    sys.path.insert(0, str(Path("scripts").resolve()))
    from train_vlm_lora import _format_seo_alt_text, build_multistyle_sft_pairs

    seo_raw = "có một cái logo xuất hiện ở trên biển hiệu"
    seo_out = _format_seo_alt_text([seo_raw])
    assert seo_out.startswith("Ảnh:"), seo_out
    assert seo_out.lower() != seo_raw.lower()
    assert "cái logo xuất hiện ở trên biển hiệu" in seo_out.lower()

    ktvic_sample = type(
        "_Sample",
        (),
        {
            "image_path": samples[0].image_path,
            "captions": [
                seo_raw,
                "đây là hình ảnh mặt trước một cửa hàng có biển hiệu màu đỏ",
            ],
        },
    )()
    ktvic_pairs = build_multistyle_sft_pairs([ktvic_sample], data_dir, multi_style=True, max_standard_per_image=1)
    assert len(ktvic_pairs) == 4
    assert len({target for _, _, target in ktvic_pairs}) == 4

    pairs = build_multistyle_sft_pairs(samples[:2], data_dir, multi_style=True, max_standard_per_image=2)
    assert len(pairs) == 10  # 2 images * (2 standard + 1 acc + 1 seo + 1 detailed)
    prompts_seen = {p[1] for p in pairs}
    assert len(prompts_seen) == 4

    out_dir = tmp_path / "exp5_out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/train_vlm_lora.py",
            "--data_dir",
            str(data_dir),
            "--output_dir",
            str(out_dir),
            "--fast_dev_run",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"train_vlm_lora failed: {proc.stdout}\n{proc.stderr}"
    assert (out_dir / "encoder_proj.safetensors").exists()
    assert (out_dir / "projector.safetensors").exists()
    assert (out_dir / "lora_adapter").is_dir()
    assert (out_dir / "predictions.json").exists()
    assert (out_dir / "multistyle_samples.json").exists()
    cfg = json.loads((out_dir / "vlm_config.json").read_text(encoding="utf-8"))
    assert cfg["has_encoder_proj"] is True
    assert cfg["multi_style_sft"] is True
    assert len(cfg["trained_styles"]) == 4


def test_siglip_contrastive_training_delta_roundtrip_and_cli(tmp_path: Path) -> None:
    # 1. Parameter freezing + InfoNCE gradient flow + compact delta roundtrip
    model, _ = build_tiny_offline_siglip(image_size=64, vocab_size=128, hidden_size=32)
    stats = configure_contrastive_trainable_params(model, unfreeze_vision_layers=1, unfreeze_text_layers=1)
    assert 0 < stats["trainable"] < stats["total"]
    # Text embedding table MUST remain frozen to prevent OOM & vocab overfitting
    for name, p in model.named_parameters():
        if "text_model.embeddings" in name:
            assert p.requires_grad is False

    log_temp = init_log_temperature(20.0)
    im_e = torch.randn(4, 32, requires_grad=True)
    tx_e = torch.randn(4, 32, requires_grad=True)
    loss = symmetric_infonce_loss(im_e, tx_e, log_temp, label_smoothing=0.05)
    loss.backward()
    assert torch.isfinite(loss)
    assert im_e.grad is not None and tx_e.grad is not None and log_temp.grad is not None

    # Retrieval metrics helper sanity check: perfect diagonal embeddings -> 100% R@1
    eye = np.eye(6, dtype=np.float32)
    m_perf = compute_retrieval_metrics_from_embeddings(eye, eye)
    assert m_perf["R@1"] == 100.0 and m_perf["MedianRank"] == 1.0

    delta_dir = tmp_path / "delta"
    save_contrastive_delta(model, delta_dir, meta={"base_model": "tiny"}, dtype=torch.float32)
    assert (delta_dir / "contrastive_delta.safetensors").exists()
    assert (delta_dir / "contrastive_config.json").exists()

    model2, _ = build_tiny_offline_siglip(image_size=64, vocab_size=128, hidden_size=32)
    n_loaded = load_contrastive_delta_into(model2, delta_dir)
    assert n_loaded > 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert torch.allclose(p, model2.state_dict()[name])

    # 2. End-to-end offline CLI smoke test
    data_dir = tmp_path / "cont_data"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=12, image_size=64, seed=19)
    save_canonical_jsonl(samples[:8], data_dir / "train.jsonl")
    save_canonical_jsonl(samples[8:10], data_dir / "val.jsonl")
    save_canonical_jsonl(samples[10:], data_dir / "test.jsonl")

    cli_out = tmp_path / "siglip_cont_out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/finetune_siglip_retrieval.py",
            "--data_dir",
            str(data_dir),
            "--output_dir",
            str(cli_out),
            "--fast_dev_run",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"finetune_siglip_retrieval failed: {proc.stdout}\n{proc.stderr}"
    assert (cli_out / "contrastive_delta.safetensors").exists()
    ev = json.loads((cli_out / "contrastive_eval.json").read_text(encoding="utf-8"))
    assert "test_before" in ev and "test_after" in ev and len(ev["history"]) == 2


def test_leakage_free_hybrid_search_excludes_ground_truth_and_tunes_on_val(tmp_path: Path) -> None:
    data_dir = tmp_path / "search_data"
    samples = generate_synthetic_demo_dataset(data_dir, num_images=12, image_size=64, seed=23)
    # Plant a unique canary keyword strictly inside ground-truth caption of sample 0
    secret_tok = "canaribimatkhongduocrolo"
    samples[0].captions[0] = f"{secret_tok} cầu thủ đá bóng trên sân"

    emb = MultilingualVisualTextEmbedder(backend="lightweight_local", dim=64)

    # generated_only without generated_captions MUST raise ValueError (fail-closed anti-leakage guard)
    with pytest.raises(ValueError, match="generated_captions"):
        HybridSearchIndex.build_from_samples(
            samples, data_dir, emb, generated_captions=None, bm25_source="generated_only"
        )

    gen_caps = {s.image_id: f"mô tả sinh tự động cho miền {s.domain} số {i}" for i, s in enumerate(samples)}
    idx = HybridSearchIndex.build_from_samples(
        samples, data_dir, emb, generated_captions=gen_caps, bm25_source="generated_only"
    )
    assert idx.leakage_free is True
    assert idx.bm25_source == "generated_only"
    # Ground-truth secret token MUST NOT appear anywhere in BM25 index!
    assert all(secret_tok not in doc for doc in idx.bm25_tokens)

    searcher = HybridImageSearcher(idx, emb)
    bm25_hits = searcher.search_by_text(secret_tok, top_k=5, mode="bm25")
    assert all(h["score"] == 0.0 for h in bm25_hits)

    # Tune RRF strictly on val subset, save, reload, and confirm recommended_rrf persisted
    val_subset = samples[6:9]
    test_subset = samples[9:]
    best_rrf = searcher.tune_rrf_weights(val_subset, allowed_image_ids={s.image_id for s in val_subset})
    assert "dense_weight" in best_rrf and "bm25_weight" in best_rrf and "rrf_k" in best_rrf

    idx_dir = tmp_path / "idx_saved"
    idx.save(idx_dir)
    reloaded = HybridSearchIndex.load(idx_dir)
    assert reloaded.leakage_free is True
    assert reloaded.bm25_source == "generated_only"
    assert reloaded.recommended_rrf == best_rrf

    reloaded_searcher = HybridImageSearcher(reloaded, emb)
    scoped_eval = reloaded_searcher.evaluate_retrieval(
        test_subset, allowed_image_ids={s.image_id for s in test_subset}
    )
    assert "dense" in scoped_eval and "bm25" in scoped_eval and "hybrid_rrf" in scoped_eval
    assert "MRR" in scoped_eval["hybrid_rrf"]


def test_adversarial_regressions_semantic_stats_contrastive_and_search(tmp_path: Path) -> None:
    """Regression suite covering edge cases discovered in adversarial review."""
    from vicaption.data.tokenizer import ViWordTokenizer
    from vicaption.evaluation.semantic_metrics import _greedy_token_bertscore

    # 1. Collapsed / zero / NaN embeddings must NEVER receive R@1 = 100.0%
    const_e = np.ones((10, 16), dtype=np.float32) / 4.0
    zero_e = np.zeros((10, 16), dtype=np.float32)
    nan_e = np.full((10, 16), np.nan, dtype=np.float32)
    for bad in (const_e, zero_e, nan_e):
        m_bad = compute_retrieval_metrics_from_embeddings(bad, bad)
        assert m_bad["R@1"] == 0.0
        assert m_bad["MedianRank"] == 10.0

    # 2. _greedy_token_bertscore must stay strictly bounded in [0, 1] for opposite-sign cosines
    c_neg = np.array([[0.0, -0.9, 0.43589], [0.0, 0.3001, 0.9539]], dtype=np.float32)
    r_neg = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    p_v, r_v, f1_v = _greedy_token_bertscore(c_neg, r_neg)
    assert 0.0 <= p_v <= 1.0 and 0.0 <= r_v <= 1.0 and f1_v == 0.0

    # 3. MultilingualCLIPScorer must score empty predictions strictly 0.0 (never as "ảnh")
    class _ConstantPosEmbedder(MultilingualVisualTextEmbedder):
        def __init__(self) -> None:
            super().__init__(backend="lightweight_local", dim=8)

        def encode_images(self, images: list[Image.Image], batch_size: int = 64) -> np.ndarray:
            v = np.ones((len(images), 8), dtype=np.float32) / np.sqrt(8.0)
            return v

        def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
            v = np.ones((len(texts), 8), dtype=np.float32) / np.sqrt(8.0)
            return v

    img_p = tmp_path / "one.jpg"
    Image.new("RGB", (32, 32), (10, 120, 40)).save(img_p)
    pos_scorer = MultilingualCLIPScorer(embedder=_ConstantPosEmbedder())
    empty_pred_res = pos_scorer.score({"k1": ""}, {"k1": img_p}, refs={"k1": ["cầu thủ đá bóng"]})
    assert empty_pred_res["CLIPScore"] == 0.0
    assert empty_pred_res["RefCLIPScore"] == 0.0
    non_empty_res = pos_scorer.score({"k1": "cầu thủ"}, {"k1": img_p}, refs={"k1": ["cầu thủ đá bóng"]})
    assert non_empty_res["CLIPScore"] > 100.0
    assert (non_empty_res["RefCLIPScore"] or 0.0) > 50.0

    # 4. Wilcoxon must ignore sub-tolerance float noise (e.g. 0.1 + 0.2 - 0.3 = 5.55e-17)
    w_eps = wilcoxon_signed_rank_test([0.3] * 10, [0.5] + [0.1 + 0.2] * 9)
    assert w_eps["wins_b"] == 1 and w_eps["ties"] == 9 and w_eps["wins_a"] == 0
    assert w_eps["p_value"] == 1.0 and w_eps["significant_005"] is False

    # 5. compare_experiment_suite must not wipe out valid metrics when another metric dict is empty
    suite = compare_experiment_suite(
        ["m1", "m2"],
        {
            "m1": {"CIDEr-D": {"a": 100.0, "b": 120.0}, "CLIPScore": {}},
            "m2": {"CIDEr-D": {"a": 115.0, "b": 135.0}, "CLIPScore": {}},
        },
        n_resamples=100,
    )
    assert suite["num_images"] == 2
    assert suite["per_model_ci"]["m1"]["CIDEr-D"]["mean"] == pytest.approx(110.0)
    md_out = write_significance_markdown(suite, tmp_path / "sig_dual.md").read_text(encoding="utf-8")
    assert "Sig (Boot / Wilc)" in md_out

    # 6. Precomputed HybridImageSearcher.evaluate_retrieval matches search_by_text 100% exactly
    search_dir = tmp_path / "parity_search"
    samples = generate_synthetic_demo_dataset(search_dir, num_images=16, image_size=64, seed=31)
    emb = MultilingualVisualTextEmbedder(backend="lightweight_local", dim=64)
    gen_caps = {s.image_id: s.captions[0] for s in samples}
    idx = HybridSearchIndex.build_from_samples(
        samples, search_dir, emb, generated_captions=gen_caps, bm25_source="generated_only"
    )
    searcher = HybridImageSearcher(idx, emb)
    fast_eval = searcher.evaluate_retrieval(samples)
    # Compute reference directly via search_by_text
    for mode in ("dense", "bm25", "hybrid_rrf"):
        ref_ranks: list[int] = []
        for s in samples:
            hits = searcher.search_by_text(s.captions[0], top_k=len(samples), mode=mode)  # type: ignore[arg-type]
            rk = len(samples)
            for pos, h in enumerate(hits, start=1):
                if h["image_id"] == s.image_id:
                    rk = pos
                    break
            ref_ranks.append(rk)
        n = float(len(ref_ranks))
        assert fast_eval[mode]["R@1"] == round(100.0 * sum(1 for r in ref_ranks if r <= 1) / n, 2)
        assert fast_eval[mode]["R@5"] == round(100.0 * sum(1 for r in ref_ranks if r <= 5) / n, 2)
        assert fast_eval[mode]["MRR"] == round(100.0 * float(np.mean([1.0 / float(r) for r in ref_ranks])), 2)

    # 7. _VLMCaptionDataset must preserve EOS token even when truncated by max_len
    sys.path.insert(0, str(Path("scripts").resolve()))
    from train_vlm_lora import _VLMCaptionDataset

    from vicaption.data.transforms import build_image_transforms

    tok = ViWordTokenizer().fit([c for s in samples for c in s.captions], min_freq=1)
    ds = _VLMCaptionDataset(
        samples=samples[:2],
        images_root=search_dir,
        transform=build_image_transforms(image_size=64, is_train=False, norm="clip"),
        tokenizer=tok,
        max_len=10,
        is_hf_tok=False,
        multi_style=True,
    )
    for item_i in range(len(ds)):
        row = ds[item_i]
        assert int(row["input_ids"].size(0)) <= 10
        assert int(row["input_ids"][-1].item()) == 2  # EOS_ID preserved!
        assert int(row["labels"][-1].item()) == 2

    # 8. build_search_index._resolve_tokenizer_for_ckpt picks vocab-matching sibling tokenizer
    from build_search_index import _resolve_tokenizer_for_ckpt

    root_tok = tmp_path / "tok_test"
    ckpt_d = root_tok / "outputs" / "exp4"
    ckpt_d.mkdir(parents=True)
    sib_tok_dir = root_tok / "tokenizers"
    data_tok_dir = tmp_path / "other_data" / "tokenizers"
    tok_match = ViWordTokenizer().fit(["cầu thủ đá bóng trên sân cỏ xanh"], min_freq=1)
    tok_other = ViWordTokenizer().fit(["con mèo đen"], min_freq=1)
    assert tok_match.vocab_size != tok_other.vocab_size
    tok_match.save(sib_tok_dir / "word_vocab.json")
    tok_other.save(data_tok_dir / "word_vocab.json")
    resolved = _resolve_tokenizer_for_ckpt(
        ckpt_dir=ckpt_d,
        data_dir=tmp_path / "other_data",
        tok_type="word",
        expected_vocab_size=tok_match.vocab_size,
    )
    assert resolved.vocab_size == tok_match.vocab_size

    # 9. Stratified split with 3 samples/domain (24 synthetic imgs across 8 domains) must keep non-empty test split
    small_strat = tmp_path / "small_strat_24"
    s24 = generate_synthetic_demo_dataset(small_strat, num_images=24, image_size=64, seed=42)
    sp24 = assign_leakage_free_splits(s24, small_strat, ratios=(0.75, 0.125, 0.125), hamming_threshold=4, seed=42)
    assert len(sp24["train"]) > 0 and len(sp24["val"]) > 0 and len(sp24["test"]) > 0
    ok24, leak24 = verify_zero_leakage(sp24, small_strat)
    assert ok24, f"Leakage in 24-img stratified split: {leak24}"
