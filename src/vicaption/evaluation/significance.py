"""Statistical significance testing (Paired Bootstrap & Wilcoxon Signed-Rank + 95% CI).

Implements publication-grade NLP/Vision significance testing across Exp-1 -> Exp-5:
- Non-parametric Bootstrap 95% Confidence Intervals for both per-image additive
  metrics (CIDEr-D, ROUGE-L, CLIPScore, PhoBERT BERTScore-F1) AND exact
  corpus-level BLEU-4 (resampling per-image sufficient n-gram statistics).
- Paired Bootstrap Significance Test (two-sided p-value + 95% CI of delta).
- Wilcoxon Signed-Rank Test (`scipy.stats.wilcoxon`) with paired Cohen's d and
  Win / Tie / Loss breakdown.
- Holm-Bonferroni step-down multiple-comparison p-value correction.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import wilcoxon

from vicaption.utils.text_vn import tokenize_for_eval


def _count_ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    m = len(tokens)
    if m < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(m - n + 1))


def _bleu4_sufficient_stats(
    preds: Mapping[str, str],
    refs: Mapping[str, Sequence[str]],
    keys: Sequence[str],
    mode: Literal["syllable", "word"] = "syllable",
) -> dict[str, np.ndarray]:
    """Precompute per-image BLEU-1..4 sufficient statistics for exact vectorized bootstrap."""
    n_items = len(keys)
    clipped = np.zeros((n_items, 4), dtype=np.float64)
    totals = np.zeros((n_items, 4), dtype=np.float64)
    hyp_lens = np.zeros(n_items, dtype=np.float64)
    ref_lens = np.zeros(n_items, dtype=np.float64)

    for idx, k in enumerate(keys):
        hyp = tokenize_for_eval(preds.get(k, ""), mode=mode)
        ref_toks = [tokenize_for_eval(r, mode=mode) for r in refs.get(k, [])]
        if not ref_toks:
            continue
        hlen = len(hyp)
        hyp_lens[idx] = float(hlen)
        closest = min(ref_toks, key=lambda r: (abs(len(r) - hlen), len(r)))
        ref_lens[idx] = float(len(closest))
        for n in range(1, 5):
            h_ng = _count_ngrams(hyp, n)
            max_r: Counter[tuple[str, ...]] = Counter()
            for rt in ref_toks:
                r_ng = _count_ngrams(rt, n)
                for ng, c in r_ng.items():
                    if c > max_r[ng]:
                        max_r[ng] = c
            clipped[idx, n - 1] = float(sum(min(c, max_r.get(ng, 0)) for ng, c in h_ng.items()))
            totals[idx, n - 1] = float(sum(h_ng.values()))
    return {
        "clipped": clipped,
        "totals": totals,
        "hyp_lens": hyp_lens,
        "ref_lens": ref_lens,
    }


def _corpus_bleu4_from_sums(
    clipped_sum: np.ndarray,
    total_sum: np.ndarray,
    hyp_len_sum: np.ndarray,
    ref_len_sum: np.ndarray,
) -> np.ndarray:
    """Vectorized corpus BLEU-4 (0..100 scale) from summed sufficient statistics."""
    # Shapes: clipped_sum (B, 4), total_sum (B, 4), hyp_len_sum (B,), ref_len_sum (B,)
    valid_h = hyp_len_sum > 0.0
    bp = np.where(
        hyp_len_sum > ref_len_sum,
        1.0,
        np.exp(1.0 - ref_len_sum / np.maximum(1.0, hyp_len_sum)),
    )
    valid_ng = np.all((clipped_sum > 0.0) & (total_sum > 0.0), axis=-1)
    safe_clip = np.where(clipped_sum > 0.0, clipped_sum, 1.0)
    safe_tot = np.where(total_sum > 0.0, total_sum, 1.0)
    log_p = np.mean(np.log(safe_clip / safe_tot), axis=-1)
    bleu4 = 100.0 * bp * np.exp(log_p)
    return np.where(valid_h & valid_ng, bleu4, 0.0)


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute non-parametric bootstrap mean, std, and percentile CI for 1D scores."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    if n == 1:
        val = float(arr[0])
        return {"mean": round(val, 4), "std": 0.0, "ci_low": round(val, 4), "ci_high": round(val, 4), "n": 1}

    rng = np.random.default_rng(seed)
    # Chunk bootstrap indexing to keep memory small even for large N x B
    chunk = 1000
    means = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk):
        sz = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(sz, n))
        means[start : start + sz] = arr[idx].mean(axis=1)

    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(means, alpha))
    hi = float(np.quantile(means, 1.0 - alpha))
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(means.std(ddof=1)), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n": n,
    }


def corpus_bleu4_bootstrap_ci(
    preds: Mapping[str, str],
    refs: Mapping[str, Sequence[str]],
    *,
    keys: Sequence[str] | None = None,
    mode: Literal["syllable", "word"] = "syllable",
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute exact corpus-level BLEU-4 with non-parametric bootstrap 95% CI."""
    eval_keys = list(keys) if keys is not None else sorted(refs.keys())
    n = len(eval_keys)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}

    stats = _bleu4_sufficient_stats(preds, refs, eval_keys, mode=mode)
    point = float(
        _corpus_bleu4_from_sums(
            stats["clipped"].sum(axis=0, keepdims=True),
            stats["totals"].sum(axis=0, keepdims=True),
            np.array([stats["hyp_lens"].sum()]),
            np.array([stats["ref_lens"].sum()]),
        )[0]
    )
    if n == 1:
        return {"mean": round(point, 4), "std": 0.0, "ci_low": round(point, 4), "ci_high": round(point, 4), "n": 1}

    rng = np.random.default_rng(seed)
    chunk = 1000
    boot = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk):
        sz = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(sz, n))
        boot[start : start + sz] = _corpus_bleu4_from_sums(
            stats["clipped"][idx].sum(axis=1),
            stats["totals"][idx].sum(axis=1),
            stats["hyp_lens"][idx].sum(axis=1),
            stats["ref_lens"][idx].sum(axis=1),
        )

    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": round(point, 4),
        "std": round(float(boot.std(ddof=1)), 4),
        "ci_low": round(float(np.quantile(boot, alpha)), 4),
        "ci_high": round(float(np.quantile(boot, 1.0 - alpha)), 4),
        "n": n,
    }


def paired_bootstrap_test(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-sided paired bootstrap test comparing model B against baseline model A (delta = B - A)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must have identical shape, got {a.shape} vs {b.shape}")
    n = int(a.size)
    if n == 0:
        return {
            "mean_a": 0.0,
            "mean_b": 0.0,
            "delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "significant_005": False,
            "n": 0,
        }

    diff = b - a
    obs_delta = float(diff.mean())
    if n == 1 or np.allclose(diff, 0.0):
        return {
            "mean_a": round(float(a.mean()), 4),
            "mean_b": round(float(b.mean()), 4),
            "delta": round(obs_delta, 4),
            "ci_low": round(obs_delta, 4),
            "ci_high": round(obs_delta, 4),
            "p_value": 1.0,
            "significant_005": False,
            "n": n,
        }

    rng = np.random.default_rng(seed)
    chunk = 1000
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk):
        sz = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(sz, n))
        boot_deltas[start : start + sz] = diff[idx].mean(axis=1)

    # Shift-centered two-sided bootstrap hypothesis test (Efron & Tibshirani, 1993)
    centered = boot_deltas - obs_delta
    p_val = float((np.sum(np.abs(centered) >= abs(obs_delta)) + 1.0) / (n_resamples + 1.0))
    alpha = (1.0 - confidence) / 2.0
    ci_low = float(np.quantile(boot_deltas, alpha))
    ci_high = float(np.quantile(boot_deltas, 1.0 - alpha))
    return {
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "delta": round(obs_delta, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "p_value": round(min(1.0, p_val), 6),
        "significant_005": bool(p_val < 0.05),
        "n": n,
    }


def paired_bootstrap_corpus_bleu4(
    preds_a: Mapping[str, str],
    preds_b: Mapping[str, str],
    refs: Mapping[str, Sequence[str]],
    *,
    keys: Sequence[str] | None = None,
    mode: Literal["syllable", "word"] = "syllable",
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact paired bootstrap significance test for corpus-level BLEU-4 (Koehn, EMNLP 2004)."""
    eval_keys = list(keys) if keys is not None else sorted(refs.keys())
    n = len(eval_keys)
    if n == 0:
        return {
            "mean_a": 0.0,
            "mean_b": 0.0,
            "delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "significant_005": False,
            "n": 0,
        }

    sa = _bleu4_sufficient_stats(preds_a, refs, eval_keys, mode=mode)
    sb = _bleu4_sufficient_stats(preds_b, refs, eval_keys, mode=mode)
    obs_a = float(
        _corpus_bleu4_from_sums(
            sa["clipped"].sum(axis=0, keepdims=True),
            sa["totals"].sum(axis=0, keepdims=True),
            np.array([sa["hyp_lens"].sum()]),
            np.array([sa["ref_lens"].sum()]),
        )[0]
    )
    obs_b = float(
        _corpus_bleu4_from_sums(
            sb["clipped"].sum(axis=0, keepdims=True),
            sb["totals"].sum(axis=0, keepdims=True),
            np.array([sb["hyp_lens"].sum()]),
            np.array([sb["ref_lens"].sum()]),
        )[0]
    )
    obs_delta = obs_b - obs_a
    if n == 1:
        return {
            "mean_a": round(obs_a, 4),
            "mean_b": round(obs_b, 4),
            "delta": round(obs_delta, 4),
            "ci_low": round(obs_delta, 4),
            "ci_high": round(obs_delta, 4),
            "p_value": 1.0,
            "significant_005": False,
            "n": 1,
        }

    rng = np.random.default_rng(seed)
    chunk = 1000
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk):
        sz = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(sz, n))
        ba = _corpus_bleu4_from_sums(
            sa["clipped"][idx].sum(axis=1),
            sa["totals"][idx].sum(axis=1),
            sa["hyp_lens"][idx].sum(axis=1),
            sa["ref_lens"][idx].sum(axis=1),
        )
        bb = _corpus_bleu4_from_sums(
            sb["clipped"][idx].sum(axis=1),
            sb["totals"][idx].sum(axis=1),
            sb["hyp_lens"][idx].sum(axis=1),
            sb["ref_lens"][idx].sum(axis=1),
        )
        boot_deltas[start : start + sz] = bb - ba

    if np.allclose(boot_deltas, 0.0):
        p_val = 1.0
    else:
        centered = boot_deltas - obs_delta
        p_val = float((np.sum(np.abs(centered) >= abs(obs_delta)) + 1.0) / (n_resamples + 1.0))

    alpha = (1.0 - confidence) / 2.0
    return {
        "mean_a": round(obs_a, 4),
        "mean_b": round(obs_b, 4),
        "delta": round(obs_delta, 4),
        "ci_low": round(float(np.quantile(boot_deltas, alpha)), 4),
        "ci_high": round(float(np.quantile(boot_deltas, 1.0 - alpha)), 4),
        "p_value": round(min(1.0, p_val), 6),
        "significant_005": bool(p_val < 0.05),
        "n": n,
    }


def wilcoxon_signed_rank_test(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    *,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test on paired per-image scores (B vs A)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must have identical shape, got {a.shape} vs {b.shape}")
    n = int(a.size)
    if n == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "significant_005": False,
            "cohens_d": 0.0,
            "wins_b": 0,
            "ties": 0,
            "wins_a": 0,
            "n": 0,
        }

    diff = b - a
    wins_b = int(np.sum(diff > tol))
    wins_a = int(np.sum(diff < -tol))
    ties = int(n - wins_b - wins_a)
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    cohens_d = float(diff.mean() / sd) if sd > 1e-12 else 0.0

    if wins_b + wins_a == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "significant_005": False,
            "cohens_d": 0.0,
            "wins_b": 0,
            "ties": ties,
            "wins_a": 0,
            "n": n,
        }

    # Zero out sub-tolerance floating-point rounding noise so Wilcoxon matches W/T/L ties
    clean_diff = np.where(np.abs(diff) <= tol, 0.0, diff)
    res = wilcoxon(clean_diff, zero_method="wilcox", alternative="two-sided")
    stat_val = float(res.statistic)
    p_val = float(res.pvalue)
    if not math.isfinite(p_val):
        p_val = 1.0
    return {
        "statistic": round(stat_val, 4),
        "p_value": round(min(1.0, max(0.0, p_val)), 6),
        "significant_005": bool(p_val < 0.05),
        "cohens_d": round(cohens_d, 4),
        "wins_b": wins_b,
        "ties": ties,
        "wins_a": wins_a,
        "n": n,
    }


def apply_holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserves original ordering)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def build_default_comparison_pairs(model_order: Sequence[str]) -> list[tuple[str, str, str]]:
    """Construct canonical ablation progression pairs across Exp-1 -> Exp-5."""
    models = list(model_order)
    if len(models) < 2:
        return []

    pairs: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(a: str, b: str, label: str) -> None:
        if a in models and b in models and a != b and (a, b) not in seen:
            pairs.append((a, b, label))
            seen.add((a, b))

    # Adjacent ladder comparisons
    for i in range(len(models) - 1):
        _add(models[i], models[i + 1], f"Step {i + 1}: {models[i]} -> {models[i + 1]}")

    # Key controlled ablation pairs when canonical names exist
    def _find(substr: str) -> str | None:
        for m in models:
            if substr in m:
                return m
        return None

    m1 = _find("exp1")
    m2a = _find("exp2a")
    m3 = _find("exp3")
    m4 = _find("exp4")
    m5 = _find("exp5")
    if m2a and m3:
        _add(m2a, m3, "Encoder Ablation (CNN -> SigLIP-2, same Word Transformer)")
    if m1 and m4:
        _add(m1, m4, "Overall Gain (Exp-1 Baseline -> Exp-4 SigLIP-2 SCST)")
    if m1 and m5:
        _add(m1, m5, "Paradigm Shift (Exp-1 CNN-LSTM -> Exp-5 VLM LoRA)")
    if m3 and m5:
        _add(m3, m5, "Decoder Paradigm (Exp-3 Scratch Transformer -> Exp-5 Qwen2.5 LoRA)")

    return pairs


def compare_experiment_suite(
    model_order: Sequence[str],
    per_image_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    preds_by_model: Mapping[str, Mapping[str, str]] | None = None,
    refs_map: Mapping[str, Sequence[str]] | None = None,
    pairs: Sequence[tuple[str, str, str]] | None = None,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full per-model 95% CIs + paired Bootstrap & Wilcoxon tests across all experiments.

    Args:
        model_order: Ordered list of model names (e.g. Exp-1 .. Exp-5).
        per_image_metrics: `{model_name: {metric_name: {image_id: score}}}`.
        preds_by_model: Optional `{model_name: {image_id: caption}}` for exact corpus BLEU-4 bootstrap.
        refs_map: Optional `{image_id: [ref1, ...]}` paired with `preds_by_model`.
        pairs: Optional explicit list of `(model_a, model_b, description)`.
    """
    models = [m for m in model_order if m in per_image_metrics]
    if not models:
        return {"models": [], "num_images": 0, "n_resamples": n_resamples, "per_model_ci": {}, "pairwise": []}

    # Identify common metric names and exact intersection of image IDs across non-empty metric maps
    metric_names = sorted({met for m in models for met in per_image_metrics[m].keys()})
    common_ids_set: set[str] | None = None
    for m in models:
        for met in metric_names:
            score_map = per_image_metrics[m].get(met)
            if score_map:
                ids = set(score_map.keys())
                common_ids_set = ids if common_ids_set is None else (common_ids_set & ids)
    common_ids = sorted(common_ids_set or set())

    # 1. Per-model 95% Bootstrap CIs
    per_model_ci: dict[str, dict[str, dict[str, float]]] = {}
    for m in models:
        per_model_ci[m] = {}
        for met in metric_names:
            score_map = per_image_metrics[m].get(met)
            if not score_map:
                continue
            eval_k = [k for k in common_ids if k in score_map] or sorted(score_map.keys())
            vals = [score_map[k] for k in eval_k]
            per_model_ci[m][met] = bootstrap_ci(vals, n_resamples=n_resamples, seed=seed)
        if preds_by_model and refs_map and m in preds_by_model:
            eval_keys = [k for k in common_ids if k in refs_map] if common_ids else sorted(refs_map.keys())
            per_model_ci[m]["BLEU-4"] = corpus_bleu4_bootstrap_ci(
                preds_by_model[m],
                refs_map,
                keys=eval_keys,
                mode="syllable",
                n_resamples=n_resamples,
                seed=seed,
            )

    # 2. Pairwise Paired Bootstrap + Wilcoxon Signed-Rank
    comp_pairs = list(pairs) if pairs is not None else build_default_comparison_pairs(models)
    pairwise_rows: list[dict[str, Any]] = []
    for pair_idx, (ma, mb, label) in enumerate(comp_pairs):
        if ma not in per_image_metrics or mb not in per_image_metrics:
            continue
        metrics_res: dict[str, Any] = {}
        for met in metric_names:
            map_a = per_image_metrics[ma].get(met)
            map_b = per_image_metrics[mb].get(met)
            if not map_a or not map_b:
                continue
            shared = [k for k in common_ids if k in map_a and k in map_b]
            if not shared:
                shared = sorted(set(map_a.keys()) & set(map_b.keys()))
            if not shared:
                continue
            va = [map_a[k] for k in shared]
            vb = [map_b[k] for k in shared]
            boot = paired_bootstrap_test(va, vb, n_resamples=n_resamples, seed=seed + pair_idx)
            wilc = wilcoxon_signed_rank_test(va, vb)
            metrics_res[met] = {"bootstrap": boot, "wilcoxon": wilc}

        if preds_by_model and refs_map and ma in preds_by_model and mb in preds_by_model:
            eval_keys = [k for k in common_ids if k in refs_map] if common_ids else sorted(refs_map.keys())
            boot_b4 = paired_bootstrap_corpus_bleu4(
                preds_by_model[ma],
                preds_by_model[mb],
                refs_map,
                keys=eval_keys,
                mode="syllable",
                n_resamples=n_resamples,
                seed=seed + pair_idx,
            )
            metrics_res["BLEU-4"] = {"bootstrap": boot_b4, "wilcoxon": None}

        pairwise_rows.append(
            {
                "model_a": ma,
                "model_b": mb,
                "label": label,
                "metrics": metrics_res,
            }
        )

    # 3. Holm-Bonferroni multiple-comparison adjustment per metric across all pairs
    all_tested_metrics = sorted({met for row in pairwise_rows for met in row["metrics"].keys()})
    for met in all_tested_metrics:
        boot_p = [row["metrics"][met]["bootstrap"]["p_value"] for row in pairwise_rows if met in row["metrics"]]
        boot_adj = apply_holm_bonferroni(boot_p)
        b_i = 0
        for row in pairwise_rows:
            if met in row["metrics"]:
                row["metrics"][met]["bootstrap"]["p_holm"] = boot_adj[b_i]
                row["metrics"][met]["bootstrap"]["significant_holm_005"] = bool(boot_adj[b_i] < 0.05)
                b_i += 1

        wilc_rows = [row for row in pairwise_rows if met in row["metrics"] and row["metrics"][met]["wilcoxon"] is not None]
        if wilc_rows:
            wilc_p = [row["metrics"][met]["wilcoxon"]["p_value"] for row in wilc_rows]
            wilc_adj = apply_holm_bonferroni(wilc_p)
            for row, adj_p in zip(wilc_rows, wilc_adj, strict=True):
                row["metrics"][met]["wilcoxon"]["p_holm"] = adj_p
                row["metrics"][met]["wilcoxon"]["significant_holm_005"] = bool(adj_p < 0.05)

    return {
        "models": models,
        "num_images": len(common_ids),
        "n_resamples": n_resamples,
        "seed": seed,
        "per_model_ci": per_model_ci,
        "pairwise": pairwise_rows,
    }


def _sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def write_significance_markdown(report: Mapping[str, Any], output_path: str | Path) -> Path:
    """Render statistical significance JSON report into a publication-ready Markdown document."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    models: list[str] = list(report.get("models", []))
    per_model_ci: Mapping[str, Any] = report.get("per_model_ci", {})
    pairwise: list[Mapping[str, Any]] = list(report.get("pairwise", []))
    n_imgs = int(report.get("num_images", 0))
    n_boot = int(report.get("n_resamples", 10000))

    preferred_order = ["BLEU-4", "CIDEr-D", "ROUGE-L", "CLIPScore", "RefCLIPScore", "BERTScore-F1"]
    present_metrics = sorted({met for m in models for met in per_model_ci.get(m, {}).keys()})
    ordered_metrics = [m for m in preferred_order if m in present_metrics] + [
        m for m in present_metrics if m not in preferred_order
    ]

    lines: list[str] = [
        "# Statistical Significance Analysis (Bootstrap 95% CI & Wilcoxon Signed-Rank)",
        "",
        f"> **Test Set Size:** `N = {n_imgs}` paired images | **Bootstrap Resamples:** `B = {n_boot:,}` | **Multiple-Comparison Correction:** Holm-Bonferroni (`*` p<0.05, `**` p<0.01, `***` p<0.001, `ns` not significant).",
        "",
        "## 1. Per-Model Point Estimates & 95% Bootstrap Confidence Intervals",
        "",
    ]

    if ordered_metrics:
        header = "| Model | " + " | ".join(f"{met} (95% CI)" for met in ordered_metrics) + " |"
        sep = "| :--- | " + " | ".join("---:" for _ in ordered_metrics) + " |"
        lines.extend([header, sep])
        for m in models:
            cells: list[str] = []
            for met in ordered_metrics:
                ci = per_model_ci.get(m, {}).get(met)
                if ci:
                    cells.append(f"{ci['mean']:.2f} [{ci['ci_low']:.2f}, {ci['ci_high']:.2f}]")
                else:
                    cells.append("N/A")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(
        [
            "## 2. Pairwise Significance Tests (Paired Bootstrap & Wilcoxon Signed-Rank)",
            "",
        ]
    )

    for met in ordered_metrics:
        has_met = any(met in row.get("metrics", {}) for row in pairwise)
        if not has_met:
            continue
        lines.extend(
            [
                f"### Metric: `{met}`",
                "",
                "| Comparison (A → B) | Δ (B − A) | 95% CI of Δ | Bootstrap p (Holm) | Wilcoxon p (Holm) | Cohen's d | W / T / L | Sig (Boot / Wilc) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
            ]
        )
        for row in pairwise:
            m_res = row.get("metrics", {}).get(met)
            if not m_res:
                continue
            b = m_res["bootstrap"]
            w = m_res.get("wilcoxon")
            comp_name = f"`{row['model_a']}` → `{row['model_b']}`"
            delta_str = f"{b['delta']:+.2f}"
            ci_str = f"[{b['ci_low']:+.2f}, {b['ci_high']:+.2f}]"
            bp_holm = float(b.get("p_holm", b["p_value"]))
            bp_str = f"{b['p_value']:.4f} ({bp_holm:.4f})"
            if w is not None:
                wp_holm = float(w.get("p_holm", w["p_value"]))
                wp_str = f"{w['p_value']:.4f} ({wp_holm:.4f})"
                d_str = f"{w['cohens_d']:+.3f}"
                wtl_str = f"{w['wins_b']}/{w['ties']}/{w['wins_a']}"
                sig_str = f"`{_sig_stars(bp_holm)} / {_sig_stars(wp_holm)}`"
            else:
                wp_str = "corpus-only"
                d_str = "—"
                wtl_str = "—"
                sig_str = f"`{_sig_stars(bp_holm)} / —`"
            lines.append(
                f"| {comp_name} | {delta_str} | {ci_str} | {bp_str} | {wp_str} | {d_str} | {wtl_str} | {sig_str} |"
            )
        lines.append("")

    p.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return p
