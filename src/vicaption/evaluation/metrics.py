"""Pure-Python UTF-8 evaluation metrics for Vietnamese Image Captioning.

Includes BLEU-1..4, CIDEr-D (FastCiderD), ROUGE-L, optional METEOR (Java UTF-8 guarded),
vocabulary diversity Div-1/Div-2, and optional CLIPScore, reported in both
`syllable` (COCO international) and `word` (Vietnamese UIT-ViIC/KTVIC) modes.
"""

from __future__ import annotations

import math
import os
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.utils.text_vn import tokenize_for_eval


def _count_ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    m = len(tokens)
    if m < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(m - n + 1))


def compute_bleu(
    preds: Mapping[str, str],
    refs: Mapping[str, Sequence[str]],
    mode: Literal["syllable", "word"] = "syllable",
    max_n: int = 4,
) -> dict[str, float]:
    """Compute corpus-level BLEU-1..4 (0..100 scale) using exact Papineni brevity penalty."""
    keys = sorted(refs.keys())
    if not keys:
        return {f"BLEU-{k}": 0.0 for k in range(1, max_n + 1)}

    clipped_hits = [0.0 for _ in range(max_n)]
    total_counts = [0.0 for _ in range(max_n)]
    hyp_total_len = 0
    ref_closest_len = 0

    for k in keys:
        hyp_toks = tokenize_for_eval(preds.get(k, ""), mode=mode)
        ref_toks_list = [tokenize_for_eval(r, mode=mode) for r in refs[k]]
        if not ref_toks_list:
            continue

        hyp_len = len(hyp_toks)
        hyp_total_len += hyp_len
        closest_ref = min(ref_toks_list, key=lambda r: (abs(len(r) - hyp_len), len(r)))
        ref_closest_len += len(closest_ref)

        for n in range(1, max_n + 1):
            h_ng = _count_ngrams(hyp_toks, n)
            max_ref_ng: Counter[tuple[str, ...]] = Counter()
            for r_toks in ref_toks_list:
                r_ng = _count_ngrams(r_toks, n)
                for ng, c in r_ng.items():
                    if c > max_ref_ng[ng]:
                        max_ref_ng[ng] = c
            for ng, c in h_ng.items():
                clipped_hits[n - 1] += min(c, max_ref_ng.get(ng, 0))
            total_counts[n - 1] += sum(h_ng.values())

    if hyp_total_len == 0:
        return {f"BLEU-{k}": 0.0 for k in range(1, max_n + 1)}

    if hyp_total_len > ref_closest_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - float(ref_closest_len) / float(max(1, hyp_total_len)))

    scores: dict[str, float] = {}
    log_prec_sum = 0.0
    for n in range(1, max_n + 1):
        denom = total_counts[n - 1]
        num = clipped_hits[n - 1]
        # Avoid hard 0 on tiny validation sets only when num==0 -> score 0
        if denom == 0 or num == 0:
            scores[f"BLEU-{n}"] = 0.0
            log_prec_sum = float("-inf")
        else:
            p_n = num / denom
            if math.isfinite(log_prec_sum):
                log_prec_sum += math.log(p_n)
                scores[f"BLEU-{n}"] = round(100.0 * bp * math.exp(log_prec_sum / float(n)), 2)
            else:
                scores[f"BLEU-{n}"] = 0.0
    return scores


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        ai = a[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            if ai == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = dp[j] if dp[j] >= dp[j - 1] else dp[j - 1]
            prev = cur
    return dp[n]


def compute_rouge_l_per_image(
    preds: Mapping[str, str],
    refs: Mapping[str, Sequence[str]],
    mode: Literal["syllable", "word"] = "syllable",
    beta: float = 1.2,
) -> tuple[float, dict[str, float]]:
    """Compute average and per-image ROUGE-L F-beta score (0..100 scale)."""
    keys = sorted(refs.keys())
    if not keys:
        return 0.0, {}
    beta_sq = beta * beta
    per_image: dict[str, float] = {}
    scores: list[float] = []
    for k in keys:
        hyp = tokenize_for_eval(preds.get(k, ""), mode=mode)
        best_f = 0.0
        for ref_str in refs[k]:
            ref = tokenize_for_eval(ref_str, mode=mode)
            if not hyp or not ref:
                continue
            lcs = _lcs_length(hyp, ref)
            if lcs == 0:
                continue
            rec = lcs / float(len(ref))
            prec = lcs / float(len(hyp))
            f_val = ((1.0 + beta_sq) * prec * rec) / (rec + beta_sq * prec)
            if f_val > best_f:
                best_f = f_val
        sc100 = 100.0 * best_f
        per_image[k] = round(sc100, 4)
        scores.append(sc100)
    return round(float(np.mean(scores)), 2), per_image


def compute_rouge_l(
    preds: Mapping[str, str],
    refs: Mapping[str, Sequence[str]],
    mode: Literal["syllable", "word"] = "syllable",
    beta: float = 1.2,
) -> float:
    """Compute average ROUGE-L F-beta score (0..100 scale)."""
    mean_val, _ = compute_rouge_l_per_image(preds, refs, mode=mode, beta=beta)
    return mean_val


def compute_diversity(
    preds: Mapping[str, str],
    mode: Literal["syllable", "word"] = "syllable",
) -> dict[str, float]:
    """Compute Distinct-1 and Distinct-2 lexical diversity percentages."""
    unigrams: list[str] = []
    bigrams: list[tuple[str, str]] = []
    for text in preds.values():
        toks = tokenize_for_eval(text, mode=mode)
        unigrams.extend(toks)
        for i in range(len(toks) - 1):
            bigrams.append((toks[i], toks[i + 1]))
    d1 = 100.0 * len(set(unigrams)) / float(max(1, len(unigrams)))
    d2 = 100.0 * len(set(bigrams)) / float(max(1, len(bigrams)))
    return {"Div-1": round(d1, 2), "Div-2": round(d2, 2)}


def compute_meteor_optional(
    preds: Mapping[str, str],
    refs: Mapping[str, Sequence[str]],
    mode: Literal["syllable", "word"] = "syllable",
) -> float | None:
    """Optionally compute METEOR via pycocoevalcap when Java UTF-8 is available."""
    if shutil.which("java") is None:
        return None
    try:
        from pycocoevalcap.meteor.meteor import Meteor  # type: ignore[import-not-found]
    except Exception:
        return None

    env_bak = os.environ.get("JAVA_TOOL_OPTIONS")
    os.environ["JAVA_TOOL_OPTIONS"] = "-Dfile.encoding=UTF-8"
    try:
        scorer = Meteor()
        gts = {k: [" ".join(tokenize_for_eval(r, mode=mode)) for r in v] for k, v in refs.items()}
        res = {k: [" ".join(tokenize_for_eval(preds.get(k, ""), mode=mode))] for k in refs}
        score, _ = scorer.compute_score(gts, res)
        return round(100.0 * float(score), 2)
    except Exception:
        return None
    finally:
        if env_bak is None:
            os.environ.pop("JAVA_TOOL_OPTIONS", None)
        else:
            os.environ["JAVA_TOOL_OPTIONS"] = env_bak


def compute_cider_d(
    preds: Mapping[str, str],
    refs: Mapping[str, Sequence[str]],
    mode: Literal["syllable", "word"] = "syllable",
    cider_scorer: FastCiderD | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute CIDEr-D score (reported on 0..100+ display scale matching papers)."""
    scorer = cider_scorer if (cider_scorer is not None and cider_scorer.mode == mode) else FastCiderD(mode=mode)
    raw_mean, raw_per_img = scorer.compute_score(preds, refs)
    return round(raw_mean * 100.0, 2), {k: v * 100.0 for k, v in raw_per_img.items()}


def evaluate_all(
    preds: Mapping[str, str],
    refs: Mapping[str, Sequence[str]],
    cider_syl: FastCiderD | None = None,
    cider_word: FastCiderD | None = None,
    include_meteor: bool = False,
) -> dict[str, Any]:
    """Run Canonical Evaluation Protocol across both syllable and word-segmented modes."""
    results: dict[str, Any] = {}
    for mode, scorer in (("syllable", cider_syl), ("word", cider_word)):
        bleu = compute_bleu(preds, refs, mode=mode)  # type: ignore[arg-type]
        cider_val, _ = compute_cider_d(preds, refs, mode=mode, cider_scorer=scorer)  # type: ignore[arg-type]
        rouge = compute_rouge_l(preds, refs, mode=mode)  # type: ignore[arg-type]
        div = compute_diversity(preds, mode=mode)  # type: ignore[arg-type]
        entry: dict[str, float | None] = {
            **bleu,
            "CIDEr-D": cider_val,
            "ROUGE-L": rouge,
            **div,
        }
        if include_meteor:
            entry["METEOR"] = compute_meteor_optional(preds, refs, mode=mode)  # type: ignore[arg-type]
        results[mode] = entry
    return results


def write_benchmark_markdown(
    rows: list[dict[str, Any]],
    output_path: str | Path,
    mode: Literal["syllable", "word"] = "syllable",
) -> Path:
    """Format model evaluation rows into a publication-ready Markdown benchmark table."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    has_clip = any("CLIPScore" in r.get("metrics", {}).get(mode, {}) or "CLIPScore" in r.get("semantic", {}) for r in rows)
    has_ref_clip = any("RefCLIPScore" in r.get("semantic", {}) and r["semantic"]["RefCLIPScore"] is not None for r in rows)
    has_bert = any("BERTScore-F1" in r.get("metrics", {}).get(mode, {}) or "BERTScore-F1" in r.get("semantic", {}) for r in rows)

    extra_headers: list[str] = []
    if has_clip:
        extra_headers.append("CLIPScore")
    if has_ref_clip:
        extra_headers.append("RefCLIPScore")
    if has_bert:
        extra_headers.append("BERTScore-F1")

    base_cols = ["Model", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr-D", "ROUGE-L", *extra_headers, "Div-1", "Div-2", "Latency (ms)", "Params"]
    align_cols = [":---", *["---:" for _ in range(len(base_cols) - 1)]]

    lines = [
        "# ViCaption-Pro Benchmark Results",
        "",
        f"> **Canonical Evaluation Mode:** `{mode}` (Unicode NFC, detokenized identically across all models).  ",
        "> **Scale:** `BLEU-1..4`, `ROUGE-L`, `CLIPScore`, `BERTScore-F1`, `Div-1/2` in `[0, 100]`; `CIDEr-D = raw_CIDEr × 100`.",
        "",
        "| " + " | ".join(base_cols) + " |",
        "| " + " | ".join(align_cols) + " |",
    ]
    for r in rows:
        m = r["metrics"][mode]
        sem = r.get("semantic", {})
        extra_vals: list[str] = []
        if has_clip:
            v = sem.get("CLIPScore", m.get("CLIPScore"))
            extra_vals.append(f"{float(v):.2f}" if v is not None else "N/A")
        if has_ref_clip:
            v = sem.get("RefCLIPScore")
            extra_vals.append(f"{float(v):.2f}" if v is not None else "N/A")
        if has_bert:
            v = sem.get("BERTScore-F1", m.get("BERTScore-F1"))
            extra_vals.append(f"{float(v):.2f}" if v is not None else "N/A")
        row_cells = [
            str(r["model_name"]),
            f"{m['BLEU-1']:.2f}",
            f"{m['BLEU-2']:.2f}",
            f"{m['BLEU-3']:.2f}",
            f"{m['BLEU-4']:.2f}",
            f"{m['CIDEr-D']:.2f}",
            f"{m['ROUGE-L']:.2f}",
            *extra_vals,
            f"{m['Div-1']:.2f}",
            f"{m['Div-2']:.2f}",
            f"{r.get('latency_ms', 0.0):.2f}",
            str(r.get("params_str", "N/A")),
        ]
        lines.append("| " + " | ".join(row_cells) + " |")
    lines.append("")
    if any("word" in r["metrics"] for r in rows):
        lines.extend(
            [
                "## Word-Segmented Evaluation (`pyvi` / Vietnamese compound-level)",
                "",
                "| Model | BLEU-1 | BLEU-4 | CIDEr-D | ROUGE-L |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in rows:
            mw = r["metrics"]["word"]
            lines.append(
                f"| {r['model_name']} | {mw['BLEU-1']:.2f} | {mw['BLEU-4']:.2f} | "
                f"{mw['CIDEr-D']:.2f} | {mw['ROUGE-L']:.2f} |"
            )
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p
