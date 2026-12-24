"""Automated qualitative error analysis & failure-mode categorization."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from vicaption.contracts.types import CanonicalSample
from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.utils.text_vn import tokenize_for_eval


def _has_repetition(tokens: list[str]) -> bool:
    if len(tokens) < 4:
        return False
    for i in range(len(tokens) - 1):
        if tokens[i] == tokens[i + 1]:
            return True
    bigrams = Counter((tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1))
    return any(c >= 2 for c in bigrams.values())


def run_error_analysis(
    samples: list[CanonicalSample],
    predictions: dict[str, str],
    cider_scorer: FastCiderD,
    output_dir: str | Path,
    top_k: int = 20,
    clip_confidences: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Rank predictions by CIDEr-D, categorize error modes, and save JSON + Markdown reports."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    categories: Counter[str] = Counter()

    for s in samples:
        hyp = predictions.get(s.image_id, "")
        cider = round(cider_scorer.score_single(hyp, s.captions, use_corpus_idf=True) * 100.0, 2)
        toks = tokenize_for_eval(hyp, mode="syllable")
        conf = (clip_confidences or {}).get(s.image_id, 50.0)

        tags: list[str] = []
        if len(toks) <= 3:
            tags.append("too_short")
        if _has_repetition(toks):
            tags.append("repetition")
        if conf < 30.0:
            tags.append("low_clip_grounding")
        if not tags and cider < 40.0:
            tags.append("semantic_mismatch")
        for t in tags:
            categories[t] += 1

        rows.append(
            {
                "image_id": s.image_id,
                "domain": s.domain,
                "cider_d": cider,
                "clip_confidence": conf,
                "prediction": hyp,
                "reference": s.captions[0] if s.captions else "",
                "error_tags": tags,
            }
        )

    rows.sort(key=lambda r: r["cider_d"], reverse=True)
    best = rows[:top_k]
    worst = list(reversed(rows[-top_k:])) if rows else []

    summary = {
        "num_samples": len(rows),
        "error_category_counts": dict(categories),
        "best_samples": best,
        "worst_samples": worst,
    }
    with (out_dir / "error_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        "# Qualitative Error Analysis Report",
        "",
        f"- **Evaluated images:** {len(rows)}",
        f"- **Error tag counts:** `{dict(categories)}`",
        "",
        "## Top Best Predictions",
        "",
        "| Image ID | Domain | CIDEr-D | Prediction | Reference |",
        "| :--- | :--- | ---: | :--- | :--- |",
    ]
    for r in best:
        lines.append(f"| `{r['image_id']}` | {r['domain']} | {r['cider_d']:.2f} | {r['prediction']} | {r['reference']} |")
    lines.extend(
        [
            "",
            "## Worst Predictions (Error Cases)",
            "",
            "| Image ID | Domain | CIDEr-D | Tags | Prediction | Reference |",
            "| :--- | :--- | ---: | :--- | :--- | :--- |",
        ]
    )
    for r in worst:
        tags_str = ", ".join(r["error_tags"]) or "none"
        lines.append(
            f"| `{r['image_id']}` | {r['domain']} | {r['cider_d']:.2f} | `{tags_str}` | {r['prediction']} | {r['reference']} |"
        )
    (out_dir / "qualitative_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
