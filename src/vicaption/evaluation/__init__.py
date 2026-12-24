"""Evaluation module public exports."""

from vicaption.evaluation.attention_viz import render_attention_overlay, render_token_grid
from vicaption.evaluation.cider_fast import FastCiderD
from vicaption.evaluation.error_analysis import run_error_analysis
from vicaption.evaluation.metrics import (
    compute_bleu,
    compute_cider_d,
    compute_diversity,
    compute_rouge_l,
    evaluate_all,
    write_benchmark_markdown,
)

__all__ = [
    "FastCiderD",
    "compute_bleu",
    "compute_cider_d",
    "compute_rouge_l",
    "compute_diversity",
    "evaluate_all",
    "write_benchmark_markdown",
    "render_attention_overlay",
    "render_token_grid",
    "run_error_analysis",
]
