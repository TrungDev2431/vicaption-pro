"""XAI Attention Heatmap rendering utilities for interactive Gradio & error reports."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image


def render_attention_overlay(
    image_rgb: Image.Image | np.ndarray,
    attn_2d: Sequence[Sequence[float]] | np.ndarray,
    alpha: float = 0.52,
    cmap_name: str = "jet",
) -> Image.Image:
    """Upsample 2D attention grid smoothly and overlay onto the RGB image."""
    pil_img = image_rgb.convert("RGB") if isinstance(image_rgb, Image.Image) else Image.fromarray(image_rgb).convert("RGB")
    base = np.asarray(pil_img, dtype=np.float32) / 255.0
    h, w, _ = base.shape

    mat = np.asarray(attn_2d, dtype=np.float32)
    if mat.ndim != 2 or mat.size == 0:
        mat = np.full((7, 7), 0.5, dtype=np.float32)

    m_min, m_max = float(np.min(mat)), float(np.max(mat))
    if m_max - m_min > 1e-8:
        mat = (mat - m_min) / (m_max - m_min)
    else:
        mat = np.full_like(mat, 0.5)

    # Bicubic upsample via Pillow (zero SciPy overhead)
    heat_u8 = (mat * 255.0).clip(0, 255).astype(np.uint8)
    heat_up = Image.fromarray(heat_u8, mode="L").resize((w, h), Image.Resampling.BICUBIC)
    # Soft Gaussian-like blur using box resize smoothing
    heat_arr = np.asarray(heat_up, dtype=np.float32) / 255.0

    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    colored = cmap(heat_arr)[:, :, :3].astype(np.float32)

    # Highlight salient regions softly while keeping background visible
    weight = (alpha * (0.35 + 0.65 * heat_arr))[:, :, None]
    blended = (1.0 - weight) * base + weight * colored
    blended_u8 = (blended.clip(0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(blended_u8, mode="RGB")


def render_token_grid(
    image_rgb: Image.Image | np.ndarray,
    tokens: Sequence[str],
    token_heatmaps: Sequence[Sequence[Sequence[float]]],
    save_path: str | Path | None = None,
    max_tokens: int = 12,
) -> Image.Image:
    """Render a multi-panel grid displaying per-token attention overlays using Pillow."""
    from PIL import ImageDraw

    n = min(len(tokens), len(token_heatmaps), max_tokens)
    if n == 0:
        return (
            image_rgb.convert("RGB")
            if isinstance(image_rgb, Image.Image)
            else Image.fromarray(image_rgb).convert("RGB")
        )

    cols = min(4, n)
    rows = (n + cols - 1) // cols
    tile_w, tile_h, label_h, pad = 200, 200, 28, 10
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * (tile_h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for idx in range(n):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + label_h + pad)
        overlay = render_attention_overlay(image_rgb, token_heatmaps[idx]).resize(
            (tile_w, tile_h), Image.Resampling.BILINEAR
        )
        canvas.paste(overlay, (x0, y0 + label_h))
        draw.text((x0 + 4, y0 + 6), str(tokens[idx]), fill=(20, 24, 38))

    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(str(out_p))
    return canvas
