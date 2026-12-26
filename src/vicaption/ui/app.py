"""Gradio 6 4-Tab Studio & MCP-Ready UI for ViCaption-Pro v2.0."""

from __future__ import annotations

import argparse
import base64
import inspect
import json
from pathlib import Path
from typing import Any, Literal

import gradio as gr
import numpy as np
from PIL import Image

from vicaption.api.services import ARENA_MODEL_IDS, MODEL_LABELS, ViCaptionService
from vicaption.evaluation.attention_viz import render_attention_overlay
from vicaption.models.vlm_lora_bridge import STYLE_PROMPTS
from vicaption.utils.security import (
    ALLOWED_TTS_VOICES,
    MAX_ZIP_UPLOAD_BYTES,
    UploadSecurityError,
    create_private_temp_file,
    read_file_bounded,
)

CUSTOM_CSS = """
.hero-header {
    background: linear-gradient(120deg, #0f172a 0%, #1d4ed8 55%, #0ea5e9 100%);
    color: #ffffff !important;
    padding: 20px 24px;
    border-radius: 14px;
    margin-bottom: 14px;
}
.hero-header h1, .hero-header p { color: #ffffff !important; margin: 0; }
.hero-header p { opacity: 0.92; margin-top: 6px; font-size: 0.98rem; }
"""


def _load_benchmark_rows(reports_dir: Path | None = None) -> list[list[Any]]:
    candidates: list[Path] = []
    if reports_dir is not None:
        candidates.append(reports_dir / "metrics.json")
    else:
        candidates.extend(
            [
                Path("outputs/kaggle_v6/reports/metrics.json"),
                Path("outputs/kaggle_v5/reports/metrics.json"),
                Path("outputs/kaggle_v4/reports/metrics.json"),
                Path("reports/kaggle_v5_summary/reports/metrics.json"),
                Path("reports/package_b/metrics.json"),
                Path("outputs/kaggle_v3/reports/metrics.json"),
                Path("reports/kaggle_v3_summary/reports/metrics.json"),
                Path("reports/kaggle_eval/metrics.json"),
                Path("reports/demo_eval/metrics.json"),
            ]
        )
    for metrics_file in candidates:
        if metrics_file.exists():
            try:
                data = json.loads(metrics_file.read_text(encoding="utf-8"))
                rows = []
                for item in data:
                    m = item["metrics"]["syllable"]
                    sem = item.get("semantic") or {}
                    rows.append(
                        [
                            item["model_name"],
                            m["BLEU-1"],
                            m["BLEU-4"],
                            m["CIDEr-D"],
                            m["ROUGE-L"],
                            sem.get("CLIPScore", m.get("CLIPScore", 0.0)),
                            sem.get("BERTScore-F1", m.get("BERTScore-F1", 0.0)),
                            m["Div-1"],
                            item.get("latency_ms", 0.0),
                            item.get("params_str", "N/A"),
                        ]
                    )
                if rows:
                    return rows
            except Exception:
                pass
    return [
        ["exp1_cnn_lstm_attn (demo)", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "N/A"],
        ["exp2_cnn_transformer (demo)", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "N/A"],
        ["exp3_siglip_transformer (demo)", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "N/A"],
    ]


def _render_pareto_plot(rows: list[list[Any]]) -> Image.Image:
    """Render a crisp Accuracy vs. Latency scatter plot with Pillow (avoids MKL/OpenMP clash)."""
    from PIL import ImageDraw

    w, h = 680, 360
    left, right, top, bottom = 72, 28, 44, 52
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((left, 14), "Accuracy vs. Latency Trade-off (CIDEr-D vs. ms/image)", fill=(15, 23, 42))

    plot_w = w - left - right
    plot_h = h - top - bottom
    draw.rectangle([left, top, w - right, h - bottom], outline=(148, 163, 184), width=1)

    latencies = [float(r[-2]) for r in rows] if rows else [0.0]
    ciders = [float(r[3]) for r in rows] if rows else [0.0]
    max_lat = max(1.0, max(latencies) * 1.2)
    max_cid = max(1.0, max(ciders) * 1.25)

    for g in range(1, 5):
        gy = top + int(plot_h * g / 4)
        gx = left + int(plot_w * g / 4)
        draw.line([(left, gy), (w - right, gy)], fill=(226, 232, 240), width=1)
        draw.line([(gx, top), (gx, h - bottom)], fill=(226, 232, 240), width=1)

    colors = [(37, 99, 235), (8, 145, 178), (124, 58, 237), (5, 150, 105), (220, 38, 38), (217, 119, 6)]
    for i, r in enumerate(rows):
        lat, cid = float(r[-2]), float(r[3])
        px = left + int((lat / max_lat) * plot_w)
        py = (h - bottom) - int((cid / max_cid) * plot_h)
        col = colors[i % len(colors)]
        draw.ellipse([px - 7, py - 7, px + 7, py + 7], fill=col, outline=(255, 255, 255), width=2)
        draw.text((min(w - 160, px + 10), max(top + 2, py - 8)), str(r[0]), fill=(30, 41, 59))

    draw.text((left + plot_w // 2 - 48, h - 28), "Latency (ms / image)", fill=(51, 65, 85))
    draw.text((8, top + plot_h // 2 - 8), "CIDEr-D", fill=(51, 65, 85))
    return img


def _avg_heatmap(token_heatmaps: list[list[list[float]]]) -> np.ndarray:
    if not token_heatmaps:
        return np.full((4, 4), 0.5, dtype=np.float32)
    arr = np.asarray(token_heatmaps, dtype=np.float32)
    return arr.mean(axis=0)


def _format_qualitative_payload(
    svc: ViCaptionService,
    model_name: str | None,
    view: Literal["best", "worst"],
    limit: int = 20,
) -> tuple[str, list[tuple[str, str]], list[list[Any]]]:
    data = svc.get_qualitative_samples(model_name=model_name, view=view, limit=limit)
    samples = data["samples"]
    if not samples:
        return (
            "Chưa tìm thấy tệp `error_analysis.json` để hiển thị phân tích Top-20 Best/Worst.",
            [],
            [],
        )
    cat_counts = data["error_category_counts"]
    cat_str = ", ".join(f"`{k}: {v}`" for k, v in sorted(cat_counts.items())) or "`none`"
    view_label = "Top-20 Best (CIDEr-D cao nhất)" if view == "best" else "Top-20 Worst (Lỗi nặng nhất)"
    summary_md = (
        f"**Mô hình:** `{data['model_name']}` | **Chế độ:** {view_label} "
        f"| **Tổng mẫu test:** `{data['num_samples']}` | **Nhóm lỗi:** {cat_str}"
    )
    gallery_items: list[tuple[str, str]] = []
    table_rows: list[list[Any]] = []
    for item in samples:
        tags_str = ", ".join(item["error_tags"]) if item["error_tags"] else "ok"
        if item.get("image_path") and Path(str(item["image_path"])).exists():
            cap_label = (
                f"#{item['rank']} [CIDEr={item['cider_d']:.1f}] "
                f"Pred: {item['prediction']} | Ref: {item['reference']}"
            )
            gallery_items.append((str(item["image_path"]), cap_label))
        table_rows.append(
            [
                item["rank"],
                item["image_id"],
                round(float(item["cider_d"]), 2),
                round(float(item["clip_confidence"]), 1),
                tags_str,
                item["prediction"],
                item["reference"],
            ]
        )
    return summary_md, gallery_items, table_rows


def build_demo(service: ViCaptionService | None = None) -> gr.Blocks:
    """Build the 4-Tab Gradio 6 Studio interface (compatible with MCP server mode)."""
    svc = service or ViCaptionService()
    model_choices = [(label, mid) for mid, label in MODEL_LABELS.items()]
    style_choices = [
        ("Tiêu chuẩn (COCO-style)", "standard"),
        ("Trợ lý Khiếm thị (Accessibility)", "accessibility"),
        ("Thương mại Điện tử / SEO", "ecommerce_seo"),
        ("Mô tả Chi tiết", "detailed"),
    ]
    sample_gallery_items = [(s["path"], f"{s['domain']} | {s['image_id']}") for s in svc.demo_samples]
    qual_models = svc.list_qualitative_models()
    init_qual_model = qual_models[0] if qual_models else None
    init_qual_md, init_qual_gal, init_qual_rows = _format_qualitative_payload(
        svc, init_qual_model, view="best", limit=20
    )

    with gr.Blocks(title="ViCaption-Pro v2.0 Studio") as demo:
        gr.HTML(
            """
            <div class="hero-header">
              <h1>ViCaption-Pro v2.0 — Vietnamese Image Captioning & Hybrid Search Studio</h1>
              <p>CNN + Adaptive LSTM-Attention · Modern Transformer (RoPE/RMSNorm/SwiGLU/KV-Cache) · SigLIP-2 + SCST · Exp-5 Qwen2.5-0.5B LoRA Multi-Style · Hybrid BM25+Vector RRF · Interactive XAI</p>
            </div>
            """
        )

        # Shared state for interactive token-click heatmap
        xai_state = gr.State(value=None)

        with gr.Tabs():
            # ---------------- TAB 1: Captioning & Interactive XAI ----------------
            with gr.Tab("1. Chú thích Ảnh & XAI Grounding"):
                with gr.Row():
                    with gr.Column(scale=5):
                        img_in = gr.Image(
                            type="pil",
                            label="Tải ảnh RGB hoặc chụp Webcam",
                            sources=["upload", "webcam", "clipboard"],
                            height=300,
                        )
                        model_dd = gr.Dropdown(
                            choices=model_choices,
                            value="siglip_transformer",
                            label="Chọn kiến trúc mô hình (bao gồm Exp-5 VLM LoRA Multi-Style)",
                        )
                        style_dd = gr.Dropdown(
                            choices=style_choices,
                            value="standard",
                            label="Phong cách mô tả (Prompt thật khi dùng Exp-5 LoRA)",
                        )
                        style_prompt_md = gr.Markdown(
                            f"*Prompt tiếng Việt (Exp-5 LoRA):* `{STYLE_PROMPTS['standard']}`"
                        )
                        with gr.Row():
                            beam_sl = gr.Slider(1, 5, value=3, step=1, label="Beam Size")
                            beta_sl = gr.Slider(0.0, 0.8, value=0.35, step=0.05, label="CLIP Rerank Weight")
                        with gr.Row():
                            use_rerank_cb = gr.Checkbox(value=False, label="Bật CLIP Reranking")
                            with_tts_cb = gr.Checkbox(value=False, label="Đọc giọng nói (Edge-TTS)")
                            voice_dd = gr.Dropdown(
                                choices=[
                                    ("Nữ - Hoài My", "vi-VN-HoaiMyNeural"),
                                    ("Nam - Nam Minh", "vi-VN-NamMinhNeural"),
                                ],
                                value="vi-VN-HoaiMyNeural",
                                label="Giọng đọc tiếng Việt",
                            )
                        cap_btn = gr.Button("Sinh chú thích tiếng Việt", variant="primary")
                        if sample_gallery_items:
                            sample_gal = gr.Gallery(
                                value=sample_gallery_items,
                                label="Ảnh mẫu nhanh (bấm để chọn)",
                                columns=4,
                                height=150,
                                allow_preview=False,
                            )

                    with gr.Column(scale=6):
                        caption_out = gr.Textbox(label="Câu mô tả tiếng Việt", lines=2)
                        meta_md = gr.Markdown("Sẵn sàng suy luận.")
                        token_radio = gr.Radio(
                            choices=[],
                            label="Bấm vào từng từ để xem Attention Heatmap (XAI Grounding)",
                        )
                        heatmap_out = gr.Image(type="pil", label="Bản đồ Attention Overlay", height=290)
                        audio_out = gr.Audio(label="Âm thanh mô tả tiếng Việt (Edge-TTS)", type="filepath")

                def _preview_style_prompt(style_val: str) -> str:
                    prompt = STYLE_PROMPTS.get(style_val, STYLE_PROMPTS["standard"])
                    return f"*Prompt tiếng Việt (Exp-5 LoRA):* `{prompt}`"

                def _caption_action(
                    image: Image.Image | None,
                    model_id: str,
                    style: str,
                    beam_size: int,
                    rerank_beta: float,
                    use_rerank: bool,
                    with_tts: bool,
                    voice: str,
                ):
                    """Generate a Vietnamese caption and interactive attention heatmaps for an RGB image."""
                    if image is None:
                        return "", "Vui lòng tải lên hoặc chọn một ảnh mẫu.", gr.update(choices=[], value=None), None, None, None
                    if model_id not in MODEL_LABELS:
                        return "", "**Lỗi bảo mật/tham số:** `model_id` không hợp lệ.", gr.update(choices=[], value=None), None, None, None
                    if style not in STYLE_PROMPTS:
                        return "", "**Lỗi bảo mật/tham số:** `style` không hợp lệ.", gr.update(choices=[], value=None), None, None, None
                    if with_tts and voice not in ALLOWED_TTS_VOICES:
                        return "", "**Lỗi bảo mật/tham số:** `voice` TTS không nằm trong danh sách cho phép.", gr.update(choices=[], value=None), None, None, None
                    pred, cached = svc.predict_caption(
                        image=image,
                        model_id=model_id,
                        style=style,
                        beam_size=max(1, min(5, int(beam_size))),
                        use_clip_rerank=bool(use_rerank),
                        rerank_beta=max(0.0, min(1.0, float(rerank_beta))),
                    )
                    choices = [(f"{i + 1}: {tok}", i) for i, tok in enumerate(pred.tokens)]
                    first_overlay = render_attention_overlay(image, pred.token_heatmaps[0])
                    cache_tag = "CACHE HIT" if cached else "LIVE"
                    style_tag = (
                        f"VLM-LoRA Prompt (`{svc.vlm_source()}`)"
                        if model_id == "vlm_lora"
                        else "Template Prefix"
                    )
                    status = (
                        f"**Model:** `{pred.model_id}` | **Style Mode:** {style_tag} "
                        f"| **Grounding Confidence:** `{pred.clip_confidence:.1f}%` "
                        f"| **Latency:** `{pred.latency_ms:.2f} ms` | **Source:** `{cache_tag}`"
                    )
                    audio_path = None
                    if with_tts:
                        b64 = svc.tts_base64(pred.caption, voice=voice)
                        if b64:
                            tmp_mp3 = create_private_temp_file("vicaption_tts_", ".mp3")
                            tmp_mp3.write_bytes(base64.b64decode(b64))
                            audio_path = str(tmp_mp3)
                        else:
                            status += " | *TTS đang ngoại tuyến*"

                    state_payload = {"image": image.convert("RGB"), "heatmaps": pred.token_heatmaps}
                    return (
                        pred.caption,
                        status,
                        gr.update(choices=choices, value=0 if choices else None),
                        first_overlay,
                        audio_path,
                        state_payload,
                    )

                def _select_token_heatmap(tok_idx: int | None, state_data: dict[str, Any] | None):
                    if not state_data or tok_idx is None:
                        return None
                    hms = state_data["heatmaps"]
                    idx = max(0, min(int(tok_idx), len(hms) - 1))
                    return render_attention_overlay(state_data["image"], hms[idx])

                style_dd.change(fn=_preview_style_prompt, inputs=style_dd, outputs=style_prompt_md)
                cap_btn.click(
                    fn=_caption_action,
                    inputs=[img_in, model_dd, style_dd, beam_sl, beta_sl, use_rerank_cb, with_tts_cb, voice_dd],
                    outputs=[caption_out, meta_md, token_radio, heatmap_out, audio_out, xai_state],
                )
                token_radio.change(
                    fn=_select_token_heatmap,
                    inputs=[token_radio, xai_state],
                    outputs=heatmap_out,
                )
                if sample_gallery_items:
                    def _pick_sample(evt: gr.SelectData):
                        return Image.open(svc.demo_samples[evt.index]["path"]).convert("RGB")

                    sample_gal.select(fn=_pick_sample, outputs=img_in)

            # ---------------- TAB 2: Hybrid Vietnamese Image Search ----------------
            with gr.Tab("2. Tìm kiếm Ảnh Lai Tiếng Việt"):
                with gr.Row():
                    with gr.Column(scale=7):
                        query_tb = gr.Textbox(
                            label="Nhập câu truy vấn tiếng Việt",
                            placeholder="VD: một chú chó màu trắng đang chạy trên bãi biển...",
                            value="cầu thủ đang chơi bóng đá trên sân cỏ",
                        )
                    with gr.Column(scale=3):
                        search_mode = gr.Radio(
                            choices=[("Hybrid RRF (Vector + BM25)", "hybrid_rrf"), ("Dense Vector Only", "dense"), ("BM25 Only", "bm25")],
                            value="hybrid_rrf",
                            label="Chế độ xếp hạng",
                        )
                with gr.Row():
                    domain_choices = [
                        "all",
                        *sorted({str(m.get("domain", "general")) for m in svc.searcher.index.metadata}),
                    ]
                    domain_dd = gr.Dropdown(
                        choices=domain_choices,
                        value="all",
                        label="Lọc theo miền ảnh",
                    )
                    top_k_sl = gr.Slider(1, 16, value=8, step=1, label="Số kết quả (Top-K)")
                    rev_img = gr.Image(type="pil", label="Hoặc tìm ảnh tương tự (Reverse Image Search)", height=120)
                with gr.Row():
                    search_btn = gr.Button("Tìm ảnh bằng tiếng Việt", variant="primary")
                    rev_btn = gr.Button("Tìm ảnh tương tự")
                search_status = gr.Markdown("")
                search_gallery = gr.Gallery(label="Kết quả tìm kiếm", columns=4, height=400)

                def _search_text_fn(query: str, mode: str, domain: str, top_k: int):
                    """Search indexed images using a Vietnamese natural language query."""
                    dom = None if domain == "all" else domain
                    hits, lat_ms = svc.search_text(query=query, top_k=int(top_k), mode=mode, domain_filter=dom)  # type: ignore[arg-type]
                    gal = [
                        (h["image_path"], f"[{h['score']:.4f}] ({h['domain']}) {h['generated_caption']}")
                        for h in hits
                        if Path(h["image_path"]).exists()
                    ]
                    return gal, f"Tìm thấy **{len(gal)}** ảnh bằng chế độ `{mode}` trong **{lat_ms:.2f} ms**."

                def _search_img_fn(image: Image.Image | None, domain: str, top_k: int):
                    if image is None:
                        return [], "Vui lòng tải ảnh mẫu để tìm kiếm ngược."
                    dom = None if domain == "all" else domain
                    hits, lat_ms = svc.search_image(image=image, top_k=int(top_k), domain_filter=dom)
                    gal = [
                        (h["image_path"], f"[cos={h['score']:.3f}] ({h['domain']}) {h['generated_caption']}")
                        for h in hits
                        if Path(h["image_path"]).exists()
                    ]
                    return gal, f"Tìm kiếm ảnh tương tự trả về **{len(gal)}** ảnh trong **{lat_ms:.2f} ms**."

                search_btn.click(
                    fn=_search_text_fn,
                    inputs=[query_tb, search_mode, domain_dd, top_k_sl],
                    outputs=[search_gallery, search_status],
                )
                rev_btn.click(
                    fn=_search_img_fn,
                    inputs=[rev_img, domain_dd, top_k_sl],
                    outputs=[search_gallery, search_status],
                )

            # ---------------- TAB 3: 3-Model Live Arena ----------------
            with gr.Tab("3. Đấu trường 3 Mô hình (Arena)"):
                arena_img = gr.Image(type="pil", label="Tải 1 ảnh để so sánh song song 3 kiến trúc", height=240)
                arena_btn = gr.Button("Chạy so sánh song song 3 thế hệ mô hình", variant="primary")
                with gr.Row():
                    a_cols = []
                    for mid in ARENA_MODEL_IDS:
                        label = MODEL_LABELS[mid]
                        with gr.Column():
                            gr.Markdown(f"### {label}")
                            cap_box = gr.Textbox(label="Câu mô tả", lines=2)
                            stat_box = gr.Markdown("")
                            hm_box = gr.Image(type="pil", label="Attention trung bình", height=220)
                            a_cols.append((cap_box, stat_box, hm_box))

                def _run_arena_fn(image: Image.Image | None):
                    if image is None:
                        empty = ("", "Chưa có ảnh.", None)
                        return [*empty, *empty, *empty]
                    res = svc.run_arena(image)
                    outs: list[Any] = []
                    for item in res:
                        ov = render_attention_overlay(image, _avg_heatmap(item["token_heatmaps"]))
                        stat = (
                            f"**Confidence:** `{item['clip_confidence']:.1f}%` | "
                            f"**Latency:** `{item['latency_ms']:.2f} ms` | "
                            f"**Params:** `{item['params_count']:,}`"
                        )
                        outs.extend([item["caption"], stat, ov])
                    return outs

                arena_outputs = [w for tup in a_cols for w in tup]
                arena_btn.click(fn=_run_arena_fn, inputs=arena_img, outputs=arena_outputs)

            # ---------------- TAB 4: Benchmark, Top-20 Qualitative Viewer & Batch SEO ----------------
            with gr.Tab("4. Benchmark, Top-20 Best/Worst & Batch SEO"):
                bench_rows = _load_benchmark_rows(
                    reports_dir=svc.reports_dir if svc._custom_reports_dir else None
                )
                gr.Dataframe(
                    value=bench_rows,
                    headers=[
                        "Model",
                        "BLEU-1",
                        "BLEU-4",
                        "CIDEr-D",
                        "ROUGE-L",
                        "CLIPScore",
                        "BERTScore-F1",
                        "Div-1",
                        "Latency (ms)",
                        "Params",
                    ],
                    label="Bảng xếp hạng thực nghiệm (Canonical Syllable Evaluation)",
                    interactive=False,
                )
                gr.Image(value=_render_pareto_plot(bench_rows), type="pil", label="Biểu đồ Pareto: CIDEr-D vs Latency")

                gr.Markdown("### Phân tích Định tính: Top-20 Best & Top-20 Worst Predictions")
                with gr.Row():
                    qual_model_dd = gr.Dropdown(
                        choices=qual_models or ["none"],
                        value=init_qual_model or "none",
                        label="Chọn mô hình thực nghiệm",
                    )
                    qual_view_rb = gr.Radio(
                        choices=[
                            ("Top-20 Best (CIDEr-D cao nhất)", "best"),
                            ("Top-20 Worst (Lỗi nặng nhất)", "worst"),
                        ],
                        value="best",
                        label="Chế độ xem",
                    )
                qual_summary_md = gr.Markdown(init_qual_md)
                qual_gallery = gr.Gallery(
                    value=init_qual_gal,
                    label="Thư viện ảnh Top-20 (Dự đoán vs Tham chiếu)",
                    columns=4,
                    height=380,
                )
                qual_table = gr.Dataframe(
                    value=init_qual_rows,
                    headers=["Rank", "Image ID", "CIDEr-D", "CLIP Conf", "Error Tags", "Prediction", "Reference"],
                    label="Bảng chi tiết Top-20 Best/Worst",
                    interactive=False,
                )

                def _update_qualitative_fn(model_name: str, view: str):
                    v: Literal["best", "worst"] = "worst" if view == "worst" else "best"
                    return _format_qualitative_payload(svc, model_name, view=v, limit=20)

                qual_model_dd.change(
                    fn=_update_qualitative_fn,
                    inputs=[qual_model_dd, qual_view_rb],
                    outputs=[qual_summary_md, qual_gallery, qual_table],
                )
                qual_view_rb.change(
                    fn=_update_qualitative_fn,
                    inputs=[qual_model_dd, qual_view_rb],
                    outputs=[qual_summary_md, qual_gallery, qual_table],
                )

                gr.Markdown("### Công cụ Chú thích Hàng loạt cho E-Commerce (ZIP → SEO Alt-Text CSV)")
                zip_in = gr.File(file_types=[".zip"], label="Tải lên tệp .zip chứa ảnh sản phẩm (≤ 50 MiB, tối đa 100 ảnh)")
                batch_model = gr.Dropdown(choices=model_choices, value="lstm_attention", label="Mô hình sinh Alt-Text")
                batch_btn = gr.Button("Xử lý ZIP và xuất CSV", variant="primary")
                batch_status = gr.Markdown("")
                batch_csv_out = gr.File(label="Tải về catalog_captions.csv")

                def _batch_zip_fn(zip_file, model_id: str):
                    if zip_file is None:
                        return "Vui lòng tải lên tệp .zip hợp lệ.", None
                    if model_id not in MODEL_LABELS:
                        return "**Bị chặn vì bảo mật/định dạng:** `model_id` không hợp lệ.", None
                    raw_path = Path(zip_file if isinstance(zip_file, str) else zip_file.name)
                    try:
                        zip_bytes = read_file_bounded(raw_path, MAX_ZIP_UPLOAD_BYTES)
                        total, _, csv_text = svc.caption_zip_batch(zip_bytes, model_id=model_id)
                    except UploadSecurityError as exc:
                        return f"**Bị chặn vì bảo mật/định dạng:** {exc.public_message}", None
                    except Exception:
                        return "**Lỗi:** Không thể xử lý tệp ZIP tải lên.", None
                    out_csv = create_private_temp_file("vicaption_catalog_", ".csv")
                    out_csv.write_text(csv_text, encoding="utf-8")
                    return f"Đã tạo thẻ `alt-text` tiếng Việt cho **{total}** ảnh sản phẩm.", str(out_csv)

                batch_btn.click(fn=_batch_zip_fn, inputs=[zip_in, batch_model], outputs=[batch_status, batch_csv_out])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch ViCaption-Pro v2.0 Gradio Studio.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--mcp", action="store_true", help="Enable Gradio MCP server endpoint.")
    parser.add_argument("--data_dir", type=str, default=None, help="Override canonical data dir.")
    parser.add_argument("--outputs_dir", type=str, default=None, help="Override checkpoints dir.")
    parser.add_argument("--search_index_dir", type=str, default=None, help="Override search index dir.")
    parser.add_argument("--reports_dir", type=str, default=None, help="Override evaluation reports dir.")
    parser.add_argument("--embedder_backend", type=str, default="auto", help="Embedder backend (auto|siglip|lightweight_local).")
    args = parser.parse_args()

    svc = ViCaptionService(
        data_dir=args.data_dir,
        outputs_dir=args.outputs_dir,
        search_index_dir=args.search_index_dir,
        reports_dir=args.reports_dir,
        embedder_backend=args.embedder_backend,
    )
    demo = build_demo(service=svc)
    sig = inspect.signature(demo.launch)
    launch_kwargs: dict[str, Any] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
    }
    if "css" in sig.parameters:
        launch_kwargs["css"] = CUSTOM_CSS
    if "theme" in sig.parameters:
        launch_kwargs["theme"] = gr.themes.Soft()
    if args.mcp and "mcp_server" in sig.parameters:
        launch_kwargs["mcp_server"] = True
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
