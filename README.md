# ViCaption-Pro v2.0

**Hệ thống Chú thích Ảnh & Tìm kiếm Đa phương thức Tiếng Việt (End-to-End Open-Source Blueprint)**

ViCaption-Pro v2.0 kết hợp **Computer Vision + Vietnamese NLP + Multimodal Retrieval + Interactive Explainable AI (XAI)** trong một kiến trúc mô-đun sạch sẽ chuẩn Production:

- **Tier 1 (Baseline vượt chuẩn):** `ConvNeXt / ResNet` + **Adaptive Spatial Bahdanau LSTM-Attention** (Visual Sentinel gate $\beta_t$, khởi tạo $(h_0, c_0)$ từ đặc trưng toàn cục, Scheduled Sampling, Doubly Stochastic Attention Loss).
- **Tier 2 (Modern Transformer Decoder):** Pre-`RMSNorm`, **RoPE**, **SwiGLU**, `F.scaled_dot_product_attention`, **Weight Tying**, và **Static Cross-Attention KV-Cache** (hỗ trợ đối chứng trực tiếp với biến thể `classic_vaswani`).
- **Tier 3 (SOTA Multimodal VLM):** `SigLIP-2 / CLIP` Visual Encoder + `MLP2xGELU / Perceiver Resampler` + Pretrained Vietnamese LM với **PEFT LoRA** (`r=16, alpha=32`).
- **Huấn luyện 2 giai đoạn:** Stage 1 (`LabelSmoothingXE` + `EMA` + `Differential LR`) → Stage 2 (**Multi-Sample SCST** với leave-one-out CIDEr-D baseline + `0.1 × XE` fluency anchor).
- **Hybrid Cross-Modal Vietnamese Search:** `Qdrant / Safetensors Dense Vector` + `BM25 Tiếng Việt` kết hợp **Reciprocal Rank Fusion (RRF)**.
- **Demo 4 Tab (Gradio 6 + FastAPI + MCP-Ready):** Interactive Word-Click Attention Heatmap, Hybrid Text/Image Search, 3-Model Live Arena, Benchmark Dashboard & Batch ZIP → SEO Alt-Text CSV, tích hợp giọng đọc tiếng Việt `edge-tts`.

---

## Cài đặt nhanh

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e ".[serving,retrieval,dev]"
# Tùy chọn tách từ ghép tiếng Việt bằng pyvi:
pip install --no-deps pyvi
```

## Chạy thử Pipeline Đầu-Cuối (Offline Demo)

```bash
# 1. Tạo dữ liệu mẫu tiếng Việt (0% leakage via pHash) + dual tokenizers + CIDEr IDF
python scripts/prepare_data.py --synthetic_demo --output_dir data/demo_canonical

# 2. Huấn luyện nhanh cả 3 mô hình (Stage 1 XE & Stage 2 SCST)
python scripts/train.py model=exp1_cnn_lstm_attn data.root=data/demo_canonical train.fast_dev_run=true
python scripts/train.py model=exp2_cnn_transformer data.root=data/demo_canonical train.fast_dev_run=true
python scripts/train.py model=exp3_siglip_transformer train=stage2_scst data.root=data/demo_canonical train.fast_dev_run=true

# 3. Xây dựng chỉ mục tìm kiếm lai (Dense + BM25 RRF) và đo Recall@K
python scripts/build_search_index.py --data_dir data/demo_canonical --output_dir data/demo_search_index --backend lightweight_local --evaluate

# 4. Đánh giá Canonical Benchmark (BLEU-1..4, CIDEr-D, ROUGE-L, Div-1/2) & Error Analysis
python scripts/evaluate.py --data_dir data/demo_canonical --output_dir reports/demo_eval

# 5. Xuất Encoder sang ONNX + INT8 Dynamic Quantization
python scripts/export_onnx.py --backbone resnet18 --image_size 128 --output_dir reports/demo_onnx --no_pretrained
```

## Huấn luyện trên Dữ liệu Thật (UIT-ViIC / KTVIC / MS-COCO-Vi)

```bash
# Cách 1 (Khuyên dùng - tải tự động 1 lệnh từ Hugging Face Hub):
python scripts/prepare_data.py --preset uit_viic --output_dir data/canonical/uit_viic --bpe_vocab_size 8000
# Hoặc KTVIC (đời sống Việt Nam):
python scripts/prepare_data.py --preset ktvic --output_dir data/canonical/ktvic --bpe_vocab_size 8000
# Mẹo thử nghiệm nhanh: thêm --max_samples 500 để stream 500 ảnh đầu tiên

# Cách 2 (Nếu đã có sẵn bộ dữ liệu COCO-format cục bộ trên máy):
python scripts/prepare_data.py \
  --annotations data/raw/uit_viic/annotations.json \
  --images_dir data/raw/uit_viic/images \
  --dataset_name uit_viic \
  --output_dir data/canonical/uit_viic \
  --bpe_vocab_size 8000

python scripts/train.py model=exp1_cnn_lstm_attn data=uit_viic train=stage1_xe
python scripts/train.py model=exp2_cnn_transformer data=uit_viic train=stage1_xe
python scripts/train.py model=exp3_siglip_transformer data=uit_viic train=stage2_scst train.init_checkpoint=outputs/exp3_siglip_transformer_xe/best.safetensors
```

## Chạy Overnight trên Kaggle GPU (GitHub → Kaggle → HF Hub)

Notebook [notebooks/kaggle_overnight_runner.ipynb](notebooks/kaggle_overnight_runner.ipynb) kéo code trực tiếp từ GitHub (gắn `git commit SHA` vào `outputs/kaggle_run/run_manifest.json`), chạy toàn bộ **Exp-1 → Exp-5**, xây chỉ mục **SigLIP-2 Hybrid Search**, xuất báo cáo `benchmark_results.md`, nén `vicaption_kaggle_artifacts.zip` và tùy chọn đẩy backup lên Hugging Face Hub:

```bash
# Cách 1: Import notebooks/kaggle_overnight_runner.ipynb lên Kaggle, bật GPU T4 x2 + Internet On -> Save & Run All (Commit)
# Cách 2: Đẩy trực tiếp bằng Kaggle CLI (sau khi cấu hình ~/.kaggle/kaggle.json):
kaggle kernels push -p notebooks
```

## Chạy API, Gradio Studio & Docker

```bash
# FastAPI server (http://localhost:8000/docs)
uvicorn vicaption.api.main:app --host 0.0.0.0 --port 8000

# Gradio 6 Studio 4 Tab + MCP Server (http://localhost:7860)
python -m vicaption.ui.app --port 7860 --mcp

# Hoặc Docker Compose v2
docker compose up --build -d
```

## Kiểm thử & Linting

```bash
ruff check src scripts tests
pytest tests/ -v
```

## Giấy phép

Phát hành theo giấy phép **Apache-2.0**.
