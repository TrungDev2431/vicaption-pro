# ViCaption-Pro v2.0

**Hệ thống Chú thích Ảnh & Tìm kiếm Đa phương thức Tiếng Việt (End-to-End Open-Source Blueprint)**

ViCaption-Pro v2.0 kết hợp **Computer Vision + Vietnamese NLP + Multimodal Retrieval + Interactive Explainable AI (XAI)** trong một kiến trúc mô-đun sạch sẽ, bảo mật và đã qua kiểm toán toàn diện ([System Audit Report](docs/SYSTEM_AUDIT_REPORT.md)):

- **Tier 1 (Baseline vượt chuẩn):** `ConvNeXt-Small / ResNet` + **Adaptive Spatial Bahdanau LSTM-Attention** (Visual Sentinel gate $\beta_t$, khởi tạo $(h_0, c_0)$ từ đặc trưng toàn cục, Scheduled Sampling, Doubly Stochastic Attention Loss).
- **Tier 2 (Modern Transformer Decoder):** Pre-`RMSNorm`, **RoPE**, **SwiGLU**, `F.scaled_dot_product_attention`, **Weight Tying**, và **Static Cross-Attention KV-Cache** (hỗ trợ đối chứng trực tiếp giữa Word vs Subword BPE và biến thể `classic_vaswani`).
- **Tier 3 (SOTA Multimodal VLM + SCST):**
  - **Exp-4:** `SigLIP-2 Base` + Modern Transformer tối ưu 2 giai đoạn (`LabelSmoothingXE` + `EMA` → **Multi-Sample SCST** với leave-one-out CIDEr-D baseline + `0.1 × XE` fluency anchor).
  - **Exp-5:** `SigLIP-2 Base` + `MLP2xGELU / Perceiver Resampler` + **`Qwen2.5-0.5B-Instruct` PEFT LoRA** (`r=16, alpha=32`) hỗ trợ **Multi-Style Prompting thật** (`standard`, `accessibility`, `ecommerce_seo`, `detailed`) trực tiếp trên API & Gradio Studio.
- **Hybrid Cross-Modal Vietnamese Search:** `Safetensors Dense Vector / Qdrant` + `BM25 Tiếng Việt` (lưu JSON an toàn `bm25_tokens.json`, loại bỏ `pickle`) kết hợp **Reciprocal Rank Fusion (RRF)** có giới hạn `prefetch_limit`.
- **Demo 4 Tab (Gradio 6 + FastAPI + MCP-Ready):** Interactive Word-Click Attention Heatmap, Hybrid Text/Image Search, 3-Model Live Arena, **Benchmark + Top-20 Best/Worst Qualitative Error Viewer** & Batch ZIP → SEO Alt-Text CSV có bảo mật toàn diện, tích hợp giọng đọc tiếng Việt `edge-tts`.

---

## Kết quả Thực nghiệm Chính thức (Kaggle Version 3 — `UIT-ViIC`, 453 ảnh Test)

> **Đánh giá Canonical:** `beam_size=3`, Unicode NFC, detokenized đồng nhất trên tất cả mô hình (`BLEU-1..4`, `ROUGE-L`, `Div-1/2` ∈ `[0, 100]`; `CIDEr-D = raw × 100`).

### 1. Chế độ Syllable (Tiếng Việt chuẩn)

| Experiment | Kiến trúc & Tokenizer | BLEU-1 | BLEU-4 | **CIDEr-D** | ROUGE-L | Div-1 | Div-2 | Latency (ms) | Params |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp1_cnn_lstm_attn_xe` | ConvNeXt-Small + Adaptive LSTM-Attn (Word) | 74.87 | 47.32 | 126.34 | 64.77 | 2.55 | 6.40 | **33.74** | 54.16M |
| `exp2a_cnn_transformer_word_xe` | ConvNeXt-Small + Modern Transformer (Word) | 73.99 | 46.36 | 124.74 | 63.54 | 2.44 | 6.57 | 184.04 | 54.65M |
| `exp2b_cnn_transformer_bpe_xe` | ConvNeXt-Small + Modern Transformer (BPE) | **76.04** | 48.38 | 127.43 | 65.62 | 2.46 | 6.17 | 214.56 | 54.69M |
| `exp3_siglip_transformer_xe` | SigLIP-2 Base + Modern Transformer (Word, XE) | 74.66 | 47.24 | 126.90 | 64.46 | 2.14 | 5.32 | 188.63 | 98.08M |
| **`exp4_siglip_transformer_scst`** | **SigLIP-2 Base + Modern Transformer (SCST)** | 75.55 | **49.89** | **137.67** | **67.05** | 1.71 | 4.13 | 183.51 | 98.08M |
| **`exp5_siglip_lora_vlm`** | **SigLIP-2 + MLP + Qwen2.5-0.5B LoRA (Multi-Style)** | 73.48 | 44.70 | 121.07 | 64.11 | **3.13** | **8.50** | 186.28 | 598.39M (1.9% LoRA) |

### 2. Chế độ Word-Segmented (`pyvi` từ ghép tiếng Việt)

| Experiment | BLEU-1 | BLEU-4 | **CIDEr-D** | ROUGE-L |
| :--- | ---: | ---: | ---: | ---: |
| `exp1_cnn_lstm_attn_xe` | 70.22 | 38.59 | 103.55 | 58.90 |
| `exp2a_cnn_transformer_word_xe` | 69.22 | 37.61 | 101.90 | 57.68 |
| `exp2b_cnn_transformer_bpe_xe` | **70.90** | 38.86 | 102.16 | 59.81 |
| `exp3_siglip_transformer_xe` | 69.74 | 37.95 | 104.21 | 58.74 |
| **`exp4_siglip_transformer_scst`** | 70.81 | **39.67** | **112.61** | **61.51** |
| `exp5_siglip_lora_vlm` | 68.50 | 35.45 | 97.78 | 57.88 |

### 3. Hybrid Cross-Modal Retrieval (`UIT-ViIC`, 3,619 ảnh)

| Chế độ tìm kiếm | R@1 | R@5 | R@10 | Median Rank | Ghi chú Kiểm toán ([Chi tiết](docs/SYSTEM_AUDIT_REPORT.md)) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `dense` (`google/siglip2-base-patch16-224`) | 5.52 | 10.60 | 15.23 | 205.0 | Anisotropy miền thể thao đơn lẻ (`mean cos = 0.677`) |
| `bm25` (Vietnamese Word-Segmented) | 58.28 | 79.47 | 84.99 | 1.0 | Đánh giá v3 có rò rỉ query trùng caption gốc |
| `hybrid_rrf` (Vector + BM25 RRF) | 46.80 | 78.59 | 84.55 | 2.0 | Đã bổ sung `prefetch_limit=100` & JSON BM25 trong Gói A |

---

## Checkpoints trên Hugging Face Hub

Toàn bộ 6 checkpoint (`exp1..exp5`), bộ tokenizer tương thích v3 (`Word 1,261` + `BPE 1,418`), chỉ mục tìm kiếm lai (`bm25_tokens.json` + `embeddings.safetensors`), báo cáo định tính Top-20 Best/Worst và ONNX encoder được lưu trữ tại:

- **Hugging Face Hub:** [`trantrung2435/vicaption-pro-v2`](https://huggingface.co/trantrung2435/vicaption-pro-v2)

```bash
# Tải toàn bộ checkpoint về máy (FastAPI & Gradio tự động nhận diện outputs/kaggle_v3/)
hf download trantrung2435/vicaption-pro-v2 --local-dir outputs/kaggle_v3

# Hoặc đẩy checkpoint mới từ máy lên Hugging Face Hub
python scripts/push_to_hf_hub.py --repo_id <username>/vicaption-pro-v2 --artifacts_root outputs/kaggle_v3
```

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

## Làm sạch Dữ liệu Tiếng Việt (Data Cleaning — Gói A)

Bộ chuẩn hóa tiếng Việt (`src/vicaption/utils/text_vn.py`) phân biệt chính xác âm tiết đóng (`ngoài`, `hoàn`, `toàn`, `loại`, `khoác`, `khuỵu`, `buýt`), cụm phụ âm đầu `qu-` (`quỳ`, `quả`) và âm tiết mở (`hòa`, `tòa`, `tòa_nhà`), đồng thời lọc tự động các chú thích rác `< 3` từ (`'ng'`, ``'`'``, `']'`):

```bash
# Làm sạch tập canonical hiện có (và sao lưu tokenizer cũ cho checkpoint legacy nếu cần)
python scripts/clean_dataset.py \
  --data_dir data/canonical/uit_viic \
  --backup_tokenizers_to outputs/kaggle_v3/tokenizers
```

Trên `data/canonical/uit_viic`, quy trình đã sửa **860** chú thích lỗi dấu (863 vị trí dấu sai) và loại bỏ **3** chú thích/ảnh rác (`3,619 → 3,616` ảnh sạch, `0` lỗi dấu còn sót).

## Chạy thử Pipeline Đầu-Cuối (Offline Demo)

```bash
# 1. Tạo dữ liệu mẫu tiếng Việt (0% leakage via pHash) + dual tokenizers + CIDEr IDF
python scripts/prepare_data.py --synthetic_demo --output_dir data/demo_canonical

# 2. Huấn luyện nhanh cả 3 mô hình (Stage 1 XE & Stage 2 SCST)
python scripts/train.py model=exp1_cnn_lstm_attn data.root=data/demo_canonical train.fast_dev_run=true
python scripts/train.py model=exp2_cnn_transformer data.root=data/demo_canonical train.fast_dev_run=true
python scripts/train.py model=exp3_siglip_transformer train=stage2_scst data.root=data/demo_canonical train.fast_dev_run=true

# 3. Xây dựng chỉ mục tìm kiếm lai (Dense + BM25 JSON RRF) và đo Recall@K
python scripts/build_search_index.py --data_dir data/demo_canonical --output_dir data/demo_search_index --backend lightweight_local --evaluate

# 4. Đánh giá Canonical Benchmark (BLEU-1..4, CIDEr-D, ROUGE-L, Div-1/2) & Error Analysis Top-20
python scripts/evaluate.py --data_dir data/demo_canonical --output_dir reports/demo_eval

# 5. Xuất Encoder sang ONNX + INT8 Dynamic Quantization
python scripts/export_onnx.py --backbone resnet18 --image_size 128 --output_dir reports/demo_onnx --no_pretrained
```

## Chạy API, Gradio Studio & Docker

```bash
# FastAPI server (http://localhost:8000/docs)
# Bật VICAPTION_ALLOW_HF_DOWNLOAD=1 nếu muốn tự tải Qwen2.5-0.5B-Instruct & SigLIP-2 cho Exp-5 LoRA
uvicorn vicaption.api.main:app --host 127.0.0.1 --port 8000

# Gradio 6 Studio 4 Tab + MCP Server (http://localhost:7860)
python -m vicaption.ui.app --port 7860 --mcp

# Hoặc Docker Compose v2
docker compose up --build -d
```

### API Endpoints chính & Bảo mật

| Endpoint | Phương thức | Mô tả |
| :--- | :---: | :--- |
| `/health` | `GET` | Trạng thái thiết bị, danh sách mô hình, chỉ mục & `vlm_lora_ready` |
| `/api/v1/styles` | `GET` | Danh sách 4 phong cách và Vietnamese `STYLE_PROMPTS` của Exp-5 LoRA |
| `/api/v1/caption` | `POST` | Sinh chú thích (`lstm_attention`, `modern_transformer`, `siglip_transformer`, `vlm_lora`) + XAI + Edge-TTS |
| `/api/v1/arena` | `POST` | Đấu trường so sánh song song 3 thế hệ kiến trúc |
| `/api/v1/search`, `/api/v1/search-image` | `POST` | Tìm kiếm ảnh lai tiếng Việt (Hybrid RRF / Dense / BM25) và tìm ảnh tương tự |
| `/api/v1/qualitative` | `GET` | Tra cứu Top-20 Best / Top-20 Worst kèm điểm CIDEr-D và nhóm lỗi |
| `/api/v1/batch-caption` | `POST` | Chú thích hàng loạt ZIP → SEO Alt-Text CSV |

- **Các lớp phòng thủ bảo mật (`src/vicaption/utils/security.py`):**
  - Giới hạn kích thước upload đọc theo luồng (`10 MiB` ảnh, `50 MiB` ZIP → HTTP `413`).
  - Kiểm tra magic bytes (`JPEG`, `PNG`, `WEBP`, `BMP` → HTTP `415`), khóa thread-safe `PIL.Image.MAX_IMAGE_PIXELS` chống decompression bomb (`≤ 25 MP`, `≤ 8192 px`) và tách sạch EXIF/metadata.
  - Chống **Zip Slip** (chặn `..`, đường dẫn tuyệt đối, ký tự điều khiển `\r`/`\n`/`\0`, symlink/device file, mã hóa), chống **ZIP Bomb** (giới hạn tổng `500` entry / `100` ảnh, `150 MiB` giải nén, tỷ lệ nén `≤ 100x` theo cả từng tệp lẫn toàn gói kèm streaming cap chống giả mạo header) và chống **CSV Formula / Newline Injection**.
  - Security Headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Cache-Control: no-store`, `Content-Security-Policy` trên `/api/*`), CORS allowlist (`VICAPTION_CORS_ORIGINS`), allowlist tham số trên cả FastAPI & Gradio, và tệp tạm ngẫu nhiên có giới hạn tự dọn dẹp.

## Huấn luyện Overnight trên Kaggle GPU (GitHub → Kaggle → HF Hub)

Notebook [notebooks/kaggle_overnight_runner.ipynb](notebooks/kaggle_overnight_runner.ipynb) kéo code trực tiếp từ GitHub, chạy toàn bộ **Exp-1 → Exp-5**, xây chỉ mục **SigLIP-2 Hybrid Search**, xuất báo cáo `benchmark_results.md`, nén `vicaption_kaggle_artifacts.zip` và tự động backup lên Hugging Face Hub:

```bash
# Đẩy trực tiếp bằng Kaggle CLI (sau khi cấu hình ~/.kaggle/kaggle.json):
kaggle kernels push -p notebooks
```

## Kiểm thử, Type Checking & Coverage

```bash
ruff check src scripts tests
mypy src/vicaption
pytest tests/ -v --cov=vicaption --cov-report=term-missing
```

## Giấy phép

Phát hành theo giấy phép **Apache-2.0**.
