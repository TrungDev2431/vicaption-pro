# ViCaption-Pro v2.0

[![CI](https://github.com/TrungDev2431/vicaption-pro/actions/workflows/ci.yml/badge.svg)](https://github.com/TrungDev2431/vicaption-pro/actions/workflows/ci.yml)
[![CD](https://github.com/TrungDev2431/vicaption-pro/actions/workflows/cd.yml/badge.svg)](https://github.com/TrungDev2431/vicaption-pro/actions/workflows/cd.yml)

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

## Kết quả Thực nghiệm Chính thức (Kaggle Version 5 — Đa miền `UIT-ViIC + KTVIC`, 993 ảnh Test)

> **Cấu hình chính:** Commit `04641bc`, `2× Tesla T4`, `7,943` ảnh sạch khử trùng lặp pHash xuyên bộ dữ liệu (`5,957` train / `993` val / `993` test).  
> **Đánh giá Canonical:** `beam_size=3`, Unicode NFC, detokenized đồng nhất (`BLEU-1..4`, `ROUGE-L`, `CLIPScore`, `BERTScore-F1`, `Div-1/2` ∈ `[0, 100]`; `CIDEr-D = raw × 100`). `CLIPScore` dùng `google/siglip2-base-patch16-224`; `BERTScore-F1` dùng `bkai-foundation-models/vietnamese-bi-encoder`.

### 1. Chế độ Syllable (Tiếng Việt chuẩn — `N = 993`)

| Experiment | Kiến trúc & Tokenizer | BLEU-1 | BLEU-4 | **CIDEr-D** | ROUGE-L | CLIPScore | RefCLIP | BERT-F1 | Div-1 / Div-2 | Latency (ms) | Params |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `exp1_cnn_lstm_attn_xe` | ConvNeXt-Small + Adaptive LSTM-Attn (Word) | **71.53** | 42.93 | 123.46 | 59.10 | 27.90 | 42.32 | 64.79 | 2.37 / 5.89 | **34.40** | 55.38M |
| `exp2a_cnn_transformer_word_xe` | ConvNeXt-Small + Modern Transformer (Word) | 71.38 | 42.19 | 120.24 | 59.21 | 28.13 | 42.57 | 64.50 | 2.30 / 6.37 | 194.88 | 54.89M |
| `exp2b_cnn_transformer_bpe_xe` | ConvNeXt-Small + Modern Transformer (BPE) | 71.46 | 42.49 | 122.26 | 59.25 | 28.17 | 42.50 | **65.05** | 2.42 / 6.39 | 215.74 | 54.97M |
| `exp3_siglip_transformer_xe` | SigLIP-2 Base + Modern Transformer (Word, XE) | 70.73 | 42.82 | 124.74 | 59.28 | 28.35 | 42.84 | 64.30 | 2.32 / 6.19 | 199.03 | 98.32M |
| **`exp4_siglip_transformer_scst`** | **SigLIP-2 Base + Modern Transformer (SCST)** | 71.51 | **43.23** | **126.95** | **59.70** | **28.55** | **43.06** | 64.48 | 1.97 / 5.01 | 194.02 | 98.32M |
| **`exp5_siglip_lora_vlm`** | **SigLIP-2 + MLP + Qwen2.5-0.5B LoRA (Multi-Style)** | 70.08 | 39.70 | 111.96 | 58.06 | 28.05 | 42.33 | 63.48 | **2.98 / 8.68** | 172.01 | 598.39M (1.8% LoRA) |

### 2. Chế độ Word-Segmented (`pyvi` từ ghép tiếng Việt)

| Experiment | BLEU-1 | BLEU-4 | **CIDEr-D** | ROUGE-L |
| :--- | ---: | ---: | ---: | ---: |
| `exp1_cnn_lstm_attn_xe` | 68.55 | 37.11 | 106.40 | 56.17 |
| `exp2a_cnn_transformer_word_xe` | 68.29 | 36.92 | 103.84 | 56.34 |
| `exp2b_cnn_transformer_bpe_xe` | 67.91 | 36.72 | 104.70 | 55.74 |
| `exp3_siglip_transformer_xe` | 68.17 | 37.71 | 108.84 | 56.48 |
| **`exp4_siglip_transformer_scst`** | **69.15** | **37.79** | **110.43** | **57.11** |
| `exp5_siglip_lora_vlm` | 65.76 | 32.81 | 94.06 | 53.53 |

### 3. Kiểm định Thống kê & Tối ưu ONNX CPU

- **Bootstrap (`B = 10,000`) + Wilcoxon + Holm-Bonferroni (`N = 993`):**
  - `exp1 → exp4 (SCST)`: cải thiện có ý nghĩa thống kê trên **CLIPScore** (`+0.65`, `** / ***`, `p_boot_holm = 0.0063`) và **RefCLIPScore** (`+0.74`, `* / ***`, `p_boot_holm = 0.0208`).
  - `exp5_siglip_lora_vlm` (đã xuất/tải đầy đủ `encoder_proj.safetensors` + `projector.safetensors` + `lora_adapter/`) phục hồi hoàn toàn khi nạp cục bộ, **tương đương về ngữ nghĩa ảnh–văn bản** với `exp1` (`CLIPScore +0.15 ns`, `RefCLIPScore +0.01 ns`) và đạt **độ đa dạng cao nhất** (`Div-1 = 2.98`, `Div-2 = 8.68`).
- **ONNX FP32 & INT8 CPU:**
  - **ConvNeXt-Small (`exp1`, Kaggle v5):** `190.33 MB → 54.93 MB` (**nhỏ hơn `3.46×`**), cosine `0.9674` (grid) / `0.9699` (global) → **`pass_high_fidelity`**; ORT-FP32 đạt `99.23 ms` (`1.26×` vs PyTorch `124.77 ms`), ORT-INT8 `100.81 ms` (`1.24×`).
  - **SigLIP-2 Base (`exp4`, benchmark cục bộ Gói B):** **ORT-FP32 lossless** đạt `117.45 ms` (**nhanh hơn `1.40×`** so với PyTorch `163.89 ms`, `cos = 1.000000`); dynamic INT8 (`2.02×`, `95.79 MB`) bị gắn cờ `degraded_outlier_sensitive` (`grid cos = 0.6176`), khuyến nghị dùng **ORT-FP32** cho CPU production với SigLIP-2.

### 4. SigLIP-2 Contrastive & Hybrid Search chống rò rỉ

**Fine-tune SigLIP-2 Contrastive (`8` epoch, `5,957` train / `993` val / `993` test):**

| Mốc đánh giá (Test `N = 993`) | R@1 | R@5 | R@10 | MRR | Median Rank |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Zero-shot `google/siglip2-base-patch16-224` | 20.44% | 39.88% | 50.25% | 30.25% | 10.0 |
| **Sau Contrastive (`siglip_contrastive`)** | **33.23%** (`+12.79`) | **58.41%** (`+18.53`) | **70.09%** (`+19.84`) | **45.46%** (`+15.21`) | **3.0** |

**Hybrid Search chống rò rỉ (`bm25_source = "generated_only"`, `test_gt_in_bm25 = false`, RRF `dense = 0.95` / `bm25 = 0.05`, `k = 20`):**

| Không gian tìm kiếm | Chế độ | R@1 | R@5 | R@10 | MRR | Median Rank |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Full Gallery (`7,943` ảnh) | `dense` (Contrastive SigLIP-2) | **12.79%** | 28.90% | 35.65% | **20.90%** | 25.0 |
| Full Gallery (`7,943` ảnh) | `bm25` (Generated-only) | 0.91% | 2.11% | 4.93% | 2.30% | 614.0 |
| Full Gallery (`7,943` ảnh) | `hybrid_rrf` | **12.79%** | **29.10%** | **36.05%** | 20.82% | 25.0 |
| Test Gallery (`993` ảnh) | `dense` (Contrastive SigLIP-2) | **33.33%** | 58.31% | 70.19% | **45.49%** | 3.0 |
| Test Gallery (`993` ảnh) | `bm25` (Generated-only) | 5.24% | 15.21% | 21.45% | 10.97% | 66.0 |
| Test Gallery (`993` ảnh) | `hybrid_rrf` | 32.63% | **58.61%** | **70.39%** | 45.06% | 3.0 |

*(So với Kaggle v3 `UIT-ViIC` 3,619 ảnh có `Dense R@1 = 5.52%`, bản v5 đa miền tăng **`2.32×`** trên Full Gallery dù kho ảnh lớn hơn `2.20×`.)*

> **Tham chiếu lịch sử — Kaggle v3 (`UIT-ViIC` đơn miền, 452 ảnh sạch sau Gói A):** `exp4_siglip_transformer_scst` đạt `BLEU-4 = 49.83`, **`CIDEr-D = 137.75`**, `ROUGE-L = 67.17` (`SCST` vượt `exp3` `+10.60*`, `95% CI [+2.83, +18.60]`, Boot Holm `p = 0.0468`).

---

## Checkpoints trên Hugging Face Hub

Toàn bộ 6 checkpoint **Kaggle Version 5** (`exp1..exp5`, gồm `encoder_proj.safetensors` lossless của Exp-5), delta **`siglip_contrastive/contrastive_delta.safetensors`**, tokenizer Word/BPE, chỉ mục tìm kiếm lai chống rò rỉ (`bm25_tokens.json` + `embeddings.safetensors`), báo cáo kiểm định thống kê, mẫu Multi-Style và ONNX FP32/INT8 được lưu trữ tại:

- **Hugging Face Hub:** [`trantrung2435/vicaption-pro-v2`](https://huggingface.co/trantrung2435/vicaption-pro-v2)

```bash
# Tải toàn bộ checkpoint về máy (FastAPI & Gradio tự động nhận diện outputs/kaggle_v5/)
hf download trantrung2435/vicaption-pro-v2 --local-dir outputs/kaggle_v5

# Hoặc đẩy checkpoint mới từ máy lên Hugging Face Hub
python scripts/push_to_hf_hub.py --repo_id <username>/vicaption-pro-v2 --artifacts_root outputs/kaggle_v5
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

# Hoặc Docker Compose v2 (mặc định PyTorch CPU nhẹ; truyền --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 nếu build GPU)
docker compose up --build -d
```

### CI/CD trên GitHub Actions

- **CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** tự động chạy `ruff`, `mypy src/vicaption`, và `pytest --cov=vicaption` trên mọi push/PR vào `main` và `dev`.
- **CD ([`.github/workflows/cd.yml`](.github/workflows/cd.yml)):** tự động build song song Docker image `api` & `ui` (`TORCH_INDEX_URL=cpu`), chạy **container smoke test offline** (`/health` & `build_demo()`), đẩy image lên **GitHub Container Registry (GHCR)** (`ghcr.io/<owner>/vicaption-pro-{api,ui}`), và hỗ trợ đồng bộ tùy chọn lên **Hugging Face Space** qua `workflow_dispatch` hoặc biến `HF_SPACE_ID` + secret `HF_TOKEN`.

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
