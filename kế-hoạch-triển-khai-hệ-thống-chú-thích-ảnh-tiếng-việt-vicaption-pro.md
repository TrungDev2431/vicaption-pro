# 🚀 ViCaption-Pro v2.0: Hệ thống Chú thích Ảnh & Tìm kiếm Đa phương thức Tiếng Việt (Master AI-Executable Blueprint)

> **Phiên bản:** `2.0.0` (Senior Production & Research Blueprint — **Chưa sinh code, chờ duyệt**)  
> **Vai trò tài liệu:** Bản thiết kế kiến trúc phần mềm, công thức huấn luyện học sâu (Deep Learning Recipe) và **Runbook thực thi tự động từ đầu đến cuối (End-to-End AI Agent Specification)**. Bất kỳ AI Coding Agent (Antigravity, Claude Code, Cursor, Windsurf) hoặc nhóm kỹ sư nào cũng có thể đọc tuần tự từ **Phase 0 $\rightarrow$ Phase 7**, tự kiểm thử từng cổng **Definition of Done (DoD)** và hoàn thiện sản phẩm mã nguồn mở đạt chuẩn công bố & triển khai thực tế.

---

## 0. Đối chiếu Yêu cầu Đề tài & Kiểm toán Bản Kế hoạch v1.0

### 0.1. Ma trận Đáp ứng Yêu cầu Đề tài

| Hạng mục đề tài | Yêu cầu gốc | Giải pháp trong ViCaption-Pro v2.0 | Trạng thái |
| :--- | :--- | :--- | :--- |
| **Đầu vào / Đầu ra** | Ảnh RGB $\rightarrow$ 1 câu mô tả tiếng Việt | Pipeline chuẩn hóa RGB, hỗ trợ suy luận đơn lẻ, theo lô (batch), webcam trực tiếp, kèm kiểm soát phong cách câu | Đáp ứng & Mở rộng |
| **Dữ liệu** | `UIT-ViIC`, `KTVIC`, hoặc `MS-COCO` dịch sang tiếng Việt | Unified Data Adapter hỗ trợ cả 3 nguồn + chuẩn hóa `CanonicalSample` JSONL + lọc nhiễu bản dịch bằng Multilingual CLIPScore + khử trùng lặp ảnh (pHash) | Đáp ứng 100% |
| **Yêu cầu tối thiểu 1** | CNN Encoder + LSTM có Attention | `ConvNeXt-Small / ResNet-101` + **Adaptive Spatial Bahdanau Attention** (có cổng Visual Sentinel $\beta_t$, khởi tạo $(h_0, c_0)$ từ global feature, Scheduled Sampling) | Vượt chuẩn |
| **Yêu cầu tối thiểu 2** | So sánh với Transformer Decoder | So sánh công bằng trên cùng Encoder & cùng giao thức tách từ với **Transformer Decoder** (hỗ trợ cả bản chuẩn Vaswani Pre-Norm và bản hiện đại **RoPE + RMSNorm + SwiGLU + FlashAttention SDPA + KV-Cache**) | Vượt chuẩn |
| **Đánh giá bắt buộc** | `BLEU` và `CIDEr` | `BLEU-1..4`, `CIDEr-D` (chuẩn hóa tách từ kép âm tiết & từ ghép) + mở rộng `ROUGE-L`, `METEOR`, `Multilingual CLIPScore`, `PhoBERT BERTScore`, `Div-n` & `Latency/VRAM` | Vượt chuẩn |
| **Mở rộng 1** | Dùng CLIP hoặc mô hình đa ngôn ngữ làm Encoder | **Tier 3 SOTA**: `SigLIP-2` / `Multilingual-CLIP` (`OpenCLIP` / `Jina-CLIP-v2`) + `MLP-2xGELU / Perceiver Resampler` + Vietnamese LM (`BARTpho` / `Qwen2.5-0.5B`) tinh chỉnh bằng **LoRA** | Sáng tạo cao |
| **Mở rộng 2** | Xây ứng dụng tìm ảnh bằng câu tiếng Việt | **Hybrid Cross-Modal Search Engine**: Tìm kiếm 2 chiều (`Text -> Image` & `Image -> Image`) kết hợp **Qdrant / FAISS** (Dense Vector) + **BM25 Tiếng Việt** (Sparse) qua thuật toán **Reciprocal Rank Fusion (RRF)** | Sáng tạo cao |
| **Phân công nhóm** | (1) Dữ liệu & Tokenizer; (2) LSTM-Attention; (3) Transformer & Đánh giá | Thiết kế **Interface Contracts (`Protocol` / `Dataclass`)** cứng ngay từ Phase 0 để 3 thành viên code song song không xung đột Git | Chuẩn Senior |

### 0.2. Các Lỗ hổng Kỹ thuật trong Bản v1.0 Đã Được Khắc phục ở v2.0

1. **Lỗi bất đối xứng Tokenizer làm sai lệch điểm BLEU/CIDEr:** Bản v1.0 dùng `pyvi` (`bóng_đá`) cho LSTM nhưng dùng `BPE` cho Transformer mà không có bước **Detokenize $\rightarrow$ Re-tokenize thống nhất** khi chấm điểm. Bản v2.0 bổ sung **Canonical Evaluation Protocol** chấm điểm trên cả mức âm tiết (syllable) và từ ghép (word-segmented).
2. **Lỗi `PhoBERT` không tách từ trước và lỗi `pycocoevalcap` trên Windows:** `PhoBERT` bắt buộc đầu vào đã tách từ bằng `pyvi`/`rdrsegmenter`; `PTBTokenizer` của `pycocoevalcap` gọi Java dễ lỗi UTF-8 tiếng Việt trên Windows. Bản v2.0 thay bằng bộ tiền xử lý Python thuần chuẩn UTF-8 NFC trước khi đưa vào `Bleu` và `Cider`.
3. **Bẫy lặp từ trong SCST (Reinforcement Learning):** Tối ưu CIDEr thuần dễ sinh câu lặp vô nghĩa (*"...trên sân cỏ sân cỏ"*). Bản v2.0 nâng cấp lên **Multi-sample SCST ($K=5$ samples mean baseline)** dùng **CIDEr-D** với bảng tần suất `IDF` tính trước trên tập Train, kết hợp **XE Anchor Loss ($0.1 \cdot \mathcal{L}_{XE}$)**.
4. **Tốc độ huấn luyện chậm trên GPU phổ thông (Colab/Kaggle T4):** Bản v2.0 bổ sung **Dual-Mode Feature Caching** (lưu trước đặc trưng không gian ảnh ra `.safetensors` / `memmap`), giúp huấn luyện Decoder & chạy SCST nhanh gấp **5–8 lần** và tiết kiệm **70% VRAM**.
5. **Ảo giác (Hallucination) khi sinh mô tả:** Bổ sung **CLIP-Reranked Beam Search (Contrastive Reranking)** chấm điểm chéo giữa xác suất ngôn ngữ và độ tương đồng ảnh-văn bản của SigLIP/CLIP ngay lúc suy luận.

---

## 1. Đề xuất Cải tiến Sáng tạo & Công nghệ Hiện đại Nhất (2026 Tech Stack)

### 1.1. 6 Đột phá Sáng tạo Tạo Khác biệt Tuyệt đối

1. **Lộ trình Kiến trúc 3 Tầng Có Đối chứng Khoa học (Controlled Ablation Matrix):**
   * Để bài báo cáo khoa học thuyết phục tuyệt đối, hệ thống tách bạch rõ **ảnh hưởng của Decoder** và **ảnh hưởng của Encoder**:
     * `Exp-1 (Baseline)`: `ConvNeXt-Small` + `Adaptive LSTM-Attention` (Word Tokenizer).
     * `Exp-2 (Fair Decoder Comparison)`: **Cùng** `ConvNeXt-Small` + `Modern Transformer Decoder` $\rightarrow$ Chứng minh thuần túy sức mạnh của Transformer so với LSTM.
     * `Exp-3 (Vision Backbone Upgrade)`: `SigLIP-2 / Multilingual-CLIP` + `Modern Transformer Decoder` (XE Loss).
     * `Exp-4 (RL Optimization)`: `Exp-3` + **Multi-sample SCST (CIDEr-D + XE Anchor)**.
     * `Exp-5 (SOTA VLM Bridge)`: `SigLIP-2` + `2-Layer MLP / Perceiver Projector` + `Pretrained Vietnamese Decoder + LoRA`.
2. **CLIP-Reranked Decoding & Hallucination Guard (Chống ảo giác thời gian thực):**
   * Sinh $B=5$ ứng viên từ Beam Search, sau đó xếp hạng lại bằng hàm mục tiêu kép:
     $$\text{Score}(y \mid x) = (1 - \beta) \cdot \frac{1}{|y|^\alpha} \log P_{\theta}(y \mid x) + \beta \cdot \cos\big(E_{\text{img}}(x), E_{\text{txt}}(y)\big)$$
   * Hiển thị trực tiếp huy hiệu **Độ tin cậy Thị giác (Grounding Confidence %)** trên giao diện; cảnh báo nếu mô hình mô tả chi tiết không có thật trong ảnh.
3. **Interactive Word-to-Region Visual Grounding (XAI thế hệ mới):**
   * Không chỉ xuất lưới ảnh tĩnh kiểu cũ: khi người dùng **bấm hoặc di chuột vào từng từ tiếng Việt** trong câu mô tả (VD: *"chiếc xe đạp"*, *"bãi biển"*), giao diện làm sáng mượt vùng không gian tương ứng trên ảnh gốc (từ trọng số Bahdanau $\alpha_t$ của LSTM hoặc **Cross-Attention Rollout** của các tầng cuối Transformer).
4. **Hybrid Bi-Directional Search (Dense Vector + Vietnamese BM25 + RRF):**
   * Kết hợp tìm kiếm ngữ nghĩa sâu (Multilingual-CLIP / SigLIP-2 trong **Qdrant / FAISS**) với tìm kiếm từ khóa chính xác tiếng Việt (**BM25** trên kho caption tự động sinh ra) thông qua **Reciprocal Rank Fusion (RRF)**:
     $$\text{RRF}(d) = \frac{w_{\text{dense}}}{k + \text{rank}_{\text{dense}}(d)} + \frac{w_{\text{bm25}}}{k + \text{rank}_{\text{bm25}}(d)}, \quad k = 60$$
   * Hỗ trợ cả **Tìm ảnh bằng câu tiếng Việt**, **Tìm ảnh tương tự bằng ảnh mẫu**, và **Lọc theo miền/chủ đề**.
5. **Multi-Style & Accessibility Prompting (Đa phong cách mô tả):**
   * Hỗ trợ 4 chế độ đầu ra thực tiễn: `Tiêu chuẩn (COCO-style)`, `Trợ lý Khiếm thị (ưu tiên khoảng cách, vật cản, hành động chính + đọc giọng nói Neural TTS)`, `Thương mại điện tử / SEO (mô tả thuộc tính sản phẩm & alt-text)`, `Chi tiết giàu ngữ cảnh`.
6. **Ứng dụng Chuẩn MCP-Ready (`Gradio MCP Server`):**
   * Bật tính năng `mcp_server=True` trên Gradio / FastAPI, biến toàn bộ hệ thống ViCaption-Pro thành một **Model Context Protocol (MCP) Server** để các AI Agent khác (Claude Desktop, Cursor, Antigravity) có thể gọi trực tiếp công cụ chú thích ảnh và tìm kiếm ảnh tiếng Việt.

### 1.2. Hệ sinh thái Công cụ Hiện đại Nhất (Modern Engineering Stack)

| Tầng công nghệ | Công cụ chọn lọc | Lý do kỹ thuật (Senior Rationale) |
| :--- | :--- | :--- |
| **Quản lý gói & Môi trường** | `uv` + `pyproject.toml` | Nhanh hơn `pip/poetry` 10–50 lần, khóa phiên bản tuyệt đối bằng `uv.lock`. |
| **Chất lượng mã nguồn** | `ruff` + `mypy` + `pytest` | Thay thế hoàn toàn `flake8/black/isort`; kiểm tra kiểu tĩnh chặt chẽ. |
| **Cấu hình & CLI** | `Hydra` / `OmegaConf` + `Pydantic v2` | Validate cấu hình YAML bằng kiểu dữ liệu nghiêm ngặt trước khi chiếm GPU; override tham số dòng lệnh linh hoạt. |
| **Deep Learning Core** | `PyTorch 2.4+` (`SDPA`, `torch.compile`, `amp.autocast`) | Tăng tốc Attention 2–3x nhờ FlashAttention/Memory-Efficient kernel tích hợp sẵn. |
| **Vision & Multimodal** | `timm`, `open-clip-torch`, `transformers`, `peft` | Truy cập liền mạch `ConvNeXt`, `ViT`, `SigLIP-2`, `Jina-CLIP-v2`, và `LoRA`. |
| **Lưu trữ Trọng số** | `safetensors` + `Hugging Face Hub` | Không dùng pickle độc hại, nạp trọng số zero-copy cực nhanh. |
| **Tối ưu Suy luận** | `KV-Cache` + `ONNX Runtime` (INT8 Dynamic Quantization) | Giảm độ trễ suy luận trên CPU xuống $< 250\text{ms}$ để chạy mượt trên Hugging Face Spaces miễn phí. |
| **Vector & Hybrid Search** | `Qdrant` (Local/Docker) hoặc `FAISS` + `rank-bm25` | Tìm kiếm $< 20\text{ms}$ trên hàng trăm nghìn ảnh không cần cài đặt DB phức tạp khi dev. |
| **Theo dõi Thực nghiệm** | `Weights & Biases (W&B)` + `TensorBoard` fallback | Log metric, biểu đồ attention, bảng so sánh câu dự đoán qua từng epoch (chạy được cả chế độ offline). |
| **Backend, UI & Voice** | `FastAPI` (Async Lifespan) + `Gradio 5+` + `edge-tts` | Tách biệt rõ API microservice và giao diện tương tác; đọc giọng Việt tự nhiên (`HoaiMy` / `NamMinh`) miễn phí. |
| **Triển khai** | `Docker Multi-stage` + `compose.yaml` (Compose v2) + `GitHub Actions` | Chuẩn container hóa hiện đại có `healthcheck`, tự động chạy unit test trên mỗi Pull Request. |

---

## 2. Ứng dụng Thực tế & Thiết kế Demo Mã nguồn mở Toàn diện

### 2.1. 5 Kịch bản Ứng dụng Thực tế Có Giá trị Kinh tế & Xã hội

1. **Trợ lý Thị giác Việt cho Người khiếm thị (`ViSight Assistant`):**
   * **Luồng hoạt động:** Chụp ảnh từ camera điện thoại/webcam $\rightarrow$ Sinh câu mô tả tiếng Việt rõ ràng về chủ thể, hành động, bối cảnh $\rightarrow$ Đọc thành tiếng qua `edge-tts` trong $< 500\text{ms}$.
2. **Tự động hóa SEO & Tìm kiếm Sản phẩm Thương mại Điện tử (`E-Commerce Alt-Text & Visual Catalog`):**
   * **Luồng hoạt động:** Shop tải lên tệp `.zip` gồm 1.000 ảnh sản phẩm $\rightarrow$ Hệ thống xuất file `catalog_captions.csv` chứa thẻ `alt-text` tiếng Việt chuẩn SEO và lập chỉ mục tìm kiếm tự nhiên (VD: *"balo da màu nâu đeo chéo nam"*).
3. **Quản trị Kho Tư liệu Báo chí & Truyền thông (`Newsroom Smart DAM`):**
   * **Luồng hoạt động:** Tự động chú thích và lập chỉ mục kho ảnh sự kiện, thể thao, đời sống; phóng viên tìm lại bức ảnh cần dùng chỉ trong tích tắc bằng câu mô tả tiếng Việt mà không cần gắn tag thủ công.
4. **Học liệu Trực quan Song ngữ / Giáo dục Trẻ em (`Interactive Visual Vocabulary`):**
   * **Luồng hoạt động:** Trẻ tải ảnh đời thực lên $\rightarrow$ Hệ thống sinh câu tiếng Việt chuẩn ngữ pháp $\rightarrow$ Trẻ bấm vào từng từ ghép để xem vùng vật thể tương ứng sáng lên trên ảnh và nghe phát âm.
5. **Nhật ký Sự kiện Camera Thông minh (`Semantic Video/CCTV Summarizer`):**
   * **Luồng hoạt động:** Trích xuất khung hình chính (keyframe) mỗi 5 giây từ video $\rightarrow$ Biến luồng video dài thành nhật ký văn bản tiếng Việt có thể tìm kiếm theo thời gian (*"14:22 - Một người giao hàng mặc áo vàng đứng trước cổng"*).

### 2.2. Thiết kế Chi tiết Giao diện Demo 4 Tab (Open-Source Flagship Showcase)

Ứng dụng `ui/app.py` (kết nối trực tiếp hoặc qua `FastAPI`) được thiết kế thành **4 Tab chuyên nghiệp**:

```mermaid
flowchart TD
    User(["Người dùng / Giám khảo / AI Agent (MCP)"]) --> UI["Gradio 5 Web Studio & MCP Endpoint"]
    UI --> T1["Tab 1: Studio Chú thích & XAI Grounding"]
    UI --> T2["Tab 2: Tìm kiếm Ảnh Lai Tiếng Việt (Hybrid Search)"]
    UI --> T3["Tab 3: Đấu trường Kiến trúc (3-Model Live Arena)"]
    UI --> T4["Tab 4: Dashboard Benchmark & Xuất Batch SEO"]

    T1 --> |"Upload / Webcam / Sample"| CapSvc["Captioning Service (KV-Cache + CLIP Rerank)"]
    CapSvc --> |"Interactive Word-Click"| Heatmap["2D Attention Rollout Overlay"]
    CapSvc --> |"Async Stream"| TTS["Edge-TTS (HoaiMy / NamMinh)"]

    T2 --> |"Câu tiếng Việt hoặc Ảnh mẫu"| SearchSvc["Hybrid Search (Qdrant/FAISS + BM25 RRF)"]
    T3 --> |"Chạy song song"| ArenaSvc["CNN-LSTM vs Transformer vs CLIP-LoRA"]
    T4 --> |"JSON/Markdown Reports + ZIP Batch"| BatchSvc["Leaderboard & CSV Alt-Text Exporter"]
```

* **Tab 1 — Studio Chú thích Ảnh & Giải thích Mô hình (Captioning & XAI Grounding):**
  * **Cột trái:** Khung tải ảnh / chụp Webcam + Bộ ảnh mẫu đa dạng (Thể thao `UIT-ViIC`, Đời sống `KTVIC`, Đường phố Việt Nam) + Chọn mô hình + Thanh trượt `Beam Size (1..5)`, `CLIP-Rerank Weight`, chọn giọng đọc `Nữ (Hoài My)` / `Nam (Nam Minh)`.
  * **Cột phải:** Câu tiếng Việt sinh ra + Huy hiệu `CLIP Confidence (%)` + `Latency (ms)` + Trình phát âm thanh TTS + **Bộ chọn từ tương tác (`gr.Radio` / Custom HTML Chips)**: bấm vào từ nào trong câu, ảnh bên dưới hiển thị **Attention Heatmap** của đúng từ đó!
* **Tab 2 — Tìm kiếm Ảnh Đa phương thức Lai (Vietnamese Text & Reverse Image Search):**
  * Thanh tìm kiếm tiếng Việt tự nhiên (có gợi ý truy vấn mẫu) + Tuỳ chọn tìm bằng ảnh tải lên (Image-to-Image) + Chuyển đổi chế độ `Dense Vector Only` vs `Hybrid (Vector + BM25 RRF)` để người xem thấy rõ sự cải thiện độ chính xác + Lưới ảnh kết quả `gr.Gallery` hiển thị điểm tương đồng và caption gốc.
* **Tab 3 — Đấu trường So sánh Trực tiếp 3 Thế hệ Mô hình (Model Arena — Điểm nhấn Bảo vệ Đồ án):**
  * Chỉ với **1 cú nhấp chuột** trên một bức ảnh bất kỳ, chạy đồng thời cả 3 mô hình:
    1. `Tier 1: ConvNeXt + Adaptive LSTM-Attention`
    2. `Tier 2: ViT/ConvNeXt + Modern Transformer Decoder`
    3. `Tier 3: SigLIP-2 + Transformer/LoRA + SCST`
  * Hiển thị 3 thẻ song song so sánh: **Câu mô tả**, **Bản đồ Attention tổng hợp**, **Điểm CLIPScore**, **Tốc độ suy luận (ms)** và **Số lượng tham số**.
* **Tab 4 — Bảng xếp hạng Thực nghiệm & Xử lý Hàng loạt (Benchmark & Batch SEO Tool):**
  * Hiển thị trực quan bảng điểm `BLEU-1..4`, `CIDEr-D`, `ROUGE-L`, `METEOR`, `CLIPScore`, `BERTScore`, biểu đồ Pareto (Độ chính xác vs Tốc độ), trình xem 20 ca tốt nhất / 20 ca lỗi điển hình, và công cụ tải lên file `.zip` ảnh để tải về file `.csv` chú thích tiếng Việt hàng loạt.

---

## 3. Kiến trúc Phần mềm Chuẩn Senior (Production Architecture & Contracts)

### 3.1. Sơ đồ Kiến trúc Tổng thể

```mermaid
flowchart LR
    subgraph DataLayer["1. Data & Feature Layer"]
        Raw["UIT-ViIC / KTVIC / COCO-Vi"] --> Prep["Canonical Adapter + NFC + pHash Dedup"]
        Prep --> Splits["JSONL Splits + CIDEr IDF Cache"]
        Splits --> FeatCache["Optional Safetensors Grid Feature Cache"]
    end

    subgraph ModelLayer["2. Unified Modeling & Training Layer"]
        Enc["VisualEncoder Protocol\n(ResNet101 / ConvNeXt / ViT / SigLIP-2)"]
        Dec1["AdaptiveLSTMAttentionDecoder"]
        Dec2["ModernTransformerDecoder (RoPE + KV-Cache)"]
        Dec3["VLM LoRA Bridge (Projector + Vi-LM)"]
        Enc --> Dec1 & Dec2 & Dec3
        Loss["Stage 1: LabelSmoothing XE + DoublyStochastic\nStage 2: Multi-Sample SCST (CIDEr-D) + XE Anchor"]
        Dec1 & Dec2 & Dec3 --> Loss
    end

    subgraph ServingLayer["3. Inference, Retrieval & Serving Layer"]
        Registry["Checkpoint & ONNX Runtime Registry"]
        Qdrant["Qdrant / FAISS + BM25 Hybrid Index"]
        API["FastAPI Backend (/api/v1/*)"]
        Gradio["Gradio 5 UI + MCP Server"]
        Registry --> API
        Qdrant --> API
        API --> Gradio
    end

    DataLayer --> ModelLayer --> ServingLayer
```

### 3.2. Cấu trúc Thư mục Chuẩn Modular Monorepo (`src/` Layout)

```text
vicaption-pro/
├── configs/
│   ├── config.yaml                     # Root Hydra config (seed, paths, hardware profile)
│   ├── data/
│   │   ├── uit_viic.yaml               # Cấu hình UIT-ViIC (3,850 ảnh)
│   │   ├── ktvic.yaml                  # Cấu hình KTVIC (~5,000 ảnh)
│   │   └── coco_vi_combined.yaml       # Cấu hình kết hợp + lọc CLIPScore
│   ├── model/
│   │   ├── exp1_cnn_lstm_attn.yaml     # Tier 1: ConvNeXt/ResNet + Adaptive LSTM-Attention
│   │   ├── exp2_cnn_transformer.yaml   # Tier 2a: Cùng CNN Encoder + Transformer Decoder (Fair Ablation)
│   │   ├── exp3_siglip_transformer.yaml# Tier 2b: SigLIP-2/CLIP + Transformer Decoder
│   │   └── exp4_siglip_lora_vlm.yaml   # Tier 3: SigLIP-2 + MLP Projector + Vi-LM (LoRA)
│   └── train/
│       ├── stage1_xe.yaml              # Teacher Forcing / Scheduled Sampling + AMP + EMA
│       └── stage2_scst.yaml            # Multi-sample SCST (CIDEr-D) + XE Anchor
├── data/                               # Git-ignored (chỉ giữ README hướng dẫn & mẫu thử nhỏ)
│   ├── raw/
│   ├── canonical/                      # train.jsonl, val.jsonl, test.jsonl, cider_idf.pkl
│   ├── tokenizers/                     # word_vocab.json, subword_tokenizer/
│   ├── feature_cache/                  # Safetensors/memmap cached visual tokens (tăng tốc 5-8x)
│   └── search_index/                   # Qdrant local storage / FAISS index + bm25_corpus.pkl
├── src/
│   └── vicaption/
│       ├── __init__.py
│       ├── contracts/                  # HỢP ĐỒNG GIAO TIẾP GIỮA 3 THÀNH VIÊN (Khóa cứng từ Phase 0)
│       │   ├── types.py                # CanonicalSample, BatchTensorContract, EncoderOutput, GenerationOutput
│       │   └── interfaces.py           # BaseTokenizer, BaseVisualEncoder, BaseCaptionDecoder
│       ├── utils/
│       │   ├── reproducibility.py      # set_seed(), deterministic DataLoader worker_init_fn
│       │   ├── text_vn.py              # Chuẩn hóa NFC, dấu câu tiếng Việt, pyvi wrapper an toàn
│       │   └── logging_utils.py        # Rich logger + W&B / TensorBoard unified tracker
│       ├── data/                       # [Phụ trách chính: Thành viên 1]
│       │   ├── adapters.py             # Bộ đọc UIT-ViIC, KTVIC, MS-COCO-Vi -> CanonicalSample
│       │   ├── deduplication.py        # Khử trùng lặp ảnh giữa Train/Val/Test bằng pHash
│       │   ├── tokenizer.py            # ViWordTokenizer (pyvi) & ViSubwordTokenizer (PhoBERT/Qwen/BPE)
│       │   ├── transforms.py           # Albumentations / Torchvision v2 pipelines (Train & Eval)
│       │   ├── feature_extractor.py    # Trích xuất & lưu cache đặc trưng ảnh ra Safetensors
│       │   └── dataset.py              # ViCaptionDataset (RGB & Cached Feature modes) + dynamic collate_fn
│       ├── models/                     # [Phụ trách chính: Thành viên 2 (LSTM) & Thành viên 3 (Transformer/VLM)]
│       │   ├── encoders.py             # TimmCNNEncoder (ResNet101/ConvNeXt), ViTEncoder, SigLIPCLIPEncoder
│       │   ├── lstm_attention.py       # AdaptiveBahdanauAttention + LSTMAttentionDecoder
│       │   ├── transformer_decoder.py  # RoPE, RMSNorm, SwiGLU, FlashAttention SDPA + KV-Cache
│       │   ├── vlm_lora_bridge.py      # MLP/Perceiver Projector + Pretrained Vi-LM với PEFT LoRA
│       │   ├── decoding.py             # Greedy, KV-Cached Beam Search, Nucleus, CLIP-Reranked Decoding
│       │   └── captioner.py            # Unified ViCaptioner (save/load safetensors, forward, generate)
│       ├── training/
│       │   ├── losses.py               # LabelSmoothingXE, DoublyStochasticLoss, MultiSampleSCSTLoss
│       │   ├── ema.py                  # Exponential Moving Average (decay=0.999)
│       │   ├── optim.py                # Differential LR param groups + Linear Warmup Cosine Scheduler
│       │   └── trainer.py              # AMP (bf16/fp16), Grad Accum, Scheduled Sampling, Checkpointing
│       ├── evaluation/                 # [Phụ trách chính: Thành viên 3]
│       │   ├── cider_fast.py           # CIDEr-D tốc độ cao với precomputed IDF (dùng cho cả Eval & SCST)
│       │   ├── metrics.py              # BLEU-1..4, CIDEr-D, ROUGE-L, METEOR, CLIPScore, BERTScore, Div-n
│       │   ├── attention_viz.py        # Upsample Bahdanau alpha & Transformer Cross-Attention Rollout
│       │   └── error_analysis.py       # Xuất Top-20 Best / Worst + phân loại nhóm lỗi định tính
│       ├── retrieval/                  # [Phụ trách chính: Thành viên 1]
│       │   ├── embedder.py             # Multilingual-CLIP / SigLIP-2 L2-normalized image & text encoder
│       │   ├── indexer.py              # Xây dựng Qdrant / FAISS Dense Index + Vietnamese BM25 Index
│       │   └── searcher.py             # Hybrid RRF Search (Text->Image, Image->Image) + Recall@K evaluator
│       ├── api/                        # [Phụ trách chính: Thành viên 2]
│       │   ├── schemas.py              # Pydantic v2 Request/Response models
│       │   ├── services.py             # Thread-safe Model Registry, ONNX Runtime runner, Async Edge-TTS cache
│       │   └── main.py                 # FastAPI app (/health, /api/v1/caption, /api/v1/search, /api/v1/arena)
│       └── ui/                         # [Phụ trách chính: Thành viên 2]
│           └── app.py                  # Gradio 5 Studio 4 Tabs + Word-Click Heatmap + MCP Server
├── scripts/
│   ├── prepare_data.py                 # CLI chuẩn bị dữ liệu, tạo split, build tokenizer & CIDEr IDF
│   ├── cache_features.py               # CLI trích xuất trước đặc trưng ảnh (tùy chọn tăng tốc)
│   ├── train.py                        # CLI huấn luyện Stage 1 (XE) và Stage 2 (SCST)
│   ├── evaluate.py                     # CLI chạy toàn bộ ma trận thực nghiệm -> reports/benchmark.md
│   ├── build_search_index.py           # CLI lập chỉ mục Hybrid Search & đo Recall@1,5,10
│   └── export_onnx.py                  # CLI xuất encoder/decoder sang ONNX + lượng tử hóa INT8
├── tests/
│   ├── conftest.py                     # Fixtures ảnh giả lập RGB & câu tiếng Việt có dấu
│   ├── test_text_and_tokenizer.py      # Kiểm thử chuẩn hóa NFC, encode/decode, special tokens
│   ├── test_dataset_and_splits.py      # Kiểm thử chống rò rỉ dữ liệu (zero leakage) & dynamic padding
│   ├── test_models_and_shapes.py       # Kiểm thử shape, Causal Mask, Attention sum=1, KV-Cache parity
│   ├── test_losses_and_overfit.py      # Kiểm thử Overfit 1 mini-batch & SCST gradient flow
│   ├── test_metrics_and_retrieval.py   # Kiểm thử BLEU/CIDEr tiếng Việt UTF-8 & Hybrid Search RRF
│   └── test_api.py                     # Kiểm thử FastAPI endpoints bằng TestClient
├── docker/
│   ├── Dockerfile.api                  # Multi-stage slim image chạy bằng uv
│   └── Dockerfile.ui                   # Gradio frontend image
├── compose.yaml                        # Chuẩn Docker Compose v2 có healthcheck & named volumes
├── compose.override.yaml               # Cấu hình dev hot-reload (Compose Watch)
├── .github/workflows/ci.yml            # Tự động chạy ruff + mypy + pytest trên mỗi commit/PR
├── .env.example
├── pyproject.toml
└── README.md                           # Tài liệu mã nguồn mở chuẩn Hugging Face / GitHub Trending
```

### 3.3. Hợp đồng Giao diện Cốt lõi (`src/vicaption/contracts/`)

> **Quy tắc Vàng cho AI Agent & Nhóm 3 người:** Mọi module trong `data`, `models`, `training`, `evaluation` **bắt buộc** tuân thủ các cấu trúc dữ liệu dưới đây. Không tự ý đổi tên trường hay chiều Tensor.

```python
# Đặc tả hợp đồng kiểu dữ liệu (chỉ dùng làm thiết kế chuẩn cho Phase 0)
from dataclasses import dataclass
import torch

@dataclass
class CanonicalSample:
    image_id: str                  # Mã định danh duy nhất (VD: "uit_viic_000123")
    image_path: str                # Đường dẫn tương đối từ thư mục gốc dữ liệu
    split: str                     # "train" | "val" | "test"
    captions: list[str]            # Danh sách ~5 câu tiếng Việt đã chuẩn hóa Unicode NFC
    captions_segmented: list[str]  # Danh sách câu đã tách từ ghép bằng pyvi (VD: "chơi bóng_đá")
    domain: str                    # "sports" | "general" | "ecommerce"

@dataclass
class EncoderOutput:
    grid_features: torch.Tensor    # Shape: (B, N_patches, D_enc) - VD: (B, 49, 768) hoặc (B, 196, 768)
    global_feature: torch.Tensor   # Shape: (B, D_enc) - Mean/CLS pooled vector để khởi tạo LSTM / Gating
    spatial_hw: tuple[int, int]    # Kích thước lưới 2D gốc (H_grid, W_grid), VD: (7, 7) hoặc (14, 14)

@dataclass
class DecoderStepOutput:
    logits: torch.Tensor           # Shape: (B, L, Vocab_Size)
    attn_weights: torch.Tensor     # Shape: (B, L, N_patches), tổng theo chiều N_patches bằng 1.0

@dataclass
class CaptionPrediction:
    caption: str                   # Câu tiếng Việt hoàn chỉnh đã detokenize sạch đẹp
    tokens: list[str]              # Danh sách các từ/token hiển thị trên giao diện XAI
    token_heatmaps: list[list[list[float]]]  # Mỗi token ứng với ma trận 2D (H_grid, W_grid) chuẩn hóa [0, 1]
    log_prob: float
    clip_confidence: float         # Điểm tương đồng ngữ nghĩa Ảnh - Câu trong khoảng [0, 100]
    latency_ms: float
```

* **Quy ước ID Token Đặc biệt Thống nhất:**
  * `PAD_ID = 0` (`<pad>`), `BOS_ID = 1` (`<bos>`), `EOS_ID = 2` (`<eos>`), `UNK_ID = 3` (`<unk>`).
  * Trong huấn luyện Teacher Forcing, chuỗi đầu vào Decoder là `captions[:, :-1]` (`<bos> w_1 ... w_T`) và nhãn mục tiêu là `captions[:, 1:]` (`w_1 ... w_T <eos>`), mọi vị trí `PAD_ID` bị bỏ qua (`ignore_index=0`).

---

## 4. Công thức Huấn luyện Học sâu Chuyên nghiệp (Senior Deep Learning Recipes)

### 4.1. Xử lý Ngôn ngữ Tiếng Việt & Giao thức Đánh giá Công bằng

1. **Tiền xử lý Văn bản Tiếng Việt (`text_vn.py`):**
   * Bắt buộc chuẩn hóa Unicode về dạng dựng sẵn **NFC** (`unicodedata.normalize("NFC", text)`) để tránh lỗi cùng chữ `"òa"` nhưng khác mã byte (`o + ̀ + a` vs `ò + a`).
   * Chuẩn hóa kiểu bỏ dấu tiếng Việt thống nhất (VD: quy tắc chuẩn cho `òa/oà`, `úy/uý`), tách dấu câu khỏi từ và gộp khoảng trắng thừa.
2. **Chiến lược Tokenizer Kép có Kiểm soát:**
   * **`ViWordTokenizer` (dành cho LSTM-Attention & Đối chứng):** Tách từ bằng `pyvi.ViTokenizer.tokenize`, giữ các từ xuất hiện $\ge 3$ lần (từ hiếm ánh xạ vào `<unk>`), kích thước từ điển khoảng `4.000 – 12.000` từ tùy tập dữ liệu.
   * **`ViSubwordTokenizer` (dành cho Transformer & VLM Bridge):**
     * Nếu khởi tạo Transformer Decoder từ đầu (scratch): huấn luyện `SentencePiece / BPE` trực tiếp trên tập Train (`vocab_size = 8.000` cho UIT-ViIC/KTVIC hoặc `16.000` cho COCO-Vi) để không lãng phí bảng embedding lớn làm overfitting dữ liệu nhỏ!
     * Nếu ghép với Pretrained LM (`BARTpho` / `Qwen2.5`): dùng nguyên bản `AutoTokenizer` của mô hình đó (lưu ý: riêng `PhoBERT`/`BARTpho-word` phải qua bước tách từ trước khi gọi BPE).
3. **Giao thức Chấm điểm Công bằng (Canonical Evaluation Protocol):**
   * Mọi mô hình đều xuất ra chuỗi tiếng Việt tự nhiên sau khi `detokenize()`.
   * Trước khi tính `BLEU-1..4`, `CIDEr-D`, `ROUGE-L`, `METEOR`, hệ thống đưa cả câu dự đoán và 5 câu tham chiếu qua **cùng một hàm chuẩn hóa duy nhất** và báo cáo song song 2 bảng:
     * **Bảng A (Syllable-level — Chuẩn quốc tế COCO):** Tách theo âm tiết khoảng trắng sau khi hạ chữ thường và lọc dấu câu.
     * **Bảng B (Word-level — Chuẩn tiếng Việt UIT-ViIC/KTVIC):** Tách từ ghép bằng `pyvi` để đối chiếu trực tiếp với các bài báo khoa học tại Việt Nam.

### 4.2. Chi tiết Kỹ thuật 3 Kiến trúc Mô hình

#### Kiến trúc 1: CNN + Adaptive Spatial Bahdanau LSTM-Attention (Tier 1)
* **Visual Encoder:** `convnext_small.fb_in22k_ft_in1k_384` (hoặc `resnet101.a1_in1k` khi cần đối chiếu cổ điển), trích xuất feature map tầng cuối trước global pooling $(B, C, H', W') \rightarrow$ chiếu tuyến tính + `LayerNorm` + `Dropout` thành `grid_features` $(B, N, D)$ với $N = H' \times W'$.
* **Khởi tạo Trạng thái LSTM (Bắt buộc):** Không khởi tạo vector 0! Dùng vector trung bình $\bar{v} = \frac{1}{N}\sum_{i=1}^N v_i$:
  $$h_0 = \tanh(W_{init, h} \bar{v}), \quad c_0 = \tanh(W_{init, c} \bar{v})$$
* **Adaptive Bahdanau Attention có Cổng Thị giác (Visual Sentinel Gate $\beta_t$):**
  $$e_{t,i} = w_a^\top \tanh(W_v v_i + W_h h_{t-1}), \quad \alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_{j=1}^N \exp(e_{t,j})}$$
  $$\beta_t = \sigma(W_\beta h_{t-1}), \quad \hat{z}_t = \beta_t \sum_{i=1}^N \alpha_{t,i} v_i$$
  *(Cổng $\beta_t \in (0, 1)$ cho phép LSTM tự giảm sự phụ thuộc vào ảnh khi đang sinh các hư từ ngữ pháp tiếng Việt như "đang", "một", "của", "trên").*

#### Kiến trúc 2: Modern Transformer Decoder + Cross-Attention & KV-Cache (Tier 2)
* **Thiết kế Hiện đại (LLaMA-style Cross-Attention Decoder):**
  * Thay `LayerNorm` truyền thống bằng **Pre-RMSNorm** giúp gradient cực kỳ ổn định.
  * Dùng **Rotary Positional Embedding (RoPE)** cho chuỗi văn bản ở tầng Masked Self-Attention và **2D Learnable Spatial Embedding** cộng vào `grid_features` của ảnh ở tầng Cross-Attention.
  * Khối Feed-Forward dùng **SwiGLU**; hàm Attention gọi trực tiếp `torch.nn.functional.scaled_dot_product_attention` (tự động kích hoạt FlashAttention trên GPU hỗ trợ) khi huấn luyện và chuyển sang nhánh trả trọng số tường minh khi cần vẽ Heatmap XAI.
  * **Chia sẻ Trọng số (Weight Tying):** Gắn chung ma trận trọng số giữa `token_embedding` và `lm_head` giúp giảm 25–35% tham số và chống overfitting mạnh trên UIT-ViIC / KTVIC.
  * **KV-Cache Tối ưu:** Khi suy luận Beam Search, `Key` và `Value` của ảnh (`cross_k`, `cross_v`) chỉ tính **đúng 1 lần duy nhất** ở bước $t=0$ và tái sử dụng cho toàn bộ các bước sinh từ tiếp theo!

#### Kiến trúc 3: SigLIP-2 / Multilingual-CLIP + Projector + Vietnamese LM với LoRA (Tier 3 SOTA)
* **Visual Encoder (Frozen):** `google/siglip2-base-patch16-224` (hoặc `open_clip` `ViT-B-16-SigLIP` / `M-CLIP`), lấy toàn bộ chuỗi patch tokens tầng áp chót $(B, 196, D_{vis})$.
* **Multimodal Connector:** Bộ chiếu `2-Layer MLP với GELU` (phong cách LLaVA-1.5) hoặc `Perceiver Resampler` nén 196 patch xuống 64 visual prefix tokens $(B, 64, D_{lm})$.
* **Language Decoder + LoRA:** Ghép visual prefix vào trước chuỗi token tiếng Việt của mô hình ngôn ngữ tiền huấn luyện (`VietAI/vit5-base` / `vinai/bartpho-syllable` hoặc `Qwen/Qwen2.5-0.5B-Instruct`). Áp dụng **LoRA** lên toàn bộ các lớp tuyến tính (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) với `r = 16`, `lora_alpha = 32` (`2 * r`), `lora_dropout = 0.05`.

### 4.3. Chiến lược Huấn luyện 2 Giai đoạn & Chống Lỗi Phổ biến

#### Giai đoạn 1: Cross-Entropy + Regularization + Scheduled Sampling
* **Hàm mất mát tổng hợp:**
  $$\mathcal{L}_{\text{Stage1}} = \mathcal{L}_{\text{XE-Smooth}}(\epsilon = 0.1) + \lambda_{\text{ds}} \sum_{i=1}^{N} \left(1 - \sum_{t=1}^{T} \alpha_{t,i}\right)^2$$
  *(Thành phần thứ hai là Doubly Stochastic Regularization với $\lambda_{\text{ds}} = 1.0$ áp dụng cho Tier 1 để buộc mô hình bao quát hết các vùng quan trọng của ảnh).*
* **Scheduled Sampling (cho LSTM):** Từ epoch 5 trở đi, tăng dần xác suất $p_{\text{ss}}$ từ $0.0 \rightarrow 0.25$ lấy token dự đoán của chính mô hình ở bước $t-1$ làm đầu vào bước $t$, xóa bỏ khoảng cách giữa huấn luyện và suy luận (Exposure Bias).
* **Lộ trình Mở khóa Backbone & Differential LR:**
  * *Epochs 1–3 (Warm-up Decoder):* Đóng băng toàn bộ Visual Encoder (`requires_grad = False`), chỉ huấn luyện Projector + Decoder với $\text{LR}_{\text{dec}} = 3 \times 10^{-4}$ (họ Transformer) hoặc $5 \times 10^{-4}$ (LSTM).
  * *Epochs 4–20 (Joint Fine-tuning):* Mở khóa 2 tầng/block cuối của Visual Encoder với $\text{LR}_{\text{enc}} = 1 \times 10^{-5}$, giữ $\text{LR}_{\text{dec}} = 1 \times 10^{-4}$, `AdamW(betas=(0.9, 0.98), weight_decay=0.01)`, `CosineAnnealingLR` kèm `5% Linear Warmup`.
* **EMA Weights:** Duy trì bản sao trọng số trung bình trượt $\theta_{\text{EMA}} \leftarrow 0.999 \cdot \theta_{\text{EMA}} + 0.001 \cdot \theta$ để dùng khi đánh giá trên Val/Test.

#### Giai đoạn 2: Multi-Sample SCST Tối ưu Trực tiếp CIDEr-D (Không bị lặp từ)
* Khởi tạo từ checkpoint có `Val CIDEr-D` cao nhất ở Giai đoạn 1, hạ Learning Rate xuống $1 \times 10^{-5}$.
* Với mỗi ảnh $x$, lấy mẫu độc lập $K = 5$ câu $w^{(1)}, \dots, w^{(K)} \sim p_\theta(w \mid x)$ bằng Multinomial Sampling (nhiệt độ $\tau = 1.0$). Dùng trung bình điểm **CIDEr-D** của $K-1$ mẫu còn lại làm baseline phương sai thấp:
  $$b^{(k)} = \frac{1}{K - 1} \sum_{j \neq k} r_{\text{CIDEr-D}}\big(w^{(j)}\big)$$
  $$\mathcal{L}_{\text{SCST}} = -\frac{1}{K} \sum_{k=1}^{K} \Big(r_{\text{CIDEr-D}}\big(w^{(k)}\big) - b^{(k)}\Big) \log p_\theta\big(w^{(k)} \mid x\big)$$
* **Mỏ neo Ngữ pháp (Fluency Anchor):** Cộng thêm $0.1 \cdot \mathcal{L}_{\text{XE}}$ trên câu ground-truth:
  $$\mathcal{L}_{\text{Stage2}} = \mathcal{L}_{\text{SCST}} + 0.1 \cdot \mathcal{L}_{\text{XE-Smooth}}$$
  *(Kỹ thuật này giữ câu tiếng Việt luôn trôi chảy, đúng ngữ pháp mà vẫn tăng vọt **+5 đến +12 điểm CIDEr**!)*

### 4.4. Cấu hình Phần cứng Linh hoạt (Hardware Profiles)

| Môi trường chạy | Độ chính xác (AMP) | Chiến lược Tốc độ / VRAM | Batch Size $\times$ Grad Accum | Thời gian dự kiến (UIT-ViIC) |
| :--- | :--- | :--- | :--- | :--- |
| **RTX 3090 / 4090 / A100 (24GB+)** | `bfloat16` | End-to-End RGB + `torch.compile` | `64 x 1` (Effective 64) | ~15 phút (Stage 1) + ~20 phút (SCST) |
| **Google Colab / Kaggle T4 (15–16GB)** | `float16` + `GradScaler` (vì T4 không có native bf16 nhanh) | **Cached Safetensors Features** cho epoch đóng băng & SCST; End-to-End chỉ ở vài epoch mở khóa cuối | `32 x 2` (Effective 64) | ~25 phút (Stage 1) + ~25 phút (SCST) |
| **Laptop GPU 6–8GB (RTX 3060/4060)** | `bfloat16` | **Cached Features** + Gradient Checkpointing + `adamw_8bit` (cho Tier 3 LoRA) | `16 x 4` (Effective 64) | ~40 phút |
| **CPU Demo / Hugging Face Free Space** | `INT8 / FP32 ONNX` | Suy luận qua `onnxruntime` + KV-Cache + FAISS/Qdrant in-memory | Inference (`batch=1`) | $< 250\text{ms}$ / ảnh |

---

## 5. Runbook Thực thi Từng Bước cho AI Agent (Phase 0 $\rightarrow$ Phase 7)

> **QUY TẮC BẮT BUỘC CHO AI CODING AGENT KHI TRIỂN KHAI:**
> 1. **Thực thi tuần tự** từ `Phase 0` đến `Phase 7`. Tuyệt đối không nhảy cóc sang Phase tiếp theo nếu lệnh kiểm chứng **Definition of Done (DoD)** của Phase hiện tại chưa trả về `exit code 0`.
> 2. **An toàn Đa nền tảng (Windows & Linux):** Luôn mở mọi tệp văn bản với `encoding="utf-8"`, dùng `pathlib.Path` thay vì nối chuỗi dấu gạch chéo cứng, tự động phát hiện `device` (`cuda` / `mps` / `cpu`) và tự động kiểm tra `torch.cuda.is_bf16_supported()` trước khi bật `bfloat16`.
> 3. **Dữ liệu Giả lập cho Unit Test:** Mọi bài kiểm thử trong `tests/` phải tự sinh ảnh RGB ngẫu nhiên và dữ liệu tiếng Việt mẫu trong `tmp_path` để chạy thành công ngay cả khi chưa tải bộ dữ liệu thật nhiều GB.

---

### Phase 0: Khởi tạo Dự án, Công cụ Hiện đại & Hợp đồng Giao tiếp (`Contracts`)

* **Phụ trách:** Cả nhóm / Lead Architect.
* **Mục tiêu:** Thiết lập khung dự án chuẩn `src/` layout với `uv`, cấu hình `ruff`, `pytest`, Hydra configs và khóa cứng các hợp đồng giao tiếp Python trong `src/vicaption/contracts/`.
* **Tệp cần tạo:**
  1. `pyproject.toml`: Khai báo package `vicaption`, Python `>=3.10,<3.13`, các nhóm phụ thuộc `core` (`torch`, `torchvision`, `timm`, `transformers`, `open-clip-torch`, `peft`, `safetensors`, `albumentations`, `pyvi`, `hydra-core`, `pydantic>=2.0`, `pycocoevalcap`, `rank-bm25`, `qdrant-client`, `faiss-cpu`, `imagehash`, `rich`), `serving` (`fastapi`, `uvicorn`, `python-multipart`, `gradio>=5.0`, `edge-tts`, `onnx`, `onnxruntime`), và `dev` (`pytest`, `httpx`, `ruff`, `mypy`, `wandb`).
  2. `.gitignore`, `.env.example`, `configs/config.yaml` và các file YAML khung trong `configs/`.
  3. `src/vicaption/contracts/types.py` & `src/vicaption/contracts/interfaces.py`: Cài đặt đầy đủ `CanonicalSample`, `EncoderOutput`, `DecoderStepOutput`, `CaptionPrediction` và các lớp trừu tượng `BaseTokenizer`, `BaseVisualEncoder`, `BaseCaptionDecoder`.
  4. `src/vicaption/utils/reproducibility.py` & `src/vicaption/utils/text_vn.py`: Hàm `set_seed(seed=42)` và bộ chuẩn hóa tiếng Việt Unicode NFC (`normalize_vietnamese_text`, `segment_vietnamese_words`).
  5. `tests/conftest.py` & `tests/test_text_and_tokenizer.py` (phần kiểm thử chuẩn hóa tiếng Việt NFC).
* **Cạm bẫy cần tránh:** Không cố định cứng phiên bản CUDA wheel trong `pyproject.toml` làm gãy môi trường máy Mac/CPU; không để thiếu `__init__.py`.
* **Verification (DoD Phase 0):**
  ```bash
  uv sync --all-extras
  uv run python -c "import torch, timm, transformers, open_clip, vicaption; print('Device:', 'cuda' if torch.cuda.is_available() else 'cpu')"
  uv run ruff check src tests
  uv run pytest tests/test_text_and_tokenizer.py -v
  ```

---

### Phase 1: Kỹ thuật Dữ liệu Tiếng Việt, Chống Rò rỉ, Tokenizer & Feature Cache

* **Phụ trách chính:** Thành viên 1 (Data & Retrieval Engineer).
* **Mục tiêu:** Xây dựng hệ thống nạp dữ liệu đa nguồn (`UIT-ViIC`, `KTVIC`, `MS-COCO-Vi`), khử trùng lặp ảnh giữa các tập, xây dựng 2 bộ Tokenizer tiếng Việt, tính sẵn bảng `cider_idf.pkl` từ tập Train và hỗ trợ chế độ lưu cache đặc trưng ảnh.
* **Tệp cần tạo:**
  1. `src/vicaption/data/adapters.py`: Bộ đọc linh hoạt chuyển đổi định dạng JSON gốc (chuẩn COCO-format `images` + `annotations` của UIT-ViIC / KTVIC / COCO-Vi, hoặc dataset từ Hugging Face `datasets`) sang danh sách `CanonicalSample`. Thêm chế độ `--synthetic_demo` sinh 64 mẫu dữ liệu nhỏ để test toàn bộ pipeline từ đầu đến cuối trong 30 giây!
  2. `src/vicaption/data/deduplication.py`: Tính `imagehash.phash` cho từng ảnh; gom nhóm mọi ảnh trùng hoặc gần trùng vào cùng một `split` để đảm bảo **0% Data Leakage** giữa `train`, `val`, `test`.
  3. `src/vicaption/data/tokenizer.py`:
     * `ViWordTokenizer`: Xây từ điển từ các câu đã tách từ `pyvi`, cài đặt `encode(text, add_special_tokens=True)`, `decode(ids, skip_special_tokens=True)` (tự động thay dấu gạch dưới `_` của từ ghép thành khoảng trắng khi xuất câu cho người đọc!), `save()`, `load()`.
     * `ViSubwordTokenizer`: Hỗ trợ huấn luyện BPE nhỏ gọn qua `tokenizers` hoặc bọc `AutoTokenizer` (tự động gọi tách từ trước nếu model gốc thuộc họ `phobert`/`bartpho-word`).
  4. `src/vicaption/data/transforms.py` & `src/vicaption/data/dataset.py`:
     * Pipeline tăng cường ảnh cho Train (`Resize`, `RandomResizedCrop(scale=(0.85, 1.0))`, `ColorJitter` nhẹ — **LƯU Ý QUAN TRỌNG:** Mặc định **TẮT `RandomHorizontalFlip`** hoặc nếu bật phải đảo từ `"bên trái" <-> "bên phải"` trong caption tiếng Việt để tránh làm sai lệch ngữ nghĩa không gian!).
     * `ViCaptionDataset`: Hỗ trợ cả `mode="rgb"` (đọc ảnh gốc) và `mode="cached_features"` (đọc tensor đặc trưng từ `.safetensors` cực nhanh).
     * `collate_fn`: Dynamic padding chuỗi token theo câu dài nhất trong batch, trả về `images`, `input_ids`, `target_ids`, `lengths`, `image_ids`.
  5. `scripts/prepare_data.py` & `scripts/cache_features.py`.
  6. `tests/test_dataset_and_splits.py`.
* **Verification (DoD Phase 1):**
  ```bash
  uv run python scripts/prepare_data.py --synthetic_demo --output_dir data/demo_canonical
  uv run pytest tests/test_text_and_tokenizer.py tests/test_dataset_and_splits.py -v
  ```
  *Tiêu chí đạt:* Tập `train`, `val`, `test` giao nhau theo `image_id` và `phash` bằng rỗng ($\emptyset$); giải mã ngược `decode(encode(s))` bảo toàn 100% dấu tiếng Việt NFC; shape batch khớp hoàn toàn hợp đồng.

---

### Phase 2: Mô hình Baseline Nâng cao — CNN Encoder + Adaptive LSTM-Attention

* **Phụ trách chính:** Thành viên 2 (Baseline Architecture & App Engineer).
* **Mục tiêu:** Hoàn thiện yêu cầu bắt buộc số 1 với chất lượng vượt trội: CNN trích xuất lưới đặc trưng không gian + LSTM với Adaptive Bahdanau Attention, Scheduled Sampling, Doubly Stochastic Loss và vòng lặp huấn luyện chuẩn Production.
* **Tệp cần tạo:**
  1. `src/vicaption/models/encoders.py`: Cài đặt `TimmCNNEncoder` (hỗ trợ `resnet101` và `convnext_small`, trả về đúng cấu trúc `EncoderOutput(grid_features, global_feature, spatial_hw)`). Hỗ trợ phương thức `freeze_backbone()` và `unfreeze_top_stages(n_stages=2)`.
  2. `src/vicaption/models/lstm_attention.py`:
     * `AdaptiveBahdanauAttention`: Tính điểm chú ý cộng tính, trả về `context_vector` đã nhân cổng $\beta_t$ và `alpha` $(B, N)$ có tổng đúng bằng $1.0$.
     * `LSTMAttentionDecoder`: Khởi tạo $(h_0, c_0)$ từ `global_feature`, hỗ trợ `scheduled_sampling_prob` trong `forward()`, và cung cấp hàm `step(prev_token, state, encoder_out)` dùng cho Beam Search.
  3. `src/vicaption/training/losses.py` (phần 1): `LabelSmoothingCrossEntropy(smoothing=0.1, ignore_index=0)` + `DoublyStochasticAttentionLoss(lambda_ds=1.0)`.
  4. `src/vicaption/training/ema.py`, `src/vicaption/training/optim.py`, `src/vicaption/training/trainer.py` & `scripts/train.py`:
     * Vòng lặp huấn luyện đa năng: tự chọn `bf16`/`fp16`/`fp32`, `Gradient Clipping (1.0)`, `Gradient Accumulation`, cập nhật `EMA`, đánh giá `Val CIDEr-D` cuối mỗi epoch, lưu `best.safetensors` và `last_resume.pt`.
  5. `tests/test_models_and_shapes.py` & `tests/test_losses_and_overfit.py`.
* **Verification (DoD Phase 2):**
  ```bash
  uv run pytest tests/test_models_and_shapes.py -k "lstm" -v
  uv run pytest tests/test_losses_and_overfit.py -k "overfit_lstm" -v
  uv run python scripts/train.py model=exp1_cnn_lstm_attn data.root=data/demo_canonical train.fast_dev_run=true
  ```
  *Tiêu chí đạt:* Tổng trọng số attention mỗi bước $\sum_i \alpha_{t,i} = 1.0 \pm 10^{-5}$; bài test **Overfit trên 4 ảnh mẫu trong $\le 80$ bước** giảm Loss xuống $< 0.15$ và sinh lại chính xác câu tiếng Việt gốc!

---

### Phase 3: Mô hình Modern Transformer Decoder, KV-Cache & Beam Search Thống nhất

* **Phụ trách chính:** Thành viên 3 (Transformer, SOTA & Evaluation Lead).
* **Mục tiêu:** Xây dựng Transformer Decoder hiện đại (có công tắc đối chiếu Vaswani cổ điển vs Modern RoPE + RMSNorm + SwiGLU + FlashAttention SDPA + KV-Cache) và bộ giải mã Beam Search dùng chung cho mọi kiến trúc.
* **Tệp cần tạo:**
  1. `src/vicaption/models/encoders.py` (cập nhật): Thêm `ViTEncoder` (`timm` ViT/Swin).
  2. `src/vicaption/models/transformer_decoder.py`:
     * Cài đặt `RMSNorm`, `RotaryEmbedding`, `SwiGLU`, `CrossAttentionDecoderLayer` và `ModernTransformerDecoder`.
     * Hỗ trợ tham số `use_cache: bool = True` lưu `(self_k, self_v, cross_k, cross_v)` khi suy luận từng bước, và cờ `return_attn_weights: bool = False` trích xuất ma trận Cross-Attention trung bình các đầu (heads) ở 2 tầng cuối phục vụ trực quan hóa Heatmap.
  3. `src/vicaption/models/decoding.py` & `src/vicaption/models/captioner.py`:
     * Bộ giải mã thống nhất: `greedy_decode`, `beam_search_decode` (`beam_size=3..5`, `length_penalty=0.7`, `no_repeat_ngram_size=3`), và `nucleus_sample` (dùng cho cả sinh câu đa dạng lẫn lấy mẫu SCST).
     * `ViCaptioner`: Đóng gói `Encoder + Decoder + Tokenizer config`, xuất ra `CaptionPrediction` kèm bản đồ nhiệt 2D cho từng từ.
* **Verification (DoD Phase 3):**
  ```bash
  uv run pytest tests/test_models_and_shapes.py -k "transformer" -v
  uv run pytest tests/test_losses_and_overfit.py -k "overfit_transformer" -v
  uv run python scripts/train.py model=exp2_cnn_transformer data.root=data/demo_canonical train.fast_dev_run=true
  ```
  *Tiêu chí đạt:*
  1. **Kiểm tra chống rò rỉ tương lai (Causal Mask Leakage Test):** Thay đổi token ở vị trí $t+1$ tuyệt đối không làm thay đổi `logits` tại vị trí $\le t$ (sai số $< 10^{-6}$).
  2. **Kiểm tra tương đương KV-Cache (KV-Cache Parity Test):** Kết quả sinh chuỗi khi bật `use_cache=True` trùng khớp 100% từng token và log-prob với khi chạy full sequence `use_cache=False`, đồng thời tốc độ nhanh hơn rõ rệt.

---

### Phase 4: Nâng cấp Mở rộng SOTA — CLIP/SigLIP-2, LoRA VLM, SCST & CLIP-Reranking

* **Phụ trách:** Thành viên 3 (CLIP Encoder, LoRA Bridge, SCST) phối hợp Thành viên 1 (Hybrid Search).
* **Mục tiêu:** Chinh phục trọn vẹn phần mở rộng và nâng điểm chất lượng câu tiếng Việt lên mức SOTA.
* **Tệp cần tạo / cập nhật:**
  1. `src/vicaption/models/encoders.py` (cập nhật): Thêm `SigLIPCLIPEncoder` tải mô hình đa ngôn ngữ (`google/siglip2-base-patch16-224` hoặc `open_clip` / `M-CLIP`), trả về chuỗi patch embeddings không gian $(B, 196, D)$.
  2. `src/vicaption/models/vlm_lora_bridge.py`: Kết nối `SigLIPCLIPEncoder` (đóng băng) $\rightarrow$ `MLP2xGELUProjector` $\rightarrow$ Pretrained Vietnamese LM (`VietAI/vit5-base` / `vinai/bartpho-syllable` / `Qwen2.5-0.5B`) gắn adapter `peft.LoraConfig(r=16, lora_alpha=32)`.
  3. `src/vicaption/evaluation/cider_fast.py` & `src/vicaption/training/losses.py` (cập nhật):
     * Cài đặt `FastCiderD` nạp sẵn `cider_idf.pkl` tính điểm CIDEr-D cho hàng trăm câu mẫu trong vài mili-giây trên CPU.
     * Cài đặt `MultiSampleSCSTLoss(num_samples=5, xe_anchor_weight=0.1)` và tích hợp chế độ `stage=scst` vào `trainer.py`.
  4. `src/vicaption/models/decoding.py` (cập nhật): Bổ sung `clip_rerank_candidates()` chấm điểm lại Top-K ứng viên từ Beam Search bằng Multilingual CLIP/SigLIP similarity.
* **Verification (DoD Phase 4):**
  ```bash
  uv run pytest tests/test_losses_and_overfit.py -k "scst" -v
  uv run python scripts/train.py model=exp3_siglip_transformer train=stage2_scst data.root=data/demo_canonical train.fast_dev_run=true
  ```

---

### Phase 5: Hệ thống Tìm kiếm Ảnh Đa phương thức Lai bằng Câu Tiếng Việt (Hybrid Search)

* **Phụ trách chính:** Thành viên 1 (Data & Retrieval Engineer).
* **Mục tiêu:** Xây dựng động cơ tìm kiếm ảnh bằng tiếng Việt tốc độ $< 30\text{ms}$, kết hợp vector ngữ nghĩa đa ngôn ngữ và chỉ mục từ khóa tiếng Việt BM25.
* **Tệp cần tạo:**
  1. `src/vicaption/retrieval/embedder.py`: Lớp `MultilingualVisualTextEmbedder` mã hóa ảnh RGB và câu truy vấn tiếng Việt về cùng không gian vector chuẩn hóa L2 ($\|v\|_2 = 1$).
  2. `src/vicaption/retrieval/indexer.py` & `scripts/build_search_index.py`:
     * Trích xuất embedding theo lô cho toàn bộ kho ảnh, lưu vào **Qdrant Local** (`QdrantClient(path="data/search_index/qdrant")`) hoặc **FAISS** (`IndexFlatIP`), kèm metadata (`image_id`, `image_path`, `generated_caption`, `ground_truth_captions`, `domain`).
     * Xây dựng đồng thời chỉ mục **BM25 Tiếng Việt** (`BM25Okapi` trên văn bản đã tách từ `pyvi`) từ các câu chú thích của ảnh.
  3. `src/vicaption/retrieval/searcher.py`:
     * Hàm `search_by_text(query_vi, top_k=12, mode="hybrid_rrf")` và `search_by_image(image_rgb, top_k=12)`.
     * Hàm `evaluate_retrieval(split="test")` tính tự động các chỉ số chuẩn: **Text-to-Image `Recall@1`, `Recall@5`, `Recall@10`, `Median Rank`** (so sánh trực tiếp `Dense Only` vs `Hybrid RRF`).
  4. `tests/test_metrics_and_retrieval.py` (phần retrieval).
* **Verification (DoD Phase 5):**
  ```bash
  uv run pytest tests/test_metrics_and_retrieval.py -k "retrieval" -v
  uv run python scripts/build_search_index.py --data_dir data/demo_canonical --evaluate
  ```

---

### Phase 6: Bộ Đánh giá Chuẩn Quốc tế, Phân tích Lỗi & Tối ưu ONNX

* **Phụ trách chính:** Thành viên 3 (Evaluation) phối hợp Thành viên 2 (ONNX Export).
* **Mục tiêu:** Chấm điểm khách quan toàn bộ các mô hình (`Exp-1` $\rightarrow$ `Exp-5`), sinh bảng báo cáo khoa học tự động và tối ưu hóa mô hình phục vụ triển khai thực tế.
* **Tệp cần tạo:**
  1. `src/vicaption/evaluation/metrics.py`:
     * Bộ đánh giá chuẩn UTF-8 tiếng Việt (không gọi `PTBTokenizer` Java gây lỗi): tính đầy đủ **`BLEU-1`, `BLEU-2`, `BLEU-3`, `BLEU-4`, `CIDEr-D`, `ROUGE-L`**, tùy chọn **`METEOR`** (tự kiểm tra `shutil.which("java")` và ép `-Dfile.encoding=UTF-8`), cộng thêm **`Multilingual CLIPScore`**, **`PhoBERT BERTScore`**, độ đa dạng từ vựng **`Div-1 / Div-2`**, **`Latency (ms/image)`** và **`Peak VRAM (MB)`**.
     * Xuất kết quả ở cả 2 chế độ tách từ: `Syllable-level` và `pyvi Word-level`.
  2. `src/vicaption/evaluation/attention_viz.py`: Nội suy song tuyến / bicubic bản đồ nhiệt $(H_g, W_g) \rightarrow (H, W)$, làm mượt Gaussian và phủ màu `jet/viridis` lên ảnh gốc cho từng từ trong câu.
  3. `src/vicaption/evaluation/error_analysis.py` & `scripts/evaluate.py`:
     * Chạy đánh giá tất cả checkpoints, xuất bảng Markdown vào `reports/benchmark_results.md`, tệp `reports/metrics.json`, và thư mục `reports/qualitative_samples/` (20 mẫu điểm CIDEr cao nhất, 20 mẫu thấp nhất để đưa thẳng vào slide báo cáo!).
  4. `scripts/export_onnx.py`: Xuất Visual Encoder sang ONNX + lượng tử hóa động `INT8` để tăng tốc suy luận CPU.
* **Verification (DoD Phase 6):**
  ```bash
  uv run pytest tests/test_metrics_and_retrieval.py -k "metrics" -v
  uv run python scripts/evaluate.py --data_dir data/demo_canonical --output_dir reports/demo_eval
  ```
  *Tiêu chí đạt:* Kiểm tra câu dự đoán giống hệt tham chiếu đạt `BLEU-4 = 100.0` (hoặc `1.0`) không bị lỗi dấu tiếng Việt; sinh thành công file `benchmark_results.md` đầy đủ cột chỉ số.

---

### Phase 7: FastAPI Microservice, Gradio 4-Tab Studio (MCP-Ready), Docker & Open-Source Release

* **Phụ trách chính:** Thành viên 2 (Full-stack ML & Deployment Engineer).
* **Mục tiêu:** Đóng gói toàn bộ hệ thống thành sản phẩm hoàn chỉnh chạy bằng 1 lệnh duy nhất, sẵn sàng mở mã nguồn trên GitHub và chạy trực tuyến trên Hugging Face Spaces.
* **Tệp cần tạo:**
  1. `src/vicaption/api/schemas.py`, `src/vicaption/api/services.py`, `src/vicaption/api/main.py`:
     * Quản lý nạp mô hình bằng `lifespan` context của FastAPI, có cache kết quả theo mã băm SHA256 của ảnh.
     * Tích hợp `edge-tts` bất đồng bộ (`async def synthesize_speech_vi(text, voice="vi-VN-HoaiMyNeural")`) có fallback an toàn nếu mất mạng Internet.
     * Các endpoints chuẩn REST:
       * `GET /health`: Trạng thái hệ thống, danh sách mô hình đã nạp, kích thước chỉ mục tìm kiếm.
       * `POST /api/v1/caption`: Nhận ảnh + cấu hình (`model_id`, `style`, `beam_size`, `use_clip_rerank`, `with_tts`) $\rightarrow$ Trả về `CaptionPrediction` + đường dẫn/base64 audio & attention heatmaps.
       * `POST /api/v1/arena`: Chạy song song 3 kiến trúc (`LSTM-Attn`, `Transformer`, `SOTA`) trên cùng 1 ảnh.
       * `POST /api/v1/search`: Tìm kiếm ảnh bằng câu tiếng Việt hoặc ảnh tải lên (`Dense` / `Hybrid RRF`).
       * `POST /api/v1/batch-caption`: Nhận file `.zip` ảnh $\rightarrow$ Trả về file `.csv` chú thích chuẩn SEO.
  2. `src/vicaption/ui/app.py`:
     * Giao diện **Gradio 5 Studio 4 Tab** như thiết kế tại Mục 2.2 (hỗ trợ cả chế độ chạy độc lập `standalone` gọi trực tiếp `services.py` cho Hugging Face Spaces lẫn chế độ gọi qua `FastAPI` cho Docker microservices).
     * Bật `mcp_server=True` kèm docstring và type-hints chuẩn xác để xuất bản thành **MCP Server**.
  3. `docker/Dockerfile.api`, `docker/Dockerfile.ui`, `compose.yaml` (chuẩn Compose v2 có `healthcheck` và `depends_on: condition: service_healthy`), `compose.override.yaml`, `.github/workflows/ci.yml` và `README.md` hoàn chỉnh (kèm kiến trúc, bảng điểm, hướng dẫn cài đặt 1 lệnh, Model Card & giấy phép Apache-2.0 / MIT).
  4. `tests/test_api.py`.
* **Verification (DoD Phase 7 — Nghiệm thu Toàn Hệ thống):**
  ```bash
  uv run pytest tests/ -v
  uv run ruff check src scripts tests
  docker compose config --quiet
  docker compose up --build -d
  ```
  *Tiêu chí đạt:* Toàn bộ `pytest` xanh 100%; `GET http://localhost:8000/health` trả về `200 OK`; giao diện `http://localhost:7860` hoạt động mượt cả 4 Tab (sinh câu tiếng Việt, bấm từng từ sáng Heatmap, phát giọng đọc TTS, tìm ảnh tiếng Việt và so sánh 3 mô hình trực tiếp).

---

## 6. Phân công Nhóm 3 Thành viên & Quản trị Dự án Chuẩn Senior

### 6.1. Bảng Phân công Chuyên môn hóa (Song song Không Xung đột)

| Thành viên | Vai trò (Role) | Phạm vi Module sở hữu | Các Phase phụ trách | Sản phẩm Bàn giao cho Báo cáo & Demo |
| :--- | :--- | :--- | :--- | :--- |
| **Thành viên 1** | **Data, Vietnamese NLP & Retrieval Lead** | `src/vicaption/data/`, `src/vicaption/retrieval/`, `scripts/prepare_data.py`, `scripts/build_search_index.py` | Phase 0 (chung), **Phase 1**, **Phase 5** | Pipeline dữ liệu sạch 0% leakage, bộ đôi Tokenizer tiếng Việt, `cider_idf.pkl`, Hybrid Search Engine + Bảng điểm `Recall@1/5/10` (`Dense` vs `Hybrid RRF`). |
| **Thành viên 2** | **Baseline LSTM-Attention & MLOps/Product Lead** | `src/vicaption/models/lstm_attention.py`, `src/vicaption/api/`, `src/vicaption/ui/`, `docker/`, `compose.yaml` | Phase 0 (chung), **Phase 2**, **Phase 7** | Mô hình `CNN + Adaptive LSTM-Attention`, vòng lặp huấn luyện nền tảng, xuất ONNX, FastAPI + Gradio 4-Tab Studio + XAI Word-Click + Edge-TTS + Docker/HF Space. |
| **Thành viên 3** | **Transformer, Multimodal SOTA & Evaluation Lead** | `src/vicaption/models/transformer_decoder.py`, `vlm_lora_bridge.py`, `decoding.py`, `src/vicaption/evaluation/` | Phase 0 (chung), **Phase 3**, **Phase 4**, **Phase 6** | Mô hình `Modern Transformer Decoder (KV-Cache)`, `SigLIP-2 + LoRA Bridge`, tối ưu `Multi-sample SCST`, `CLIP-Reranking`, Bộ chấm điểm chuẩn & Phân tích lỗi chuyên sâu. |

### 6.2. Lộ trình Tích hợp Nhóm & Tiêu chuẩn Mã nguồn Mở

1. **Khóa Hợp đồng Trước, Code Song song Sau:** Ngay ngày đầu tiên, cả 3 thành viên cùng duyệt và merge `Phase 0` (`src/vicaption/contracts/`) vào nhánh `main`. Nhờ đó:
   * Thành viên 2 và 3 có thể viết và test toàn bộ mô hình bằng dữ liệu synthetic trong khi Thành viên 1 đang tải và làm sạch dữ liệu lớn.
   * Thành viên 2 có thể dựng trước giao diện 4 Tab và API với mock service trước khi quá trình huấn luyện GPU hoàn tất.
2. **Quy trình Git & CI Tự động:**
   * Phát triển trên nhánh tính năng `feat/p1-data-pipeline`, `feat/p2-lstm-attn`, `feat/p3-transformer`, v.v.
   * Mọi Pull Request vào `main` đều phải vượt qua GitHub Actions (`ruff check` + `pytest`).
3. **Danh mục Kiểm tra Trước khi Bảo vệ Đồ án / Phát hành Open-Source (Final Release Checklist):**
   * [ ] Bảng Ablation 5 thí nghiệm (`Exp-1` $\rightarrow$ `Exp-5`) chứng minh rõ sự tiến bộ qua từng cải tiến kiến trúc và hàm mất mát (`XE` $\rightarrow$ `SCST`).
   * [ ] Đánh giá tìm kiếm ảnh tiếng Việt chứng minh `Hybrid Search (Vector + BM25 RRF)` vượt trội so với `Vector Search` thuần túy trên các truy vấn chi tiết.
   * [ ] Trọng số mô hình (`safetensors`) và bộ chỉ mục mẫu được đẩy lên **Hugging Face Hub** để bất kỳ ai clone repo về đều chạy thử được ngay bằng 1 lệnh mà không cần tự huấn luyện lại từ đầu.
