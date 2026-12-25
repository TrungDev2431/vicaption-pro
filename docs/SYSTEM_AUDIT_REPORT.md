# ViCaption-Pro v2.0 — System Audit Report (ML Pipeline, Retrieval Quality, FastAPI/Gradio Security)

> **Audit Date:** 2026-12-26  
> **Scope:** Full-stack audit of `src/vicaption/`, `scripts/`, `data/canonical/uit_viic/`, `outputs/kaggle_v3/`, `docker/`, and `.github/workflows/ci.yml`.  
> **Skills & Checklists Applied:** `ml-pipeline-workflow`, `huggingface-vision-trainer`, `qdrant-search-quality`, `hybrid-search-implementation`, `clip`, `security-review` (OWASP File Security, API Security, Misconfiguration, Error Handling, Python Patterns), and `hf-cli`.

---

## Executive Summary

| Audit Pillar | Critical | High | Medium | Low | Status After Gói A |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. ML Pipeline & Data Quality** | 0 | 3 | 3 | 1 | **Remediated in Codebase** (dataset cleaned, Exp-5 LoRA wired + `encoder_proj.safetensors` fix for v4, Tab 4 Top-20 added, `mypy` + `pytest-cov` enabled) |
| **2. Retrieval Quality (Hybrid Search)** | 0 | 4 | 1 | 0 | **Partially Remediated + Roadmap** (strict `prefetch_limit=100` in RRF + eval, safe JSON BM25 with tone repair & zero `pickle.load`, Qdrant payload index; dense retraining queued for Kaggle v4) |
| **3. FastAPI / Gradio Security** | 0 | 3 | 2 | 1 | **Remediated** (upload size/magic/pixel caps + thread-safe PIL limit, per-member & archive ZIP bomb / total-entry / Zip Slip / control-char / special-file defense, newline-safe CSV sanitization, headers/CORS/CSP, Gradio allowlists & bounded private temp files) |

---

## Pillar 1 — ML Pipeline & Data Quality Audit (`ml-pipeline-workflow`, `huggingface-vision-trainer`)

### [ML-001] Vietnamese Tone Corruption in Text Normalizer (**High** — Fixed)
- **Location:** `src/vicaption/utils/text_vn.py` (`_OLD_TO_NEW_TONE` / `_apply_tone_style`)
- **Root Cause:** Blind substring replacement (`text.replace("oà", "òa")`, `text.replace("uỳ", "ùy")`, etc.) ran without checking syllable coda boundaries or the Vietnamese `qu-` consonant onset.
- **Measured Impact on `data/canonical/uit_viic` (3,619 images, 18,072 captions):**
  - **757** closed `oa/oe` syllables corrupted (`ngòai`×701, `sóat`×15, `hòang`×8, `khóac`×6, `hòan`×4, `họat`×3, `thóat`×2, `đọan`×2, `thọai`×2, `chòang`×2, `ngọai`×2, `xọac`×2, `lọai`×1, `ngỏanh`×1, `họach`×1, `nòai`×1, `tọac`×1, `nhòai`×1, `khỏanh`×1, `hõan`×1).
  - **51** closed `uy` syllables corrupted (`khụyu`×45, `búyt`×4, `hụynh`×2).
  - **55** `qu-` onset syllables corrupted (`qùy`×54, `qủa`×1).
  - **Total:** **863** tone errors across **860** captions (and **860** segmented captions).
- **Remediation:**
  - Replaced blind replacement with phonological `fix_vietnamese_tone_placement()` distinguishing `qu-` onset, closed syllables (coda letter), and open syllables (excluding `_` so compounds like `tòa_nhà` remain valid).
  - Applied repair inside `detokenize_vietnamese()` so even pre-existing Kaggle v3 checkpoints auto-repair legacy tokens at decode time.
  - Added `scripts/clean_dataset.py` and cleaned `data/canonical/uit_viic` (after backing up v3-compatible tokenizers `1261/1418` to `outputs/kaggle_v3/tokenizers/` so existing checkpoints remain strictly loadable). Post-cleaning scan confirmed **0** remaining tone errors and **31/31** open syllables (`tòa`, `hóa`, `hỏa`) preserved.

### [ML-002] Degenerate Garbage Captions Not Filtered at Ingestion (**Medium** — Fixed)
- **Location:** `src/vicaption/data/adapters.py` (`load_coco_style_json`, `_extract_captions_from_hf_row`)
- **Evidence:** 3 degenerate `< 3`-word captions slipped into `data/canonical/uit_viic`:
  - `train`: `uit_viic_train_000000001151` (`"ng"` — only caption for image)
  - `train`: `uit_viic_train_000000001579` (``"`"`` — only caption for image)
  - `test`: `uit_viic_train_000000001735` (`"]"` — only caption for image)
- **Remediation:** Added `is_valid_caption(..., min_words=3)` filtering in both ingestion adapters and `clean_canonical_dataset()`. Cleaning reduced `uit_viic` from `3,619 -> 3,616` valid images and `18,072 -> 18,064` clean deduplicated captions (`0` short captions remaining).

### [ML-003] Exp-5 SigLIP-2 + Qwen2.5-0.5B LoRA Disconnected from Serving Layer (**High** — Fixed)
- **Location:** `src/vicaption/api/services.py`, `src/vicaption/models/vlm_lora_bridge.py`, `src/vicaption/ui/app.py`
- **Evidence:** Kaggle v3 produced trained Exp-5 artifacts (`projector.safetensors` 5.98 MB, `lora_adapter/adapter_model.safetensors`, `vlm_config.json`, `Div-1=3.13, Div-2=8.50`), yet `ViCaptionService` only exposed Exp-1..4 and simulated "Multi-Style" by prepending hardcoded strings (`"[Hỗ trợ khiếm thị] "`).
- **Remediation:** Implemented `VLMLoRACaptioner.from_adapter(...)` and `generate_prediction(...)` with repetition control and patch saliency heatmaps, registered `vlm_lora` in `MODEL_LABELS`, exposed `GET /api/v1/styles`, and wired real `STYLE_PROMPTS`-conditioned generation into `/api/v1/caption`, `/api/v1/batch-caption`, and Gradio Tab 1 (with clean offline fallback when Qwen2.5 base weights are not locally cached).

### [ML-004] Per-Image Qualitative Error Analysis Invisible in Studio UI (**Medium** — Fixed)
- **Location:** `src/vicaption/ui/app.py` (Tab 4)
- **Evidence:** `error_analysis.json` (Top-20 Best & Worst for all 6 experiments) existed on disk but was not surfaced in Tab 4.
- **Remediation:** Added `ViCaptionService.get_qualitative_samples(...)`, `GET /api/v1/qualitative`, and an interactive Top-20 Best/Worst Gallery + Dataframe + error-tag breakdown on Tab 4.

### [ML-005] Missing Static Type Check & Coverage Gate (**Medium** — Fixed)
- **Location:** `.github/workflows/ci.yml`, `pyproject.toml`
- **Evidence:** CI ran `ruff` and `pytest` without `mypy` or `pytest-cov`; initial `mypy src/vicaption` run surfaced **54** type errors across 10 files.
- **Remediation:** Fixed all 54 type errors cleanly (`mypy src/vicaption` passes with 0 errors), added `pytest-cov` to `dev` extras, and gated CI on `ruff`, `mypy`, and `pytest --cov=vicaption`.

### [ML-006] Resume Checkpoint Deserialization (`weights_only=False`) (**Low** — Noted)
- **Location:** `src/vicaption/training/trainer.py:313`
- **Assessment:** `resume_from` is a server/operator-controlled training path (not attacker-controlled HTTP input). Inference checkpoints strictly use `safetensors`.

### [ML-007] Unsaved Trainable `encoder.proj` in Kaggle v3 Exp-5 Export (**High** — Fixed in Codebase; Retrain Needed for v4)
- **Location:** `src/vicaption/models/vlm_lora_bridge.py` (`__init__`, `save_adapter`, `from_adapter`)
- **Evidence:** `SigLIPCLIPEncoder.freeze_backbone()` froze `self.backbone` but left `encoder.proj` (`592,128` params) and unused `encoder.global_proj` (`592,128` params) trainable (`vlm_config.json` confirms `trainable = 11,476,992 = 2×592,128 + 1,494,528 + 8,798,208`). Kaggle v3's `save_adapter()` exported only `projector.safetensors` and `lora_adapter/`, dropping `encoder.proj`.
- **Remediation:** Froze unused `encoder.global_proj` in `VLMLoRACaptioner.__init__()`, updated `save_adapter()` to export `encoder_proj.safetensors` and `from_adapter()` to strict-load it (guaranteeing lossless reload for all future training runs). For legacy Kaggle v3 adapters lacking `encoder_proj.safetensors`, `from_adapter()` logs an explicit warning and initializes square `encoder.proj` to identity rather than random noise; full visual alignment on pretrained Exp-5 requires Kaggle v4 retraining. Also eliminated a redundant second `encoder+projector` forward pass inside `generate_prediction()`.

---

## Pillar 2 — Retrieval Quality Audit (`qdrant-search-quality`, `hybrid-search-implementation`, `clip`)

### Quantitative Diagnostics on `outputs/kaggle_v3/search_index/` (3,619 images, 768-d SigLIP-2)

| Metric / Diagnostic | Observed Value | Interpretation |
| :--- | :--- | :--- |
| Embedding matrix shape & norms | `(3619, 768) float32`, norm `1.0000` | Properly L2-normalized |
| Pairwise image cosine (500-img sample) | `min=0.3455`, **`mean=0.6773`**, **`p95=0.8398`**, `max=0.9849` | Severe narrow-cone anisotropy (100% single-domain `sports`) |
| `generated_caption == ground_truth_captions[0]` | `3,619 / 3,619` (`100%`) | Ground-truth caption indexed verbatim |
| Dense (`google/siglip2-base-patch16-224`) `R@1 / R@5 / R@10` | `5.52 / 10.60 / 15.23` (`MedianRank=205`) | Zero-shot Vietnamese dense retrieval bottleneck on fine-grained sports |
| BM25 `R@1 / R@5 / R@10` | `58.28 / 79.47 / 84.99` (`MedianRank=1.0`) | Inflated by verbatim query leakage (`captions[0]` indexed twice) |
| Hybrid RRF `R@1 / R@5 / R@10` | `46.80 / 78.59 / 84.55` (`MedianRank=2.0`) | **-11.48 pts R@1 regression** vs BM25 alone |

### Findings & Root Causes
1. **[RET-001] BM25 Evaluation Data Leakage (`src/vicaption/retrieval/indexer.py:92-94`, `searcher.py:136`) — High:**
   - `build_search_index.py` passed `generated_captions=None`, so `gen_cap` defaulted to `s.captions[0]` and `all_text` concatenated `[s.captions[0], *s.captions]`. `evaluate_retrieval` then queried with `s.captions[0]` verbatim.
   - **Recommendation (Kaggle v4):** Build production/eval BM25 index exclusively from Exp-4/Exp-5 **generated** captions (or leave-one-out held-out query captions) and compute 95% bootstrap confidence intervals over the 452 test queries.
2. **[RET-002] Unbounded RRF Candidate Fusion Degrading Hybrid Recall (`src/vicaption/retrieval/searcher.py:78-112`) — High (Fixed):**
   - Previously fused all 3,619 dense ranks (and `max(top_k, prefetch_limit)` still bypassed `prefetch_limit` during `evaluate_retrieval(top_k=len(index))`); noisy low-precision dense rankings (`MedianRank=205`) demoted exact BM25 top-1 matches.
   - **Remediation:** Strictly capped per-branch RRF fusion at `prefetch_limit=100` (with strictly lower-scored tail completion only when `top_k > len(fused)` so `MedianRank` remains computable without polluting top-K ranks), plus graceful BM25 fallback when dense embeddings have dimension mismatch or no positive hits.
3. **[RET-003] Zero-Shot Dense Embedding Bottleneck (Anisotropy + Vietnamese Fine-Grained Sports) — High (Roadmap):**
   - Because exact brute-force cosine search (`mat @ query_vec`) is already used, ANN/HNSW approximation is **not** the fault (per `qdrant-search-quality` diagnosis rule: exact search bad = embedding model or data problem).
   - **Recommendation (Kaggle v4):** Contrastively fine-tune SigLIP-2 (LoRA / InfoNCE on cleaned UIT-ViIC Vietnamese pairs), apply mean-centering/whitening to counter the `0.677` cosine cone, or add a Vietnamese multilingual cross-encoder / bi-encoder reranker over top-50 candidates.
4. **[RET-004] Qdrant Payload Index Missing & Unused Client (`src/vicaption/retrieval/indexer.py:43-65`) — Medium (Partially Fixed):**
   - Added `PayloadSchemaType.KEYWORD` index on `"domain"` inside `_init_qdrant_optional`.
5. **[RET-005] 1,028 Legacy Old-Tone Tokens in Kaggle v3 `bm25_tokens.json` Causing Zero-Recall on Clean Queries (`src/vicaption/retrieval/indexer.py`) — High (Fixed):**
   - After fixing `tokenize_for_eval()` to emit clean Vietnamese (`quỳ`, `khuỵu`, `ngoài`, `khoác`), the uncleaned Kaggle v3 `bm25_tokens.json` (containing 1,028 legacy tokens like `qùy`, `khụyu`, `ngòai`) yielded `0.0` BM25 score for both `"quỳ"` and `"khuỵu"`.
   - **Remediation:** Added automatic `fix_vietnamese_tone_placement()` normalization on `HybridSearchIndex.load()`, removed unsafe `pickle.load()` fallback in favor of safe rebuild from `metadata.json`, and cleaned `outputs/kaggle_v3/search_index/bm25_tokens.json` (plus HF Hub copy).

---

## Pillar 3 — Security Review of FastAPI & Gradio (`security-review`)

### Summary
- **High-Confidence Findings Identified:** 6 (0 Critical, 3 High, 2 Medium, 1 Low)
- **Post-Gói A Risk Level:** Low (all 6 findings remediated & regression-tested)

### Findings

#### [VULN-001] Unrestricted File Upload Size / Memory Exhaustion DoS (**High** — Fixed)
- **Location:** `src/vicaption/api/main.py:88,125,149,161` and `src/vicaption/ui/app.py:389`
- **Confidence:** High (attacker-controlled multipart HTTP upload)
- **Issue:** `await file.read()` and `raw_path.read_bytes()` read arbitrarily large attacker uploads into RAM with no upper bound.
- **Impact:** Single multi-GB request triggers OOM crash (DoS, CWE-400).
- **Fix:** Implemented chunked streaming `read_upload_bounded()` and `read_file_bounded()` in `src/vicaption/utils/security.py` enforcing `MAX_IMAGE_UPLOAD_BYTES = 10 MiB` and `MAX_ZIP_UPLOAD_BYTES = 50 MiB` (returns HTTP `413 Payload Too Large`).

#### [VULN-002] ZIP Bomb, Zip Slip Path Traversal, Symlinks & CSV Formula Injection (**High** — Fixed)
- **Location:** `src/vicaption/api/services.py:541-568`
- **Confidence:** High (attacker-controlled `.zip` upload to `/api/v1/batch-caption` and Tab 4)
- **Issue:** Unbounded `zf.open(name).read()` with no check on entry count, uncompressed bytes, compression ratio, symlink bits, or path traversal (`../`, absolute paths), plus unsanitized filenames written directly into CSV (`=HYPERLINK(...)`).
- **Impact:** Memory/CPU exhaustion via ZIP bomb (CWE-409), unsafe path handling (CWE-22), and spreadsheet formula execution on CSV download (CWE-1236).
- **Fix:** Replaced raw ZIP loop with `iter_safe_zip_images()` enforcing ZIP magic bytes, total archive entry cap (`MAX_ZIP_TOTAL_ENTRIES=500`), Zip Slip/control-char/symlink/special-file/encryption rejection, `MAX_ZIP_ENTRIES=100`, `MAX_ZIP_MEMBER_BYTES=10 MiB`, `MAX_ZIP_UNCOMPRESSED_BYTES=150 MiB`, **both per-member and archive-level** `MAX_ZIP_COMPRESSION_RATIO=100x` (closing non-image padding bypasses), streaming anti-spoof reads (`read(limit + 1)`), and newline-safe `sanitize_csv_cell()`.

#### [VULN-003] Missing Image Magic-Byte Verification & Decompression Bomb Caps (**High** — Fixed)
- **Location:** `src/vicaption/api/main.py:55-59`, `src/vicaption/api/services.py:554`
- **Confidence:** High (attacker-controlled image bytes)
- **Issue:** Passed untrusted bytes directly to `Image.open(...).convert("RGB")` without verifying magic file signatures, format allowlist, or pixel/dimension bounds.
- **Impact:** Decompression bomb DoS and acceptance of non-allowlisted decoder formats (CWE-434 / CWE-400).
- **Fix:** Added `validate_and_load_image()` checking magic bytes (`JPEG`, `PNG`, `WEBP`, `BMP`), thread-safe `Image.MAX_IMAGE_PIXELS` locking (`MAX_IMAGE_PIXELS=25M`, `MAX_IMAGE_DIMENSION=8192`), `img.verify()`, and clean RGB re-copy to strip ancillary metadata payloads.

#### [VULN-004] Predictable Shared Temporary Files / Concurrent Session Race (**Medium** — Fixed)
- **Location:** `src/vicaption/ui/app.py:229,390`
- **Confidence:** High (shared static paths `/tmp/vicaption_tts_latest.mp3` and `/tmp/catalog_captions.csv`)
- **Issue:** Concurrent Gradio sessions wrote to identical temp filenames, causing TOCTOU overwrites and cross-user data leakage (CWE-377).
- **Fix:** Replaced with `create_private_temp_file()` backed by `tempfile.mkstemp()` with bounded automatic cleanup (`MAX_TRACKED_TEMP_FILES=64`).

#### [VULN-005] Raw Internal Exception Leakage & Unvalidated Form Parameters (**Medium** — Fixed)
- **Location:** `src/vicaption/api/main.py:59,85,165`, `src/vicaption/ui/app.py:259,500`
- **Confidence:** High (`detail=f"...: {exc}"` + unvalidated `voice`/`model_id`/`style`)
- **Issue:** Internal Python exception strings were echoed to HTTP clients (CWE-209), and arbitrary `voice`/`model_id`/`style` strings were forwarded to `edge-tts` / service layer from both FastAPI and Gradio endpoints.
- **Fix:** Logged full exceptions server-side, returned structured `UploadSecurityError.public_message` only, and enforced explicit allowlists for `model_id`, `style`, and `voice` in both FastAPI and Gradio handlers.

#### [VULN-006] Missing Security Headers, CORS Allowlist & Unsafe `pickle.load` for BM25 (**Low/Medium** — Fixed)
- **Location:** `src/vicaption/api/main.py:47-52`, `src/vicaption/retrieval/indexer.py:147`
- **Issue:** API lacked defensive headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Cache-Control: no-store`, API `Content-Security-Policy`) and CORS allowlist; `HybridSearchIndex` persisted/loaded BM25 tokens via `pickle` (CWE-502).
- **Fix:** Added security-headers middleware, env-configurable non-wildcard `CORSMiddleware`, migrated `HybridSearchIndex` to safe tone-normalized JSON (`bm25_tokens.json`), and removed automatic `pickle.load` completely (rebuilding safely from `metadata.json` if JSON is absent).
