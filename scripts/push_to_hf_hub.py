"""Stage and upload ViCaption-Pro v2.0 trained checkpoints, tokenizers, reports, and Model Card to HF Hub."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from vicaption.utils.logging_utils import get_logger
from vicaption.utils.text_vn import fix_vietnamese_tone_placement, tokenize_for_eval

logger = get_logger("push_to_hf_hub")

_ALLOWED_SUFFIXES = {".safetensors", ".json", ".jsonl", ".md", ".onnx", ".csv", ".png", ".txt"}


def build_model_card(repo_id: str, benchmark_md: str) -> str:
    return f"""---
language:
  - vi
license: apache-2.0
library_name: pytorch
tags:
  - image-captioning
  - vietnamese
  - siglip2
  - lora
  - qwen2.5
  - scst
  - hybrid-search
  - multimodal
datasets:
  - ai-enthusiasm-community/UIT-ViIC
pipeline_tag: image-to-text
---

# ViCaption-Pro v2.0 — Vietnamese Image Captioning & Hybrid Cross-Modal Retrieval Checkpoints

Official trained checkpoints, v3-compatible Vietnamese Word/BPE tokenizers, SigLIP-2 + BM25 Hybrid Search index, ONNX export, and qualitative error analysis reports for **[ViCaption-Pro v2.0](https://github.com/TrungDev2431/vicaption-pro)**.

## Included Checkpoints (`UIT-ViIC`, 3,619 images, 0% pHash leakage)

| Directory | Architecture | Tokenizer | Training Stage | BLEU-4 (Syl) | CIDEr-D (Syl) | ROUGE-L (Syl) | Div-1 / Div-2 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `outputs/exp1_cnn_lstm_attn_xe` | ConvNeXt-Small + Adaptive LSTM-Attention | Word (1,261) | Stage 1 XE | 47.32 | 126.34 | 64.77 | 2.55 / 6.40 |
| `outputs/exp2a_cnn_transformer_word_xe` | ConvNeXt-Small + Modern Transformer (RoPE/RMSNorm/SwiGLU) | Word (1,261) | Stage 1 XE | 46.36 | 124.74 | 63.54 | 2.44 / 6.57 |
| `outputs/exp2b_cnn_transformer_bpe_xe` | ConvNeXt-Small + Modern Transformer | Subword BPE (1,418) | Stage 1 XE | 48.38 | 127.43 | 65.62 | 2.46 / 6.17 |
| `outputs/exp3_siglip_transformer_xe` | SigLIP-2 Base + Modern Transformer | Word (1,261) | Stage 1 XE | 47.24 | 126.90 | 64.46 | 2.14 / 5.32 |
| `outputs/exp4_siglip_transformer_scst` | **SigLIP-2 Base + Modern Transformer** | **Word (1,261)** | **Stage 2 Multi-Sample SCST** | **49.89** | **137.67** | **67.05** | 1.71 / 4.13 |
| `outputs/exp5_siglip_lora_vlm` | **SigLIP-2 + MLP2xGELU + Qwen2.5-0.5B-Instruct (LoRA r=16)** | **Qwen2.5 BPE** | **VLM LoRA Multi-Style** | 44.70 | 121.07 | 64.11 | **3.13 / 8.50** |

## Full Benchmark Report

{benchmark_md.strip()}

## Quick Download & Inference

```bash
# 1. Download all artifacts locally into outputs/kaggle_v3/
hf download {repo_id} --local-dir outputs/kaggle_v3

# 2. Launch FastAPI & Gradio 4-Tab Studio (auto-discovers outputs/kaggle_v3/)
uvicorn vicaption.api.main:app --host 127.0.0.1 --port 8000
python -m vicaption.ui.app --port 7860 --mcp
```

For Exp-5 Multi-Style LoRA inference (`standard`, `accessibility`, `ecommerce_seo`, `detailed`), ensure base backbones (`google/siglip2-base-patch16-224` and `Qwen/Qwen2.5-0.5B-Instruct`) are cached locally or run with `VICAPTION_ALLOW_HF_DOWNLOAD=1`.

## Security & Serialization Notes

- All model weights use `safetensors` (`best.safetensors`, `projector.safetensors`, `adapter_model.safetensors`).
- BM25 search tokens are stored in safe, tone-normalized JSON format (`search_index/bm25_tokens.json`) rather than pickle.
- **Note on Kaggle v3 Exp-5 (`exp5_siglip_lora_vlm`):** The v3 export contains `projector.safetensors` + `lora_adapter/` without `encoder_proj.safetensors` (fixed in `VLMLoRACaptioner.save_adapter()` for v4 retraining; `from_adapter()` warns and uses an identity projection fallback when loading legacy v3 adapters).

## License

Apache-2.0 — Source repository: https://github.com/TrungDev2431/vicaption-pro
"""


def _copy_filtered(src_root: Path, dst_root: Path, *, exclude_names: set[str] | None = None) -> int:
    if not src_root.exists():
        return 0
    excluded = exclude_names or set()
    copied = 0
    for p in sorted(src_root.rglob("*")):
        if not p.is_file():
            continue
        if p.name in excluded or p.suffix.lower() in {".zip", ".pt", ".pth", ".pkl"}:
            continue
        if p.suffix.lower() in _ALLOWED_SUFFIXES or "lora_adapter" in p.parts:
            dest = dst_root / p.relative_to(src_root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            copied += 1
    return copied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload ViCaption-Pro v2.0 checkpoints to Hugging Face Hub.")
    parser.add_argument("--repo_id", type=str, default="trantrung2435/vicaption-pro-v2")
    parser.add_argument("--artifacts_root", type=str, default="outputs/kaggle_v3")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from huggingface_hub import HfApi

    artifacts = Path(args.artifacts_root)
    if not artifacts.exists():
        raise FileNotFoundError(f"Artifacts directory not found: {artifacts}")

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    who = api.whoami()
    logger.info("Authenticated on Hugging Face Hub as: %s", who.get("name", "unknown"))

    bench_md_path = artifacts / "reports" / "benchmark_results.md"
    bench_md = bench_md_path.read_text(encoding="utf-8") if bench_md_path.exists() else ""

    with tempfile.TemporaryDirectory(prefix="vicaption_hf_stage_") as stage_str:
        stage = Path(stage_str)
        (stage / "README.md").write_text(build_model_card(args.repo_id, bench_md), encoding="utf-8")

        n_out = _copy_filtered(artifacts / "outputs", stage / "outputs", exclude_names={"last_resume.pt"})
        n_rep = _copy_filtered(artifacts / "reports", stage / "reports")
        n_tok = _copy_filtered(artifacts / "tokenizers", stage / "tokenizers")

        # Ensure search_index/bm25_tokens.json exists, uses safe JSON (no pickle), and has repaired Vietnamese tones
        idx_src = artifacts / "search_index"
        json_tok_src = idx_src / "bm25_tokens.json"
        meta_src = idx_src / "metadata.json"
        if json_tok_src.exists():
            raw_tokens = json.loads(json_tok_src.read_text(encoding="utf-8"))
            clean_tokens = [
                [fix_vietnamese_tone_placement(str(tok)) for tok in doc] or ["ảnh"]
                for doc in raw_tokens
            ]
            json_tok_src.write_text(json.dumps(clean_tokens, ensure_ascii=False), encoding="utf-8")
        elif meta_src.exists():
            meta_payload = json.loads(meta_src.read_text(encoding="utf-8"))
            clean_tokens = [
                tokenize_for_eval(
                    " ".join(
                        [
                            str(item.get("generated_caption", "")),
                            *[str(c) for c in item.get("ground_truth_captions", [])],
                        ]
                    ),
                    mode="word",
                )
                or ["ảnh"]
                for item in meta_payload.get("items", [])
            ]
            json_tok_src.write_text(json.dumps(clean_tokens, ensure_ascii=False), encoding="utf-8")
            logger.info("Rebuilt safe tone-normalized JSON %s from metadata.json", json_tok_src)

        n_idx = _copy_filtered(idx_src, stage / "search_index")

        staged_files = [p for p in stage.rglob("*") if p.is_file()]
        total_mb = sum(p.stat().st_size for p in staged_files) / (1024 * 1024)
        logger.info(
            "Staged %d files (%.2f MB) -> outputs=%d, reports=%d, tokenizers=%d, search_index=%d",
            len(staged_files),
            total_mb,
            n_out,
            n_rep,
            n_tok,
            n_idx,
        )

        if args.dry_run:
            for p in sorted(staged_files):
                print(f"  {p.relative_to(stage).as_posix()} ({p.stat().st_size:,} bytes)")
            logger.info("Dry run complete; skipped Hub upload.")
            return

        api.create_repo(
            repo_id=args.repo_id,
            repo_type="model",
            private=args.private,
            exist_ok=True,
        )
        commit_msg = (
            f"feat: upload ViCaption-Pro v2.0 Kaggle v3 checkpoints, Exp-5 LoRA, tokenizers, and reports "
            f"({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})"
        )
        api.upload_folder(
            folder_path=str(stage),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=commit_msg,
        )
        logger.info("Successfully uploaded model bundle to https://huggingface.co/%s", args.repo_id)


if __name__ == "__main__":
    main()
