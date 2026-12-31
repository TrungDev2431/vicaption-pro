"""Stage and upload ViCaption-Pro v2.0 trained checkpoints, tokenizers, reports, and Model Card to HF Hub."""

from __future__ import annotations

import argparse
import inspect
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


def _read_text_optional(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def _read_json_optional(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _read_first_text(paths: list[Path]) -> str:
    for p in paths:
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    return ""


def _read_first_json(paths: list[Path]) -> dict:
    for p in paths:
        if p.exists():
            data = _read_json_optional(p)
            if data:
                return data
    return {}


def build_model_card(repo_id: str, artifacts_root: Path) -> str:
    reports_dir = artifacts_root / "reports"
    bench_md = _read_text_optional(reports_dir / "benchmark_results.md")
    onnx_md = _read_first_text(
        [
            reports_dir / "onnx_benchmark.md",
            reports_dir / "onnx" / "onnx_benchmark.md",
        ]
    )
    contrastive = _read_first_json(
        [
            reports_dir / "contrastive_eval.json",
            artifacts_root / "outputs" / "siglip_contrastive" / "contrastive_eval.json",
        ]
    )
    retrieval = _read_first_json(
        [
            reports_dir / "retrieval_eval.json",
            artifacts_root / "search_index" / "retrieval_eval.json",
        ]
    )
    manifest = _read_first_json(
        [
            reports_dir / "run_manifest.json",
            artifacts_root / "outputs" / "run_manifest.json",
        ]
    )
    release_manifest = _read_json_optional(reports_dir / "release_manifest.json")

    cap_src = release_manifest.get("captioning_and_onnx_source") or {}
    ret_src = release_manifest.get("retrieval_and_contrastive_source") or {}
    is_hybrid_release = bool(release_manifest)

    git_sha = str(cap_src.get("git_sha") or manifest.get("git_sha") or "fbba3e9")
    ret_sha = str(ret_src.get("git_sha") or "04641bc")
    n_train = contrastive.get("num_train_images", 5957)
    n_val = contrastive.get("num_val_images", 993)
    n_test = contrastive.get("num_test_images", 993)
    n_total = n_train + n_val + n_test

    c_before = contrastive.get("test_before") or {}
    c_after = contrastive.get("test_after") or {}
    c_delta = contrastive.get("delta_test_r1")
    delta_str = f"{c_delta:+.2f} pp" if isinstance(c_delta, (int, float)) else "N/A"

    full_g = retrieval.get("full_gallery") or {}
    test_g = retrieval.get("test_gallery") or {}
    proto = retrieval.get("protocol") or {}
    rrf_cfg = proto.get("recommended_rrf") or {}

    if is_hybrid_release:
        title_suffix = "Best-of-Breed Release: Kaggle v6 Captioning/ONNX + Kaggle v5 Retrieval"
        intro_line = (
            f"Best-of-Breed multi-domain release combining **Kaggle v6** captioning/Multi-Style/ONNX checkpoints "
            f"(commit `{git_sha}`: `exp4 SCST` 10 ep `CIDEr-D 128.32 / CLIPScore 28.79 / RefCLIP 43.36`, `exp5 Multi-Style` 4 ep `\"Ảnh: ...\"` SEO format) "
            f"with **Kaggle v5** peak **Contrastive SigLIP-2** & leakage-free Hybrid Search index "
            f"(commit `{ret_sha}`: 8 ep peak `Test R@1 33.23%`, `Full Gallery Dense R@1 12.79%`, `Hybrid R@10 36.05%`)."
        )
        provenance_section = f"""
## Release Provenance (`reports/release_manifest.json`)

- **Captioning (`exp1..exp5`), Tokenizers & ONNX:** Kaggle Version {cap_src.get('kaggle_version', 6)} (`commit {git_sha}`)
- **Contrastive SigLIP-2 & Hybrid Search Index:** Kaggle Version {ret_src.get('kaggle_version', 5)} (`commit {ret_sha}`, `{ret_src.get('contrastive_epochs', 8)}` epochs — selected over v6 14-epoch run for stronger top-1 recall & MRR)
"""
    else:
        title_suffix = "Multi-Domain Release"
        intro_line = (
            f"Official trained checkpoints (**commit `{git_sha}`**), Vietnamese Word/BPE tokenizers, "
            f"**Contrastive SigLIP-2** retrieval delta, **lossless Multi-Style `Exp-5` LoRA**, "
            f"leakage-free Hybrid Search index (`{n_total:,}` clean images), statistical significance reports, "
            f"and ONNX FP32/INT8 CPU exports."
        )
        provenance_section = ""

    retrieval_section = ""
    if contrastive or retrieval:
        retrieval_section = f"""
## Contrastive SigLIP-2 & Leakage-Free Hybrid Search

- **Fine-tuned checkpoint:** `outputs/siglip_contrastive/contrastive_delta.safetensors` (`{n_train:,}` train / `{n_val:,}` val / `{n_test:,}` test images).
- **Zero-shot → Contrastive (Test `N={n_test}`):** `R@1` **{c_before.get('R@1', 0):.2f}% → {c_after.get('R@1', 0):.2f}%** ({delta_str}), `R@5` **{c_before.get('R@5', 0):.2f}% → {c_after.get('R@5', 0):.2f}%**, `R@10` **{c_before.get('R@10', 0):.2f}% → {c_after.get('R@10', 0):.2f}%**, `MRR` **{c_before.get('MRR', 0):.2f}% → {c_after.get('MRR', 0):.2f}%**, `MedianRank` **{c_before.get('MedianRank', 0)} → {c_after.get('MedianRank', 0)}**.
- **Leakage-free Hybrid Index (`bm25_source={proto.get('bm25_source', 'generated_only')}`, `test_gt_in_bm25={proto.get('test_gt_in_bm25', False)}`, RRF `dense={rrf_cfg.get('dense_weight', 0.95)}` / `bm25={rrf_cfg.get('bm25_weight', 0.05)}`, `k={rrf_cfg.get('rrf_k', 20)}`):**
  - Full gallery (`{proto.get('num_total_gallery', n_total):,}` images): Dense `R@1={full_g.get('dense', {}).get('R@1', 0):.2f}%`, `R@5={full_g.get('dense', {}).get('R@5', 0):.2f}%`, `R@10={full_g.get('dense', {}).get('R@10', 0):.2f}%`; Hybrid RRF `R@1={full_g.get('hybrid_rrf', {}).get('R@1', 0):.2f}%`, `R@5={full_g.get('hybrid_rrf', {}).get('R@5', 0):.2f}%`, `R@10={full_g.get('hybrid_rrf', {}).get('R@10', 0):.2f}%`.
  - Test gallery (`{proto.get('num_test_queries', n_test):,}` images): Dense `R@1={test_g.get('dense', {}).get('R@1', 0):.2f}%`, `R@10={test_g.get('dense', {}).get('R@10', 0):.2f}%`; Hybrid RRF `R@1={test_g.get('hybrid_rrf', {}).get('R@1', 0):.2f}%`, `R@10={test_g.get('hybrid_rrf', {}).get('R@10', 0):.2f}%`.
"""

    onnx_section = f"\n## ONNX FP32 & INT8 CPU Benchmark\n\n{onnx_md}\n" if onnx_md else ""

    return f"""---
language:
  - vi
license: apache-2.0
library_name: pytorch
tags:
  - image-captioning
  - vietnamese
  - siglip2
  - contrastive-learning
  - lora
  - qwen2.5
  - scst
  - hybrid-search
  - multimodal
datasets:
  - ai-enthusiasm-community/UIT-ViIC
  - ai-enthusiasm-community/KTVIC
pipeline_tag: image-to-text
---

# ViCaption-Pro v2.0 — {title_suffix}

{intro_line} Source: **[ViCaption-Pro v2.0](https://github.com/TrungDev2431/vicaption-pro)**.
{provenance_section}
## Dataset & Splits (`UIT-ViIC + KTVIC`, 0% cross-dataset pHash leakage)

- **Total clean images:** `{n_total:,}` (`{n_train:,}` train / `{n_val:,}` val / `{n_test:,}` test)
- **Domains:** Sports (`UIT-ViIC`) + General scenes (`KTVIC`), normalized for Vietnamese tone placement and garbage captions removed.

## Benchmark Report (`N = {n_test}` test images)

{bench_md}
{retrieval_section}{onnx_section}
## Quick Download & Inference

```bash
# 1. Download all artifacts locally into outputs/kaggle_v6/
hf download {repo_id} --local-dir outputs/kaggle_v6

# 2. Launch FastAPI & Gradio 4-Tab Studio (auto-discovers outputs/kaggle_v6/)
uvicorn vicaption.api.main:app --host 127.0.0.1 --port 8000
python -m vicaption.ui.app --port 7860 --mcp
```

For Exp-5 Multi-Style LoRA inference (`standard`, `accessibility`, `ecommerce_seo`, `detailed`), ensure base backbones (`google/siglip2-base-patch16-224` and `Qwen/Qwen2.5-0.5B-Instruct`) are cached locally or run with `VICAPTION_ALLOW_HF_DOWNLOAD=1`.

## Security & Serialization Notes

- All model weights use `safetensors` (`best.safetensors`, `encoder_proj.safetensors`, `projector.safetensors`, `adapter_model.safetensors`, `contrastive_delta.safetensors`).
- BM25 search tokens are stored in safe, tone-normalized JSON format (`search_index/bm25_tokens.json`) rather than pickle.
- `exp5_siglip_lora_vlm` includes `encoder_proj.safetensors` alongside `projector.safetensors` and `lora_adapter/` for lossless local reload parity.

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
    parser.add_argument("--artifacts_root", type=str, default="outputs/kaggle_v6")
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

    with tempfile.TemporaryDirectory(prefix="vicaption_hf_stage_") as stage_str:
        stage = Path(stage_str)
        (stage / "README.md").write_text(build_model_card(args.repo_id, artifacts), encoding="utf-8")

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
            f"feat: upload ViCaption-Pro v2.0 Best-of-Breed release "
            f"(Kaggle v6 captioning/Multi-Style/ONNX + Kaggle v5 Contrastive SigLIP-2 & Hybrid Search) "
            f"({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})"
        )
        upload_kwargs: dict[str, object] = {
            "folder_path": str(stage),
            "repo_id": args.repo_id,
            "repo_type": "model",
            "commit_message": commit_msg,
        }
        if "delete_patterns" in inspect.signature(api.upload_folder).parameters:
            upload_kwargs["delete_patterns"] = [
                "outputs/*",
                "reports/*",
                "search_index/*",
                "tokenizers/*",
            ]
        api.upload_folder(**upload_kwargs)  # type: ignore[arg-type]
        logger.info("Successfully uploaded model bundle to https://huggingface.co/%s", args.repo_id)


if __name__ == "__main__":
    main()
