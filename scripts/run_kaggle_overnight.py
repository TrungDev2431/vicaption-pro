"""Fault-tolerant, resumable overnight runner for Kaggle GPU (T4 / P100) or local dry-run.

Executes sequentially (Kaggle Version 4 — Gói B + Gói C full pipeline):
  1. Clean Multi-Domain Data Preparation (`uit_viic_ktvic` ~7,943 imgs, 0% pHash leakage)
  2. Exp-1: ConvNeXt-Small + Adaptive LSTM-Attention (Word Tokenizer, Stage 1 XE)
  3. Exp-2a: ConvNeXt-Small + Modern Transformer (Word Tokenizer, Stage 1 XE)
  4. Exp-2b: ConvNeXt-Small + Modern Transformer (Subword BPE Tokenizer, Stage 1 XE)
  5. Exp-3: SigLIP-2 + Modern Transformer (Word Tokenizer, Stage 1 XE)
  6. Exp-4: SigLIP-2 + Modern Transformer (Stage 2 Multi-Sample SCST from Exp-3)
  7. Exp-5: SigLIP-2 + MLP Projector + Qwen2.5-0.5B-Instruct (Multi-Style SFT LoRA + encoder_proj)
  8. SigLIP-2 Contrastive Fine-Tuning (Symmetric InfoNCE on train, Val R@1 selection)
  9. Leakage-Free Hybrid Search Index (Contrastive SigLIP-2 + Exp-4 generated BM25 + Val-tuned RRF)
 10. Full Canonical Evaluation (BLEU/CIDEr-D/ROUGE-L/CLIPScore/PhoBERT BERTScore + Bootstrap/Wilcoxon)
 11. Real ONNX FP32 + INT8 Quantization & CPU Benchmark + Compact Artifacts Zip
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vicaption.utils.logging_utils import get_logger

logger = get_logger("kaggle_overnight")


def _git_cmd(args: list[str]) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def _collect_run_manifest(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_cmd(["rev-parse", "--short", "HEAD"]) or "unknown",
        "git_branch": _git_cmd(["rev-parse", "--abbrev-ref", "HEAD"]) or "unknown",
        "git_dirty": bool(_git_cmd(["status", "--porcelain"])),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "gpu_count": int(torch.cuda.device_count()) if cuda_ok else 0,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "cpu",
        "preset": args.preset,
        "epochs_xe": args.epochs_xe,
        "epochs_scst": args.epochs_scst,
        "epochs_vlm": args.epochs_vlm,
        "epochs_contrastive": args.epochs_contrastive,
        "batch_size_xe": args.batch_size_xe,
        "batch_size_scst": args.batch_size_scst,
        "batch_size_contrastive": args.batch_size_contrastive,
        "multi_style_vlm": not args.no_multi_style_vlm,
        "fast_dev_run": bool(args.fast_dev_run),
        "hf_repo_id": args.hf_repo_id or "",
    }


def _upload_to_hf_optional(
    repo_id: str,
    output_root: Path,
    reports_dir: Path,
    search_index_dir: Path,
    tokenizers_dir: Path | None = None,
) -> bool:
    import os
    import shutil
    import tempfile

    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        logger.warning("huggingface_hub unavailable, skipping HF upload: %s", exc)
        return False

    token = os.environ.get("HF_TOKEN") or None
    if token is None:
        try:
            api_check = HfApi()
            _ = api_check.whoami()
        except Exception:
            logger.info("[SKIP] HF_TOKEN not set / not logged in; skipping HF Hub backup.")
            return False

    try:
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="vicaption_hf_") as stage_str:
            stage = Path(stage_str)
            roots: list[tuple[Path, str]] = [
                (reports_dir, "reports"),
                (search_index_dir, "search_index"),
            ]
            if tokenizers_dir is not None and tokenizers_dir.exists():
                roots.append((tokenizers_dir, "tokenizers"))
            for base, prefix in roots:
                if not base.exists():
                    continue
                for p in sorted(base.rglob("*")):
                    if p.is_file() and p.suffix.lower() in {".safetensors", ".json", ".jsonl", ".md", ".onnx", ".csv", ".png"}:
                        if p.name == "encoder.onnx" and (p.parent / "encoder_int8.onnx").exists():
                            continue
                        dest = stage / prefix / p.relative_to(base)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, dest)
            for p in sorted(output_root.rglob("*")):
                if not p.is_file() or p.name == "last_resume.pt" or p.suffix.lower() == ".zip":
                    continue
                if p.suffix.lower() in {".safetensors", ".json", ".jsonl", ".md"} or "lora_adapter" in p.parts:
                    dest = stage / "outputs" / p.relative_to(output_root)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dest)
            api.upload_folder(
                folder_path=str(stage),
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"chore: upload ViCaption-Pro v4 artifacts ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})",
            )
        logger.info("Uploaded artifacts backup to Hugging Face Hub: https://huggingface.co/%s", repo_id)
        return True
    except Exception as exc:
        logger.warning("HF Hub backup upload failed (local zip is intact): %s", exc)
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full ViCaption-Pro overnight pipeline.")
    parser.add_argument(
        "--preset",
        type=str,
        default="uit_viic_ktvic",
        choices=["uit_viic", "ktvic", "uit_viic_ktvic"],
    )
    parser.add_argument("--data_dir", type=str, default=None, help="Override canonical data directory.")
    parser.add_argument("--output_root", type=str, default="outputs/kaggle_run")
    parser.add_argument("--reports_dir", type=str, default="reports/kaggle_eval")
    parser.add_argument("--search_index_dir", type=str, default=None)
    parser.add_argument("--bpe_vocab_size", type=int, default=8000)
    parser.add_argument("--epochs_xe", type=int, default=8)
    parser.add_argument("--epochs_scst", type=int, default=5)
    parser.add_argument("--epochs_vlm", type=int, default=2)
    parser.add_argument("--epochs_contrastive", type=int, default=8)
    parser.add_argument("--batch_size_xe", type=int, default=64)
    parser.add_argument("--batch_size_scst", type=int, default=32)
    parser.add_argument("--grad_accum_scst", type=int, default=1)
    parser.add_argument("--batch_size_vlm", type=int, default=8)
    parser.add_argument("--grad_accum_vlm", type=int, default=2)
    parser.add_argument("--batch_size_contrastive", type=int, default=64)
    parser.add_argument("--freeze_encoder_epochs", type=int, default=2)
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--skip_vlm_lora", action="store_true")
    parser.add_argument("--no_multi_style_vlm", action="store_true")
    parser.add_argument("--skip_contrastive", action="store_true")
    parser.add_argument("--skip_semantic_metrics", action="store_true")
    parser.add_argument("--hf_repo_id", type=str, default=None, help="Optional HF Hub model repo for backup upload.")
    parser.add_argument("--fast_dev_run", action="store_true", help="Offline CPU smoke test of all stages.")
    parser.add_argument("--force", action="store_true", help="Ignore overnight_state.json and rerun all stages.")
    return parser.parse_args()


def _load_state(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {"completed": [], "timings_sec": {}, "failed": {}}
    return {"completed": [], "timings_sec": {}, "failed": {}}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_stage(
    name: str,
    cmd: list[str],
    state: dict[str, Any],
    state_path: Path,
    force: bool = False,
    allow_failure: bool = False,
) -> bool:
    if not force and name in state["completed"]:
        logger.info("[SKIP] Stage '%s' already completed.", name)
        return True

    logger.info("=== [START] %s ===", name)
    logger.info("CMD: %s", " ".join(cmd))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        state["failed"][name] = {"returncode": proc.returncode, "elapsed_sec": elapsed}
        _save_state(state_path, state)
        logger.error("[FAIL] Stage '%s' exited with code %d after %.2fs", name, proc.returncode, elapsed)
        if allow_failure:
            return False
        raise SystemExit(proc.returncode)

    state["failed"].pop(name, None)
    if name not in state["completed"]:
        state["completed"].append(name)
    state["timings_sec"][name] = elapsed
    _save_state(state_path, state)
    logger.info("=== [DONE] %s (%.2fs) ===", name, elapsed)
    return True


def _build_artifact_zip(
    output_root: Path,
    reports_dir: Path,
    search_index_dir: Path,
    zip_path: Path,
    tokenizers_dir: Path | None = None,
) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    include_suffixes = {".safetensors", ".json", ".jsonl", ".md", ".onnx", ".csv", ".png"}
    seen: set[str] = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        bundles: list[tuple[Path, str]] = [
            (reports_dir, "reports"),
            (search_index_dir, "search_index"),
        ]
        if tokenizers_dir is not None and tokenizers_dir.exists():
            bundles.append((tokenizers_dir, "tokenizers"))
        for base, prefix in bundles:
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in include_suffixes:
                    continue
                # Keep compact INT8 ONNX in zip; skip duplicate large FP32 ONNX when INT8 succeeded
                if p.name == "encoder.onnx" and (p.parent / "encoder_int8.onnx").exists():
                    continue
                arc = (Path(prefix) / p.relative_to(base)).as_posix()
                if arc not in seen:
                    zf.write(p, arcname=arc)
                    seen.add(arc)
        if output_root.exists():
            for p in sorted(output_root.rglob("*")):
                if not p.is_file():
                    continue
                if search_index_dir.exists() and p.resolve().is_relative_to(search_index_dir.resolve()):
                    continue
                if p.name in {"last_resume.pt", zip_path.name}:
                    continue
                if p.suffix.lower() in include_suffixes or "lora_adapter" in p.parts:
                    arc = (Path("outputs") / p.relative_to(output_root)).as_posix()
                    if arc not in seen:
                        zf.write(p, arcname=arc)
                        seen.add(arc)
    return zip_path


def main() -> None:
    args = parse_args()
    py = sys.executable
    out_root = Path(args.output_root)
    reports_dir = Path(args.reports_dir)
    data_dir = Path(args.data_dir) if args.data_dir else Path(f"data/canonical/{args.preset}")
    search_dir = Path(args.search_index_dir) if args.search_index_dir else (out_root / "search_index")
    out_root.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    state_path = out_root / "overnight_state.json"
    state = _load_state(state_path)
    manifest_path = out_root / "run_manifest.json"
    manifest = _collect_run_manifest(args)
    _save_state(manifest_path, manifest)
    logger.info(
        "Run manifest: git=%s (%s, dirty=%s) | preset=%s | device=%s",
        manifest["git_sha"],
        manifest["git_branch"],
        manifest["git_dirty"],
        args.preset,
        manifest["gpu_name"],
    )

    # 1. Clean Multi-Domain Data Preparation (UIT-ViIC + KTVIC)
    if not (data_dir / "train.jsonl").exists():
        _run_stage(
            "prepare_data",
            [
                py,
                "scripts/prepare_data.py",
                "--preset",
                args.preset,
                "--output_dir",
                str(data_dir),
                "--bpe_vocab_size",
                str(args.bpe_vocab_size),
            ],
            state,
            state_path,
            force=args.force,
        )
    else:
        logger.info("[SKIP] Data already prepared at %s", data_dir)

    fast_flag = "train.fast_dev_run=true" if args.fast_dev_run else "train.fast_dev_run=false"
    num_workers = 0 if args.fast_dev_run else args.num_workers
    bsz_xe = 8 if args.fast_dev_run else args.batch_size_xe
    bsz_scst = 8 if args.fast_dev_run else args.batch_size_scst
    common_train = [
        f"data.root={data_dir.as_posix()}",
        f"num_workers={num_workers}",
        f"train.freeze_encoder_epochs={1 if args.fast_dev_run else args.freeze_encoder_epochs}",
        f"train.early_stopping_patience={0 if args.fast_dev_run else args.early_stopping_patience}",
        f"train.cleanup_resume_on_finish={'false' if args.fast_dev_run else 'true'}",
        fast_flag,
    ]

    # 2. Exp-1: CNN + Adaptive LSTM-Attention (Word)
    exp1_dir = out_root / "exp1_cnn_lstm_attn_xe"
    _run_stage(
        "exp1_cnn_lstm_attn_xe",
        [
            py,
            "scripts/train.py",
            "model=exp1_cnn_lstm_attn",
            "train=stage1_xe",
            "data.tokenizer_type=word",
            f"data.batch_size={bsz_xe}",
            f"train.epochs={args.epochs_xe}",
            f"output_dir={exp1_dir.as_posix()}",
            *common_train,
        ],
        state,
        state_path,
        force=args.force,
    )

    # 3. Exp-2a: CNN + Modern Transformer (Word - fair decoder comparison)
    exp2a_dir = out_root / "exp2a_cnn_transformer_word_xe"
    _run_stage(
        "exp2a_cnn_transformer_word_xe",
        [
            py,
            "scripts/train.py",
            "model=exp2_cnn_transformer",
            "train=stage1_xe",
            "data.tokenizer_type=word",
            f"data.batch_size={bsz_xe}",
            f"train.epochs={args.epochs_xe}",
            f"output_dir={exp2a_dir.as_posix()}",
            *common_train,
        ],
        state,
        state_path,
        force=args.force,
    )

    # 4. Exp-2b: CNN + Modern Transformer (Subword BPE - tokenizer ablation)
    exp2b_dir = out_root / "exp2b_cnn_transformer_bpe_xe"
    _run_stage(
        "exp2b_cnn_transformer_bpe_xe",
        [
            py,
            "scripts/train.py",
            "model=exp2_cnn_transformer",
            "train=stage1_xe",
            "data.tokenizer_type=subword",
            f"data.batch_size={bsz_xe}",
            f"train.epochs={args.epochs_xe}",
            f"output_dir={exp2b_dir.as_posix()}",
            *common_train,
        ],
        state,
        state_path,
        force=args.force,
    )

    # 5. Exp-3: SigLIP-2 + Modern Transformer (Word, Stage 1 XE)
    exp3_dir = out_root / "exp3_siglip_transformer_xe"
    _run_stage(
        "exp3_siglip_transformer_xe",
        [
            py,
            "scripts/train.py",
            "model=exp3_siglip_transformer",
            "train=stage1_xe",
            "data.tokenizer_type=word",
            f"data.batch_size={bsz_xe}",
            f"train.epochs={args.epochs_xe}",
            f"output_dir={exp3_dir.as_posix()}",
            *common_train,
        ],
        state,
        state_path,
        force=args.force,
    )

    # 6. Exp-4: SigLIP-2 + Modern Transformer (Stage 2 Multi-Sample SCST from Exp-3)
    exp4_dir = out_root / "exp4_siglip_transformer_scst"
    init_ckpt = exp3_dir / "best.safetensors"
    exp4_cmd = [
        py,
        "scripts/train.py",
        "model=exp3_siglip_transformer",
        "train=stage2_scst",
        "data.tokenizer_type=word",
        f"data.batch_size={bsz_scst}",
        f"train.grad_accum_steps={args.grad_accum_scst}",
        f"train.epochs={args.epochs_scst}",
        f"output_dir={exp4_dir.as_posix()}",
        *common_train,
    ]
    if init_ckpt.exists():
        exp4_cmd.append(f"train.init_checkpoint={init_ckpt.as_posix()}")
    _run_stage("exp4_siglip_transformer_scst", exp4_cmd, state, state_path, force=args.force)

    # 7. Exp-5: SigLIP-2 + MLP Projector + Qwen2.5-0.5B-Instruct (Multi-Style SFT LoRA + encoder_proj)
    exp5_dir = out_root / "exp5_siglip_lora_vlm"
    if not args.skip_vlm_lora:
        vlm_cmd = [
            py,
            "scripts/train_vlm_lora.py",
            "--data_dir",
            str(data_dir),
            "--output_dir",
            str(exp5_dir),
            "--epochs",
            str(args.epochs_vlm),
            "--batch_size",
            "4" if args.fast_dev_run else str(args.batch_size_vlm),
            "--grad_accum",
            "1" if args.fast_dev_run else str(args.grad_accum_vlm),
            "--num_workers",
            str(num_workers),
        ]
        if args.no_multi_style_vlm:
            vlm_cmd.append("--no_multi_style")
        if args.fast_dev_run:
            vlm_cmd.append("--fast_dev_run")
        _run_stage("exp5_siglip_lora_vlm", vlm_cmd, state, state_path, force=args.force, allow_failure=True)

    # 8. SigLIP-2 Contrastive Fine-Tuning (boosts Vietnamese Dense R@1 dramatically)
    contrastive_dir = out_root / "siglip_contrastive"
    if not args.skip_contrastive:
        cont_cmd = [
            py,
            "scripts/finetune_siglip_retrieval.py",
            "--data_dir",
            str(data_dir),
            "--output_dir",
            str(contrastive_dir),
            "--model_name",
            "google/siglip2-base-patch16-224",
            "--epochs",
            str(args.epochs_contrastive),
            "--batch_size",
            "8" if args.fast_dev_run else str(args.batch_size_contrastive),
            "--num_workers",
            str(num_workers),
        ]
        if args.fast_dev_run:
            cont_cmd.append("--fast_dev_run")
        _run_stage("finetune_siglip_contrastive", cont_cmd, state, state_path, force=args.force, allow_failure=True)

    # 9. Leakage-Free Hybrid Search Index (Contrastive SigLIP-2 + Exp-4 Generated Captions BM25 + Val-Tuned RRF)
    search_backend = "lightweight_local" if args.fast_dev_run else "siglip"
    caption_ckpt_for_index = next(
        (d for d in (exp4_dir, exp3_dir, exp1_dir) if (d / "best.safetensors").exists()),
        None,
    )
    search_cmd = [
        py,
        "scripts/build_search_index.py",
        "--data_dir",
        str(data_dir),
        "--output_dir",
        str(search_dir),
        "--backend",
        search_backend,
        "--model_name",
        "google/siglip2-base-patch16-224",
        "--tune_rrf_on_val",
        "--evaluate",
    ]
    if not args.fast_dev_run and (contrastive_dir / "contrastive_delta.safetensors").exists():
        search_cmd.extend(["--contrastive_checkpoint", str(contrastive_dir)])
    if caption_ckpt_for_index is not None:
        search_cmd.extend(
            [
                "--caption_checkpoint",
                str(caption_ckpt_for_index),
                "--caption_batch_size",
                "16" if args.fast_dev_run else "64",
                "--caption_beam_size",
                "1" if args.fast_dev_run else "2",
                "--leakage_free",
            ]
        )
    _run_stage("build_search_index", search_cmd, state, state_path, force=args.force)

    # 10. Full Canonical Benchmark + CLIPScore + PhoBERT BERTScore + Bootstrap/Wilcoxon (Exp-1 -> Exp-5)
    ckpts = [
        str(d)
        for d in (exp1_dir, exp2a_dir, exp2b_dir, exp3_dir, exp4_dir)
        if (d / "best.safetensors").exists()
    ]
    if (exp5_dir / "vlm_config.json").exists() and (exp5_dir / "projector.safetensors").exists():
        ckpts.append(str(exp5_dir))

    eval_cmd = [
        py,
        "scripts/evaluate.py",
        "--data_dir",
        str(data_dir),
        "--output_dir",
        str(reports_dir),
        "--split",
        "test",
        "--beam_size",
        "2" if args.fast_dev_run else "3",
        "--max_len",
        "16" if args.fast_dev_run else "32",
        "--batch_size",
        "8" if args.fast_dev_run else "16",
        "--reuse_predictions",
        "--run_significance",
        "--bootstrap_resamples",
        "200" if args.fast_dev_run else "10000",
    ]
    if not args.skip_semantic_metrics:
        if args.fast_dev_run:
            eval_cmd.extend(["--include_clipscore", "--clip_backend", "lightweight_local"])
        else:
            eval_cmd.extend(["--include_clipscore", "--clip_backend", "siglip", "--include_bertscore"])
    eval_cmd.extend(["--checkpoints", *ckpts])
    _run_stage("evaluate_benchmarks", eval_cmd, state, state_path, force=args.force)

    # 11. Real ONNX FP32 + INT8 Quantization & CPU Benchmark
    onnx_ckpt = exp1_dir if (exp1_dir / "best.safetensors").exists() else None
    onnx_cmd = [
        py,
        "scripts/export_onnx.py",
        "--output_dir",
        str(reports_dir / "onnx"),
        "--warmup_runs",
        "1" if args.fast_dev_run else "3",
        "--benchmark_runs",
        "3" if args.fast_dev_run else "15",
    ]
    if onnx_ckpt is not None:
        onnx_cmd.extend(["--checkpoint", str(onnx_ckpt)])
    else:
        onnx_cmd.extend(["--backbone", "resnet18", "--image_size", "128", "--no_pretrained"])
    _run_stage("export_onnx", onnx_cmd, state, state_path, force=args.force, allow_failure=True)

    manifest["completed_stages"] = list(state["completed"])
    manifest["failed_stages"] = dict(state["failed"])
    manifest["timings_sec"] = dict(state["timings_sec"])
    _save_state(manifest_path, manifest)

    zip_path = _build_artifact_zip(
        output_root=out_root,
        reports_dir=reports_dir,
        search_index_dir=search_dir,
        zip_path=out_root / "vicaption_kaggle_artifacts.zip",
        tokenizers_dir=data_dir / "tokenizers",
    )
    size_mb = round(zip_path.stat().st_size / (1024 * 1024), 2)
    manifest["artifact_zip_mb"] = size_mb
    if args.hf_repo_id and not args.fast_dev_run:
        manifest["hf_uploaded"] = _upload_to_hf_optional(
            repo_id=args.hf_repo_id,
            output_root=out_root,
            reports_dir=reports_dir,
            search_index_dir=search_dir,
            tokenizers_dir=data_dir / "tokenizers",
        )
    _save_state(manifest_path, manifest)
    logger.info("ALL STAGES FINISHED! Artifact bundle: %s (%.2f MB)", zip_path, size_mb)


if __name__ == "__main__":
    main()
