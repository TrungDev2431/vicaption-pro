"""Fault-tolerant, resumable overnight runner for Kaggle GPU (T4 / P100) or local dry-run.

Executes sequentially:
  1. Data preparation (skips if train.jsonl exists)
  2. Exp-1: CNN + Adaptive LSTM-Attention (Word Tokenizer, Stage 1 XE)
  3. Exp-2a: CNN + Modern Transformer (Word Tokenizer, Stage 1 XE)
  4. Exp-2b: CNN + Modern Transformer (Subword BPE Tokenizer, Stage 1 XE)
  5. Exp-3: SigLIP-2 + Modern Transformer (Word Tokenizer, Stage 1 XE)
  6. Exp-4: SigLIP-2 + Modern Transformer (Stage 2 Multi-Sample SCST from Exp-3)
  7. Exp-5 (optional): SigLIP-2 + MLP Projector + Qwen2.5-0.5B-Instruct (LoRA)
  8. Hybrid Search Index + Recall@K (SigLIP-2 or lightweight_local in fast_dev_run)
  9. Full Canonical Evaluation + Error Analysis (all checkpoints)
  10. ONNX Export + Lightweight Artifacts Zip (excludes heavy last_resume.pt files)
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
        "batch_size_xe": args.batch_size_xe,
        "batch_size_scst": args.batch_size_scst,
        "fast_dev_run": bool(args.fast_dev_run),
        "hf_repo_id": args.hf_repo_id or "",
    }


def _upload_to_hf_optional(
    repo_id: str,
    output_root: Path,
    reports_dir: Path,
    search_index_dir: Path,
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
            for base, prefix in ((reports_dir, "reports"), (search_index_dir, "search_index")):
                if not base.exists():
                    continue
                for p in sorted(base.rglob("*")):
                    if p.is_file() and p.suffix.lower() in {".safetensors", ".json", ".jsonl", ".md", ".pkl", ".onnx", ".csv", ".png"}:
                        dest = stage / prefix / p.relative_to(base)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, dest)
            for p in sorted(output_root.rglob("*")):
                if not p.is_file() or p.name == "last_resume.pt" or p.suffix.lower() == ".zip":
                    continue
                if p.suffix.lower() in {".safetensors", ".json", ".jsonl", ".md", ".pkl"} or "lora_adapter" in p.parts:
                    dest = stage / "outputs" / p.relative_to(output_root)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dest)
            api.upload_folder(
                folder_path=str(stage),
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"chore: upload ViCaption-Pro artifacts ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})",
            )
        logger.info("Uploaded artifacts backup to Hugging Face Hub: https://huggingface.co/%s", repo_id)
        return True
    except Exception as exc:
        logger.warning("HF Hub backup upload failed (local zip is intact): %s", exc)
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full ViCaption-Pro overnight pipeline.")
    parser.add_argument("--preset", type=str, default="uit_viic", choices=["uit_viic", "ktvic"])
    parser.add_argument("--data_dir", type=str, default=None, help="Override canonical data directory.")
    parser.add_argument("--output_root", type=str, default="outputs/kaggle_run")
    parser.add_argument("--reports_dir", type=str, default="reports/kaggle_eval")
    parser.add_argument("--search_index_dir", type=str, default=None)
    parser.add_argument("--bpe_vocab_size", type=int, default=8000)
    parser.add_argument("--epochs_xe", type=int, default=15)
    parser.add_argument("--epochs_scst", type=int, default=8)
    parser.add_argument("--epochs_vlm", type=int, default=4)
    parser.add_argument("--batch_size_xe", type=int, default=32)
    parser.add_argument("--batch_size_scst", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--skip_vlm_lora", action="store_true")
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
) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    include_suffixes = {".safetensors", ".json", ".jsonl", ".md", ".pkl", ".onnx", ".csv", ".png"}
    seen: set[str] = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for base, prefix in ((reports_dir, "reports"), (search_index_dir, "search_index")):
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix.lower() in include_suffixes:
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
    logger.info("Run manifest: git=%s (%s, dirty=%s) | device=%s", manifest["git_sha"], manifest["git_branch"], manifest["git_dirty"], manifest["gpu_name"])

    # 1. Data preparation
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
        f"train.early_stopping_patience={0 if args.fast_dev_run else 5}",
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
        "train.grad_accum_steps=2",
        f"train.epochs={args.epochs_scst}",
        f"output_dir={exp4_dir.as_posix()}",
        *common_train,
    ]
    if init_ckpt.exists():
        exp4_cmd.append(f"train.init_checkpoint={init_ckpt.as_posix()}")
    _run_stage("exp4_siglip_transformer_scst", exp4_cmd, state, state_path, force=args.force)

    # 7. Hybrid Cross-Modal Search Index & Recall@K
    search_backend = "lightweight_local" if args.fast_dev_run else "siglip"
    _run_stage(
        "build_search_index",
        [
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
            "--evaluate",
        ],
        state,
        state_path,
        force=args.force,
    )

    # 8. Full Canonical Benchmark & Error Analysis for Exp-1..Exp-4
    ckpts = [
        str(d)
        for d in (exp1_dir, exp2a_dir, exp2b_dir, exp3_dir, exp4_dir)
        if (d / "best.safetensors").exists()
    ]
    _run_stage(
        "evaluate_benchmarks",
        [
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
            "--checkpoints",
            *ckpts,
        ],
        state,
        state_path,
        force=args.force,
    )

    # 9. Exp-5 (Optional): SigLIP-2 + MLP Projector + Qwen2.5-0.5B-Instruct (LoRA)
    if not args.skip_vlm_lora:
        exp5_dir = out_root / "exp5_siglip_lora_vlm"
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
            "4" if args.fast_dev_run else "8",
            "--grad_accum",
            "4",
            "--num_workers",
            str(num_workers),
            "--append_eval_json",
            str(reports_dir / "metrics.json"),
            "--append_eval_md",
            str(reports_dir / "benchmark_results.md"),
        ]
        if args.fast_dev_run:
            vlm_cmd.append("--fast_dev_run")
        _run_stage("exp5_siglip_lora_vlm", vlm_cmd, state, state_path, force=args.force, allow_failure=True)

    # 10. ONNX Export smoke + artifact bundle zip
    _run_stage(
        "export_onnx",
        [
            py,
            "scripts/export_onnx.py",
            "--backbone",
            "resnet18",
            "--image_size",
            "128",
            "--output_dir",
            str(reports_dir / "onnx"),
            "--no_pretrained",
            "--skip_int8",
        ],
        state,
        state_path,
        force=args.force,
        allow_failure=True,
    )

    manifest["completed_stages"] = list(state["completed"])
    manifest["failed_stages"] = dict(state["failed"])
    manifest["timings_sec"] = dict(state["timings_sec"])
    _save_state(manifest_path, manifest)

    zip_path = _build_artifact_zip(
        output_root=out_root,
        reports_dir=reports_dir,
        search_index_dir=search_dir,
        zip_path=out_root / "vicaption_kaggle_artifacts.zip",
    )
    size_mb = round(zip_path.stat().st_size / (1024 * 1024), 2)
    manifest["artifact_zip_mb"] = size_mb
    if args.hf_repo_id and not args.fast_dev_run:
        manifest["hf_uploaded"] = _upload_to_hf_optional(
            repo_id=args.hf_repo_id,
            output_root=out_root,
            reports_dir=reports_dir,
            search_index_dir=search_dir,
        )
    _save_state(manifest_path, manifest)
    logger.info("ALL STAGES FINISHED! Artifact bundle: %s (%.2f MB)", zip_path, size_mb)


if __name__ == "__main__":
    main()
