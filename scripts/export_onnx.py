"""CLI to export Visual Encoder (CNN or SigLIP) to ONNX FP32 + INT8 and benchmark CPU latency/parity."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

# Prevent Windows libiomp5md.dll dual-initialization crash when PyTorch & ONNX Runtime share a process
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file

from vicaption.contracts.interfaces import BaseVisualEncoder
from vicaption.models.encoders import TimmCNNEncoder, build_encoder
from vicaption.utils.logging_utils import get_logger

logger = get_logger("export_onnx")


class _OnnxEncoderWrapper(nn.Module):
    def __init__(self, encoder: BaseVisualEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(images)
        return out.grid_features, out.global_feature


def _cosine_sim_flat(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float64).reshape(-1)
    fb = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom < 1e-12:
        return 1.0 if np.allclose(fa, fb) else 0.0
    return float(np.dot(fa, fb) / denom)


def _benchmark_callable(fn: Any, warmup: int, runs: int) -> dict[str, float]:
    for _ in range(max(1, warmup)):
        fn()
    times_ms: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "throughput_img_s": round(1000.0 / max(1e-6, mean_ms), 2),
    }


def _load_encoder_from_checkpoint(ckpt_dir: Path) -> tuple[BaseVisualEncoder, str, int]:
    meta = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    enc_cfg = dict(meta["model"]["encoder"])
    enc_arch_meta = meta.get("encoder_arch_meta") or {}
    for k, v in enc_arch_meta.items():
        if k in {"backbone", "use_tiny_offline", "vision_config_dict", "d_model"}:
            enc_cfg[k] = v
    enc_cfg["pretrained"] = False
    enc_cfg["dropout"] = 0.0
    img_size = int(meta.get("data", {}).get("image_size", 224))
    encoder = build_encoder(enc_cfg, image_size=img_size)
    state = load_file(str(ckpt_dir / "best.safetensors"))
    enc_state = {
        k[len("encoder.") :]: v
        for k, v in state.items()
        if k.startswith("encoder.")
    }
    encoder.load_state_dict(enc_state, strict=True)
    encoder.eval()
    backbone_label = str(enc_cfg.get("backbone", ckpt_dir.name))
    return encoder, backbone_label, img_size


def _quantize_int8_robust(
    fp32_path: Path,
    int8_path: Path,
    dummy_np: np.ndarray,
    pt_grid_np: np.ndarray,
    pt_glob_np: np.ndarray,
) -> tuple[bool, str, list[str], Any]:
    """Run ONNX shape-inference pre-processing + per-channel INT8 dynamic quantization.

    Prefers per-channel MatMul+Gemm quantization (optimal accuracy & speed on x86 ORT CPU
    for ViT/SigLIP and ConvNeXt MLP blocks, avoiding sensitive input Conv stem distortion
    and slow dynamic ConvInteger on depthwise convs), falling back to Conv+MatMul+Gemm
    for pure-Conv CNNs (e.g. ResNet) where MatMul/Gemm account for <20% of weights.
    """
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    prep_path = int8_path.with_name(f"{fp32_path.stem}_prep.onnx")
    source_for_quant = fp32_path
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        quant_pre_process(
            input_model_path=str(fp32_path),
            output_model_path=str(prep_path),
            skip_symbolic_shape=False,
        )
        if prep_path.exists():
            source_for_quant = prep_path
    except Exception as exc:
        logger.info("quant_pre_process fallback to raw FP32 ONNX: %s", exc)

    fp32_bytes = fp32_path.stat().st_size
    strategies: list[tuple[list[str], QuantType, bool, str]] = [
        (["MatMul", "Gemm"], QuantType.QUInt8, True, "dynamic_quint8_perchannel_matmul_gemm"),
        (["MatMul", "Gemm"], QuantType.QInt8, True, "dynamic_qint8_perchannel_matmul_gemm"),
        (["MatMul", "Gemm", "Conv"], QuantType.QUInt8, True, "dynamic_quint8_perchannel_all"),
        (["MatMul", "Gemm", "Conv"], QuantType.QUInt8, False, "dynamic_quint8_all"),
    ]
    last_err = ""
    best_fallback: tuple[tuple[int, float, float], str, list[str], Path] | None = None
    try:
        for op_types, qtype, per_ch, label in strategies:
            cand_path = int8_path.with_name(f"{int8_path.stem}_{label}.onnx")
            try:
                if cand_path.exists():
                    cand_path.unlink()
                quantize_dynamic(
                    model_input=str(source_for_quant),
                    model_output=str(cand_path),
                    op_types_to_quantize=op_types,
                    weight_type=qtype,
                    per_channel=per_ch,
                )
                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(str(cand_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
                q_grid, q_glob = sess.run(None, {"images": dummy_np})
                cos_g = _cosine_sim_flat(pt_grid_np, q_grid)
                cos_gl = _cosine_sim_flat(pt_glob_np, q_glob)
                size_ratio = fp32_bytes / max(1, cand_path.stat().st_size)
                logger.info(
                    "INT8 candidate '%s': ratio=%.2fx | cos_grid=%.5f | cos_glob=%.5f",
                    label,
                    size_ratio,
                    cos_g,
                    cos_gl,
                )
                # Accept immediately when compression is meaningful (>=1.3x) AND feature parity is high (>=0.95)
                if size_ratio >= 1.3 and cos_g >= 0.95 and cos_gl >= 0.95:
                    if best_fallback is not None:
                        best_fallback[3].unlink(missing_ok=True)
                    if int8_path.exists():
                        int8_path.unlink()
                    cand_path.replace(int8_path)
                    sess_final = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
                    return True, label, op_types, sess_final

                # Rank fallback candidates by meaningful compression first, then highest worst-branch cosine
                cand_score = (1 if size_ratio >= 1.3 else 0, min(cos_g, cos_gl), cos_g + cos_gl)
                if best_fallback is None or cand_score > best_fallback[0]:
                    if best_fallback is not None:
                        best_fallback[3].unlink(missing_ok=True)
                    best_fallback = (cand_score, label, op_types, cand_path)
                else:
                    cand_path.unlink(missing_ok=True)
            except Exception as exc:
                last_err = f"{label}: {exc}"
                logger.info("INT8 quantization strategy '%s' unavailable: %s", label, exc)
                cand_path.unlink(missing_ok=True)

        if best_fallback is not None:
            _, label, op_types, cand_path = best_fallback
            if int8_path.exists():
                int8_path.unlink()
            cand_path.replace(int8_path)
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_final = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
            return True, label, op_types, sess_final
    finally:
        if prep_path.exists():
            prep_path.unlink(missing_ok=True)
        for p_left in int8_path.parent.glob(f"{int8_path.stem}_*.onnx"):
            p_left.unlink(missing_ok=True)
    return False, last_err, [], None


def write_onnx_benchmark_markdown(report: dict[str, Any], output_path: Path) -> Path:
    """Format ONNX FP32 vs INT8 benchmark results into a clean Markdown report."""
    pt_b = report["benchmark"]["pytorch_fp32"]
    ort_f = report["benchmark"]["onnx_fp32"]
    ort_i = report["benchmark"].get("onnx_int8")
    lines = [
        "# Visual Encoder ONNX FP32 & INT8 CPU Benchmark",
        "",
        f"- **Encoder Backbone:** `{report['backbone']}` (`encoder_type={report['encoder_type']}`)",
        f"- **Input Shape:** `(1, 3, {report['image_size']}, {report['image_size']})` | **Warmup / Runs:** `{report['warmup_runs']} / {report['benchmark_runs']}`",
        f"- **Checkpoint Source:** `{report.get('checkpoint') or 'standalone'}`",
        "",
        "| Runtime | Precision | Size (MB) | Mean (ms) | P50 (ms) | P95 (ms) | Throughput (img/s) | Speedup vs PyTorch | Grid Cosine | Global Cosine | Max Diff |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| PyTorch CPU | FP32 | — | {pt_b['mean_ms']:.2f} | {pt_b['p50_ms']:.2f} | {pt_b['p95_ms']:.2f} | {pt_b['throughput_img_s']:.2f} | 1.00× | 1.0000 | 1.0000 | 0.00e+00 |",
        f"| ONNX Runtime CPU | FP32 | {report['fp32_size_mb']:.2f} | {ort_f['mean_ms']:.2f} | {ort_f['p50_ms']:.2f} | {ort_f['p95_ms']:.2f} | {ort_f['throughput_img_s']:.2f} | {report['speedup_fp32_vs_pytorch']:.2f}× | {report['fp32_cosine_grid']:.6f} | {report['fp32_cosine_glob']:.6f} | {max(report['max_diff_grid'], report['max_diff_glob']):.2e} |",
    ]
    if ort_i is not None and report.get("int8_size_mb") is not None:
        q_status = str(report.get("int8_quality_status") or "unknown")
        lines.append(
            f"| ONNX Runtime CPU | INT8 (`{report.get('int8_strategy')}`) | {report['int8_size_mb']:.2f} ({report['size_reduction_ratio']:.2f}× smaller) | "
            f"{ort_i['mean_ms']:.2f} | {ort_i['p50_ms']:.2f} | {ort_i['p95_ms']:.2f} | {ort_i['throughput_img_s']:.2f} | "
            f"**{report['speedup_int8_vs_pytorch']:.2f}×** ({report['speedup_int8_vs_fp32']:.2f}× vs ORT-FP32) | "
            f"{report['int8_cosine_grid']:.6f} | {report['int8_cosine_glob']:.6f} | {max(report['int8_max_diff_grid'], report['int8_max_diff_glob']):.2e} |"
        )
        lines.append("")
        if q_status == "pass_high_fidelity":
            lines.append(
                f"> **INT8 Quality Status:** `{q_status}` (both Grid & Global cosine ≥ 0.95 — safe for CPU production deployment)."
            )
        else:
            lines.append(
                f"> **INT8 Quality Status:** `{q_status}` (Grid/Global cosine < 0.95 due to dynamic activation outliers — "
                f"use lossless **ONNX Runtime FP32** `{report['speedup_fp32_vs_pytorch']:.2f}×` for production CPU serving unless SmoothQuant/QAT is applied)."
            )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ViCaption visual encoder to ONNX + INT8 and benchmark.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional trained checkpoint directory (loads real weights).")
    parser.add_argument("--encoder_type", type=str, default="timm_cnn", choices=["timm_cnn", "siglip_clip"])
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="reports/demo_onnx")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--skip_int8", action="store_true")
    parser.add_argument("--warmup_runs", type=int, default=3)
    parser.add_argument("--benchmark_runs", type=int, default=10)
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.checkpoint:
        ckpt_dir = Path(args.checkpoint)
        enc, backbone_name, image_size = _load_encoder_from_checkpoint(ckpt_dir)
        enc_type = enc.export_arch_meta().get("type", args.encoder_type)
    else:
        backbone_name = args.backbone
        image_size = int(args.image_size)
        enc_type = args.encoder_type
        if enc_type == "siglip_clip":
            enc = build_encoder(
                {
                    "type": "siglip_clip",
                    "backbone": backbone_name,
                    "pretrained": not args.no_pretrained,
                    "d_model": args.d_model,
                    "dropout": 0.0,
                    "use_tiny_offline": bool(args.no_pretrained),
                },
                image_size=image_size,
            ).eval()
        else:
            enc = TimmCNNEncoder(
                backbone_name=backbone_name,
                pretrained=not args.no_pretrained,
                d_model=args.d_model,
                dropout=0.0,
            ).eval()

    wrapper = _OnnxEncoderWrapper(enc).eval()
    torch.manual_seed(42)
    dummy = torch.randn(1, 3, image_size, image_size)
    dummy_np = dummy.numpy()

    onnx_path = out_dir / "encoder.onnx"
    with torch.no_grad():
        pt_grid, pt_glob = wrapper(dummy)
    pt_grid_np = pt_grid.numpy()
    pt_glob_np = pt_glob.numpy()

    # Legacy TorchScript ONNX export guarantees single-file graph & broad onnxruntime INT8 support
    export_kwargs: dict[str, Any] = {
        "input_names": ["images"],
        "output_names": ["grid_features", "global_feature"],
        "opset_version": int(args.opset),
        "dynamic_axes": {
            "images": {0: "batch_size"},
            "grid_features": {0: "batch_size"},
            "global_feature": {0: "batch_size"},
        },
    }
    try:
        torch.onnx.export(wrapper, (dummy,), str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy,), str(onnx_path), **export_kwargs)

    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp32 = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_grid, ort_glob = sess_fp32.run(None, {"images": dummy_np})
    max_diff_grid = float(np.abs(pt_grid_np - ort_grid).max())
    max_diff_glob = float(np.abs(pt_glob_np - ort_glob).max())
    fp32_cos_grid = _cosine_sim_flat(pt_grid_np, ort_grid)
    fp32_cos_glob = _cosine_sim_flat(pt_glob_np, ort_glob)
    logger.info(
        "ONNX FP32 export OK: %s | max_diff_grid=%.2e | max_diff_glob=%.2e | cos_grid=%.6f",
        onnx_path,
        max_diff_grid,
        max_diff_glob,
        fp32_cos_grid,
    )
    if max_diff_grid > 1e-2 or max_diff_glob > 1e-2:
        raise RuntimeError(f"ONNX parity check failed: grid={max_diff_grid}, glob={max_diff_glob}")

    # Benchmark PyTorch CPU FP32 vs ONNX Runtime CPU FP32
    def _run_pt():
        with torch.no_grad():
            return wrapper(dummy)

    def _run_ort_fp32():
        return sess_fp32.run(None, {"images": dummy_np})

    pt_bench = _benchmark_callable(_run_pt, warmup=args.warmup_runs, runs=args.benchmark_runs)
    ort_fp32_bench = _benchmark_callable(_run_ort_fp32, warmup=args.warmup_runs, runs=args.benchmark_runs)

    fp32_size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 3)
    int8_path_str: str | None = None
    int8_size_mb: float | None = None
    int8_strategy: str | None = None
    int8_ops: list[str] = []
    int8_bench: dict[str, float] | None = None
    int8_cos_grid: float | None = None
    int8_cos_glob: float | None = None
    int8_max_diff_grid: float | None = None
    int8_max_diff_glob: float | None = None

    if not args.skip_int8:
        int8_path = out_dir / "encoder_int8.onnx"
        ok, strat, ops, sess_int8 = _quantize_int8_robust(onnx_path, int8_path, dummy_np, pt_grid_np, pt_glob_np)
        if ok and sess_int8 is not None:
            int8_path_str = str(int8_path)
            int8_size_mb = round(int8_path.stat().st_size / (1024 * 1024), 3)
            int8_strategy = strat
            int8_ops = ops
            q_grid, q_glob = sess_int8.run(None, {"images": dummy_np})
            int8_max_diff_grid = float(np.abs(pt_grid_np - q_grid).max())
            int8_max_diff_glob = float(np.abs(pt_glob_np - q_glob).max())
            int8_cos_grid = round(_cosine_sim_flat(pt_grid_np, q_grid), 6)
            int8_cos_glob = round(_cosine_sim_flat(pt_glob_np, q_glob), 6)
            int8_bench = _benchmark_callable(
                lambda: sess_int8.run(None, {"images": dummy_np}),
                warmup=args.warmup_runs,
                runs=args.benchmark_runs,
            )
            logger.info(
                "ONNX INT8 OK (%s): %.2f MB -> %.2f MB | PT %.2fms -> INT8 %.2fms | cos_grid=%.5f",
                strat,
                fp32_size_mb,
                int8_size_mb,
                pt_bench["mean_ms"],
                int8_bench["mean_ms"],
                int8_cos_grid,
            )
        else:
            logger.warning("INT8 dynamic quantization failed across all strategies: %s", strat)

    speedup_fp32_vs_pt = round(pt_bench["mean_ms"] / max(1e-6, ort_fp32_bench["mean_ms"]), 3)
    speedup_int8_vs_pt = (
        round(pt_bench["mean_ms"] / max(1e-6, int8_bench["mean_ms"]), 3)
        if int8_bench is not None
        else None
    )
    speedup_int8_vs_fp32 = (
        round(ort_fp32_bench["mean_ms"] / max(1e-6, int8_bench["mean_ms"]), 3)
        if int8_bench is not None
        else None
    )
    size_reduction = (
        round(fp32_size_mb / max(1e-6, int8_size_mb), 3)
        if int8_size_mb is not None
        else None
    )

    int8_quality_status: str | None = None
    if int8_cos_grid is not None and int8_cos_glob is not None:
        int8_quality_status = (
            "pass_high_fidelity"
            if (int8_cos_grid >= 0.95 and int8_cos_glob >= 0.95)
            else "degraded_outlier_sensitive"
        )

    report: dict[str, Any] = {
        "backbone": backbone_name,
        "encoder_type": enc_type,
        "checkpoint": args.checkpoint,
        "image_size": image_size,
        "warmup_runs": int(args.warmup_runs),
        "benchmark_runs": int(args.benchmark_runs),
        "fp32_onnx": str(onnx_path),
        "fp32_size_mb": fp32_size_mb,
        "int8_onnx": int8_path_str,
        "int8_size_mb": int8_size_mb,
        "int8_strategy": int8_strategy,
        "int8_op_types": int8_ops,
        "int8_quality_status": int8_quality_status,
        "size_reduction_ratio": size_reduction,
        "max_diff_grid": max_diff_grid,
        "max_diff_glob": max_diff_glob,
        "fp32_cosine_grid": round(fp32_cos_grid, 6),
        "fp32_cosine_glob": round(fp32_cos_glob, 6),
        "int8_max_diff_grid": int8_max_diff_grid,
        "int8_max_diff_glob": int8_max_diff_glob,
        "int8_cosine_grid": int8_cos_grid,
        "int8_cosine_glob": int8_cos_glob,
        "speedup_fp32_vs_pytorch": speedup_fp32_vs_pt,
        "speedup_int8_vs_pytorch": speedup_int8_vs_pt,
        "speedup_int8_vs_fp32": speedup_int8_vs_fp32,
        "benchmark": {
            "pytorch_fp32": pt_bench,
            "onnx_fp32": ort_fp32_bench,
            "onnx_int8": int8_bench,
        },
    }
    with (out_dir / "onnx_export_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_onnx_benchmark_markdown(report, out_dir / "onnx_benchmark.md")


if __name__ == "__main__":
    main()
