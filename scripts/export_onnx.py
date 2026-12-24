"""CLI to export Visual Encoder to ONNX, verify parity via ONNX Runtime, and quantize INT8."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from vicaption.models.encoders import TimmCNNEncoder
from vicaption.utils.logging_utils import get_logger

logger = get_logger("export_onnx")


class _OnnxEncoderWrapper(nn.Module):
    def __init__(self, encoder: TimmCNNEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(images)
        return out.grid_features, out.global_feature


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ViCaption visual encoder to ONNX + INT8.")
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="reports/demo_onnx")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--skip_int8", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    enc = TimmCNNEncoder(
        backbone_name=args.backbone,
        pretrained=not args.no_pretrained,
        d_model=args.d_model,
        dropout=0.0,
    ).eval()
    wrapper = _OnnxEncoderWrapper(enc).eval()
    dummy = torch.randn(1, 3, args.image_size, args.image_size)

    onnx_path = out_dir / "encoder.onnx"
    with torch.no_grad():
        pt_grid, pt_glob = wrapper(dummy)

    # Use legacy dynamo=False export for broad onnxruntime/quantization compatibility across PyTorch 2.x
    export_kwargs: dict = {
        "input_names": ["images"],
        "output_names": ["grid_features", "global_feature"],
        "opset_version": 17,
        "dynamic_axes": {"images": {0: "batch_size"}, "grid_features": {0: "batch_size"}, "global_feature": {0: "batch_size"}},
    }
    try:
        torch.onnx.export(wrapper, (dummy,), str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy,), str(onnx_path), **export_kwargs)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_grid, ort_glob = sess.run(None, {"images": dummy.numpy()})
    max_diff_grid = float(np.abs(pt_grid.numpy() - ort_grid).max())
    max_diff_glob = float(np.abs(pt_glob.numpy() - ort_glob).max())
    logger.info(
        "ONNX export OK: %s | max_diff_grid=%.2e | max_diff_glob=%.2e",
        onnx_path,
        max_diff_grid,
        max_diff_glob,
    )
    if max_diff_grid > 1e-3 or max_diff_glob > 1e-3:
        raise RuntimeError(f"ONNX parity check failed: grid={max_diff_grid}, glob={max_diff_glob}")

    int8_path_str: str | None = None
    int8_size_mb: float | None = None
    if not args.skip_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = out_dir / "encoder_int8.onnx"
        try:
            quantize_dynamic(
                model_input=str(onnx_path),
                model_output=str(int8_path),
                weight_type=QuantType.QInt8,
            )
            int8_path_str = str(int8_path)
            int8_size_mb = round(int8_path.stat().st_size / (1024 * 1024), 3)
            logger.info("INT8 quantized model saved: %s (%.3f MB)", int8_path, int8_size_mb)
        except Exception as exc:
            logger.warning("INT8 dynamic quantization skipped due to: %s", exc)

    report = {
        "backbone": args.backbone,
        "image_size": args.image_size,
        "fp32_onnx": str(onnx_path),
        "fp32_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "int8_onnx": int8_path_str,
        "int8_size_mb": int8_size_mb,
        "max_diff_grid": max_diff_grid,
        "max_diff_glob": max_diff_glob,
    }
    with (out_dir / "onnx_export_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
