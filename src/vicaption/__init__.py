"""ViCaption-Pro v2.0: Vietnamese Image Captioning & Hybrid Cross-Modal Retrieval."""

from __future__ import annotations

import os
import sys

# Avoid Windows MKL/PyTorch/ONNXRuntime duplicate OpenMP runtime hard-abort (OMP Error #15)
if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "2.0.0"

__all__ = ["__version__"]
