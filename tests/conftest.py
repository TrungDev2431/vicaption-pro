"""Shared pytest fixtures generating synthetic RGB images and Vietnamese captions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def sample_vietnamese_captions() -> list[str]:
    return [
        "một cầu thủ đang chơi bóng đá trên sân cỏ xanh",
        "người đàn ông đang chạy bộ trên bãi biển vào buổi sáng",
        "một chú chó màu trắng đang chạy trên bãi biển đầy nắng",
        "một người phụ nữ mặc áo dài màu đỏ đang đi trên đường phố",
        "hai đứa trẻ đang đạp xe đạp trong công viên cây xanh",
        "nhiều phương tiện giao thông đang di chuyển trên đường phố",
        "một con mèo màu đen đang ngồi trên bàn ăn trong phòng khách",
        "bầu trời màu xanh với những đám mây trắng trên mặt biển",
    ]


@pytest.fixture
def synthetic_rgb_image_bytes() -> bytes:
    import io

    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:, :, 0] = 60
    arr[:, :, 1] = 140
    arr[:, :, 2] = 200
    arr[32:96, 32:96, :] = [230, 120, 40]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def synthetic_image_file(tmp_path: Path, synthetic_rgb_image_bytes: bytes) -> Path:
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(synthetic_rgb_image_bytes)
    return img_path
