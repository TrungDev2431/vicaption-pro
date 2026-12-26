"""Data adapters for UIT-ViIC, KTVIC, MS-COCO-Vi, and synthetic demo generation."""

from __future__ import annotations

import io
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from vicaption.contracts.types import CanonicalSample
from vicaption.utils.text_vn import (
    is_valid_caption,
    normalize_vietnamese_text,
    segment_vietnamese_words,
)

HF_DATASET_PRESETS: dict[str, dict[str, str]] = {
    "uit_viic": {
        "repo_id": "ai-enthusiasm-community/UIT-ViIC",
        "domain": "sports",
    },
    "ktvic": {
        "repo_id": "ai-enthusiasm-community/KTVIC",
        "domain": "general",
    },
}

HF_COMBINED_PRESETS: dict[str, list[str]] = {
    "uit_viic_ktvic": ["uit_viic", "ktvic"],
}

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]+")

# 8 distinct visual scene archetypes for offline synthetic demo & unit testing
_SYNTHETIC_SCENES: list[dict[str, Any]] = [
    {
        "domain": "sports",
        "bg": (38, 128, 56),
        "fg": (245, 245, 245),
        "accent": (220, 48, 48),
        "shape": "circle",
        "captions": [
            "một cầu thủ đang chơi bóng đá trên sân cỏ xanh",
            "người đàn ông đá bóng trên sân vận động rộng lớn",
            "cầu thủ mặc áo màu đỏ đang chạy theo quả bóng đá",
            "một trận đấu bóng đá diễn ra trên sân cỏ tươi mát",
            "vận động viên đang tập luyện bóng đá ở giữa sân",
        ],
    },
    {
        "domain": "beach",
        "bg": (45, 165, 230),
        "fg": (238, 214, 148),
        "accent": (255, 255, 255),
        "shape": "wave",
        "captions": [
            "một chú chó màu trắng đang chạy trên bãi biển đầy nắng",
            "bầu trời màu xanh với những đám mây trắng trên mặt biển",
            "con chó đang chơi đùa trên bãi biển cát vàng",
            "cảnh đẹp hoàng hôn bên bãi biển với mặt nước xanh",
            "một gia đình đang đi dạo trên bãi biển vào buổi sáng",
        ],
    },
    {
        "domain": "street",
        "bg": (90, 95, 105),
        "fg": (240, 195, 45),
        "accent": (215, 65, 65),
        "shape": "rect",
        "captions": [
            "nhiều phương tiện giao thông đang di chuyển trên đường phố",
            "một người phụ nữ mặc áo dài màu đỏ đang đi trên đường phố",
            "xe máy và ô tô đang dừng trước đèn giao thông",
            "khung cảnh đường phố thành phố nhộn nhịp vào ban ngày",
            "người đi bộ đang băng qua vỉa hè cạnh tòa nhà cao tầng",
        ],
    },
    {
        "domain": "park",
        "bg": (64, 152, 74),
        "fg": (235, 115, 52),
        "accent": (65, 180, 235),
        "shape": "triangle",
        "captions": [
            "hai đứa trẻ đang đạp xe đạp trong công viên cây xanh",
            "một nhóm học sinh đang chơi đùa dưới hàng cây xanh",
            "chiếc xe đạp màu cam đang dựng bên cạnh công viên",
            "trẻ em đang chạy bộ vui vẻ trong công viên mát mẻ",
            "bạn bè đang chụp ảnh dưới bầu trời màu xanh trong công viên",
        ],
    },
    {
        "domain": "indoor",
        "bg": (195, 165, 130),
        "fg": (45, 45, 50),
        "accent": (210, 95, 60),
        "shape": "ellipse",
        "captions": [
            "một con mèo màu đen đang ngồi trên bàn ăn trong phòng khách",
            "chú mèo nằm nghỉ ngơi gần cốc cà phê trên bàn ăn",
            "căn phòng khách gọn gàng có bàn ăn bằng gỗ màu nâu",
            "con mèo nhỏ đang nhìn ra ngoài cửa sổ phòng khách",
            "một chiếc máy tính và sách vở đặt trên bàn ăn",
        ],
    },
    {
        "domain": "food",
        "bg": (225, 190, 155),
        "fg": (235, 230, 215),
        "accent": (185, 60, 40),
        "shape": "bowl",
        "captions": [
            "một bát phở nóng hổi đặt cạnh bánh mì trên bàn ăn",
            "đĩa thức ăn đầy màu sắc được bày trong nhà hàng",
            "nhân viên nhà hàng đang phục vụ đồ ăn và thức uống",
            "một cốc cà phê đặt bên cạnh đĩa bánh mì buổi sáng",
            "hai người bạn đang ăn trưa trong nhà hàng ấm cúng",
        ],
    },
    {
        "domain": "ecommerce",
        "bg": (240, 242, 246),
        "fg": (40, 95, 175),
        "accent": (245, 165, 35),
        "shape": "jacket",
        "captions": [
            "một chiếc áo khoác màu xanh dương treo trên nền trắng",
            "sản phẩm áo khoác thời trang kết hợp giày thể thao màu trắng",
            "chiếc áo phông gọn gàng đặt cạnh túi xách màu nâu",
            "bộ quần áo thể thao màu xanh dành cho người chạy bộ",
            "ảnh sản phẩm áo khoác đẹp chụp rõ nét trong cửa hàng",
        ],
    },
    {
        "domain": "mountain",
        "bg": (125, 175, 215),
        "fg": (72, 92, 68),
        "accent": (250, 215, 110),
        "shape": "mountain",
        "captions": [
            "dòng sông xanh uốn lượn dưới chân núi non hùng vĩ",
            "mặt trời bình minh mọc sau ngọn núi màu xanh",
            "cảnh đẹp nông thôn yên bình với cây xanh và dòng sông",
            "những con chim đang bay trên bầu trời giữa núi non",
            "người đàn ông đang chụp ảnh cảnh đẹp bên mặt nước",
        ],
    },
]


def load_coco_style_json(
    annotations_path: str | Path,
    images_root: str | Path,
    dataset_name: str = "uit_viic",
    domain: str = "general",
    default_split: str = "train",
    min_caption_words: int = 3,
) -> list[CanonicalSample]:
    """Load COCO-style annotations JSON (UIT-ViIC, KTVIC, MS-COCO-Vi) into CanonicalSamples."""
    ann_path = Path(annotations_path)
    img_root = Path(images_root)
    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images_by_id: dict[Any, dict[str, Any]] = {}
    for img in data.get("images", []):
        images_by_id[img["id"]] = img

    caps_by_id: dict[Any, list[str]] = defaultdict(list)
    for ann in data.get("annotations", []):
        img_id = ann.get("image_id")
        raw_cap = str(ann.get("caption", "")).strip()
        if raw_cap:
            norm_cap = normalize_vietnamese_text(raw_cap, lowercase=True, keep_punct=True)
            if is_valid_caption(norm_cap, min_words=min_caption_words):
                caps_by_id[img_id].append(norm_cap)

    samples: list[CanonicalSample] = []
    for raw_id, img_meta in images_by_id.items():
        caps = caps_by_id.get(raw_id, [])
        if not caps:
            continue
        file_name = str(img_meta.get("file_name", f"{raw_id}.jpg"))
        rel_path = file_name
        full_candidate = img_root / file_name
        if not full_candidate.exists() and Path(file_name).name != file_name:
            rel_path = Path(file_name).name
        split = str(img_meta.get("split", default_split))
        segs = [segment_vietnamese_words(c) for c in caps]
        samples.append(
            CanonicalSample(
                image_id=f"{dataset_name}_{raw_id}",
                image_path=rel_path,
                split=split,
                captions=caps,
                captions_segmented=segs,
                domain=domain,
                metadata={"dataset": dataset_name, "orig_id": str(raw_id)},
            )
        )
    return samples


def _render_synthetic_scene(
    scene: dict[str, Any],
    rng: random.Random,
    size: int = 160,
) -> Image.Image:
    bg = tuple(max(0, min(255, c + rng.randint(-18, 18))) for c in scene["bg"])
    fg = tuple(max(0, min(255, c + rng.randint(-18, 18))) for c in scene["fg"])
    accent = tuple(max(0, min(255, c + rng.randint(-18, 18))) for c in scene["accent"])

    img = Image.new("RGB", (size, size), color=bg)
    draw = ImageDraw.Draw(img)
    shape = scene["shape"]
    jitter_x = rng.randint(-14, 14)
    jitter_y = rng.randint(-14, 14)

    if shape == "circle":
        draw.rectangle([0, size // 2, size, size], fill=(28, 110, 42))
        cx, cy, r = size // 2 + jitter_x, size // 2 + jitter_y, size // 6
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fg, outline=accent, width=4)
        draw.rectangle([size // 6, size // 3, size // 4, size // 2 + 12], fill=accent)
    elif shape == "wave":
        draw.rectangle([0, size // 2 + 10, size, size], fill=fg)
        draw.ellipse([size - 46 + jitter_x // 2, 16, size - 14 + jitter_x // 2, 48], fill=(255, 225, 95))
        draw.ellipse([18 + jitter_x, 20, 66 + jitter_x, 42], fill=accent)
    elif shape == "rect":
        draw.rectangle([0, size * 2 // 3, size, size], fill=(55, 55, 60))
        draw.rectangle([28 + jitter_x, 54 + jitter_y, 110 + jitter_x, 112 + jitter_y], fill=fg)
        draw.rectangle([120, 32, 142, 110], fill=accent)
    elif shape == "triangle":
        draw.polygon([(size // 2 + jitter_x, 26), (26, size - 32), (size - 26, size - 32)], fill=fg)
        draw.ellipse([36, 98, 66, 128], fill=accent)
        draw.ellipse([94, 98, 124, 128], fill=accent)
    elif shape == "ellipse":
        draw.rectangle([16, size // 2 + 12, size - 16, size - 18], fill=(128, 86, 52))
        draw.ellipse([48 + jitter_x, 42 + jitter_y, 112 + jitter_x, 102 + jitter_y], fill=fg)
        draw.ellipse([60 + jitter_x, 60 + jitter_y, 72 + jitter_x, 72 + jitter_y], fill=accent)
    elif shape == "bowl":
        draw.ellipse([28 + jitter_x, 56 + jitter_y, 132 + jitter_x, 132 + jitter_y], fill=fg)
        draw.ellipse([40 + jitter_x, 66 + jitter_y, 120 + jitter_x, 108 + jitter_y], fill=accent)
    elif shape == "jacket":
        draw.rectangle([42 + jitter_x, 34 + jitter_y, 118 + jitter_x, 126 + jitter_y], fill=fg)
        draw.rectangle([22 + jitter_x, 42 + jitter_y, 44 + jitter_x, 96 + jitter_y], fill=fg)
        draw.rectangle([116 + jitter_x, 42 + jitter_y, 138 + jitter_x, 96 + jitter_y], fill=fg)
        draw.rectangle([72 + jitter_x, 34 + jitter_y, 88 + jitter_x, 126 + jitter_y], fill=accent)
    else:
        draw.polygon([(0, size), (size // 3 + jitter_x, 48), (size * 2 // 3, size)], fill=fg)
        draw.polygon([(size // 3, size), (size * 3 // 4 + jitter_x, 58), (size, size)], fill=(58, 78, 56))
        draw.ellipse([18, 16 + jitter_y // 2, 56, 54 + jitter_y // 2], fill=accent)

    # Subtle deterministic texture noise so every generated image has unique pHash
    arr = np.asarray(img, dtype=np.int16)
    np_rng = np.random.default_rng(rng.randint(0, 10**6))
    noise = np_rng.integers(-6, 7, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def generate_synthetic_demo_dataset(
    output_dir: str | Path,
    num_images: int = 64,
    image_size: int = 160,
    seed: int = 42,
) -> list[CanonicalSample]:
    """Generate a self-contained Vietnamese captioning demo dataset locally (zero network)."""
    out_dir = Path(output_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    samples: list[CanonicalSample] = []
    for idx in range(num_images):
        scene = _SYNTHETIC_SCENES[idx % len(_SYNTHETIC_SCENES)]
        file_name = f"demo_{idx:04d}_{scene['domain']}.png"
        img = _render_synthetic_scene(scene, rng, size=image_size)
        img.save(img_dir / file_name, format="PNG")

        captions = [normalize_vietnamese_text(c, lowercase=True, keep_punct=True) for c in scene["captions"]]
        # Rotate caption order deterministically per image for diversity
        offset = idx % len(captions)
        captions = captions[offset:] + captions[:offset]
        segs = [segment_vietnamese_words(c) for c in captions]

        samples.append(
            CanonicalSample(
                image_id=f"demo_{idx:04d}",
                image_path=f"images/{file_name}",
                split="train",
                captions=captions,
                captions_segmented=segs,
                domain=str(scene["domain"]),
                metadata={"synthetic": True, "scene_idx": idx % len(_SYNTHETIC_SCENES)},
            )
        )
    return samples


def _extract_captions_from_hf_row(
    row: dict[str, Any],
    min_caption_words: int = 3,
) -> tuple[list[str], list[str] | None]:
    """Extract Vietnamese captions (and optional pre-segmented captions) from a HF row."""
    raw_caps: list[str] = []
    for key in ("caption_vi", "captions", "caption", "text"):
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, list):
            raw_caps = [str(x).strip() for x in val if str(x).strip()]
        elif isinstance(val, str) and val.strip():
            raw_caps = [val.strip()]
        if raw_caps:
            break

    if not raw_caps and row.get("conversations") is not None:
        conv = row["conversations"]
        if isinstance(conv, str):
            try:
                conv = json.loads(conv)
            except json.JSONDecodeError:
                conv = []
        if isinstance(conv, list):
            for turn in conv:
                if not isinstance(turn, dict):
                    continue
                role = str(turn.get("from", turn.get("role", ""))).lower()
                if role in {"gpt", "assistant", "bot"}:
                    msg = str(turn.get("value", turn.get("content", ""))).strip()
                    if msg:
                        raw_caps.append(msg)

    raw_segs: list[str] | None = None
    seg_val = row.get("segment_caption_vi")
    if isinstance(seg_val, list):
        segs = [normalize_vietnamese_text(str(x), lowercase=True, keep_punct=True) for x in seg_val]
        if len(segs) == len(raw_caps) and all(segs):
            raw_segs = segs

    norm_caps: list[str] = []
    filtered_segs: list[str] = []
    for i, c in enumerate(raw_caps):
        norm = normalize_vietnamese_text(c, lowercase=True, keep_punct=True)
        if norm and is_valid_caption(norm, min_words=min_caption_words):
            norm_caps.append(norm)
            if raw_segs is not None:
                filtered_segs.append(raw_segs[i])

    final_segs = filtered_segs if (raw_segs is not None and len(filtered_segs) == len(norm_caps)) else None
    return norm_caps, final_segs


def _coerce_hf_image(raw_img: Any) -> Image.Image | None:
    if raw_img is None:
        return None
    if isinstance(raw_img, Image.Image):
        return raw_img.convert("RGB")
    if isinstance(raw_img, dict):
        if raw_img.get("bytes") is not None:
            with Image.open(io.BytesIO(raw_img["bytes"])) as im:
                return im.convert("RGB").copy()
        if raw_img.get("path"):
            p = Path(str(raw_img["path"]))
            if p.exists():
                with Image.open(p) as im:
                    return im.convert("RGB").copy()
    return None


def parse_hf_rows_to_canonical(
    rows: Iterable[dict[str, Any]],
    output_dir: str | Path,
    dataset_name: str = "uit_viic",
    domain: str = "general",
    split_name: str = "train",
    max_samples: int | None = None,
) -> list[CanonicalSample]:
    """Convert Hugging Face dataset rows into CanonicalSamples and save embedded images."""
    out_dir = Path(output_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, CanonicalSample] = {}
    for idx, row in enumerate(rows):
        caps, pre_segs = _extract_captions_from_hf_row(row)
        if not caps:
            continue

        raw_id = row.get("image_uid", row.get("image_id", row.get("id", f"{split_name}_{idx:06d}")))
        raw_id_str = str(raw_id)
        safe_ds = _SAFE_ID_RE.sub("_", dataset_name).strip("_") or "dataset"
        safe_id = _SAFE_ID_RE.sub("_", raw_id_str).strip("_") or f"{idx:06d}"
        safe_split = _SAFE_ID_RE.sub("_", split_name).strip("_") or "split"
        canonical_id = f"{safe_ds}_{safe_split}_{safe_id}"

        if canonical_id not in grouped and max_samples is not None and len(grouped) >= max_samples:
            break

        if canonical_id not in grouped:
            pil_img = _coerce_hf_image(row.get("image"))
            if pil_img is None:
                continue
            rel_path = f"images/{safe_ds}_{safe_split}_{safe_id}.jpg"
            img_path = out_dir / rel_path
            if not img_path.exists():
                pil_img.save(img_path, format="JPEG", quality=92)
            segs = pre_segs if pre_segs is not None else [segment_vietnamese_words(c) for c in caps]
            grouped[canonical_id] = CanonicalSample(
                image_id=canonical_id,
                image_path=rel_path,
                split=split_name,
                captions=list(caps),
                captions_segmented=list(segs),
                domain=domain,
                metadata={
                    "dataset": dataset_name,
                    "orig_id": raw_id_str,
                    "source_split": split_name,
                },
            )
        else:
            existing = grouped[canonical_id]
            segs = pre_segs if pre_segs is not None else [segment_vietnamese_words(c) for c in caps]
            for cap, seg in zip(caps, segs, strict=True):
                if cap not in existing.captions:
                    existing.captions.append(cap)
                    existing.captions_segmented.append(seg)

    return list(grouped.values())


def load_huggingface_caption_dataset(
    repo_id: str,
    output_dir: str | Path,
    dataset_name: str = "uit_viic",
    domain: str = "general",
    max_samples: int | None = None,
) -> list[CanonicalSample]:
    """Download or stream a Vietnamese image captioning dataset from Hugging Face Hub."""
    from datasets import get_dataset_split_names, load_dataset

    all_samples: list[CanonicalSample] = []
    if max_samples is not None:
        try:
            split_names = list(get_dataset_split_names(repo_id))
        except Exception:
            split_names = ["train"]
        if not split_names:
            split_names = ["train"]
        remaining = max_samples
        for i, sp in enumerate(split_names):
            if remaining <= 0:
                break
            splits_left = len(split_names) - i
            take = max(1, (remaining + splits_left - 1) // splits_left)
            ds_stream = load_dataset(repo_id, split=sp, streaming=True)
            chunk = parse_hf_rows_to_canonical(
                rows=ds_stream,
                output_dir=output_dir,
                dataset_name=dataset_name,
                domain=domain,
                split_name=sp,
                max_samples=take,
            )
            all_samples.extend(chunk)
            remaining -= len(chunk)
        return all_samples

    ds_dict = load_dataset(repo_id)
    if hasattr(ds_dict, "items"):
        for sp_name, sp_ds in ds_dict.items():
            all_samples.extend(
                parse_hf_rows_to_canonical(
                    rows=sp_ds,
                    output_dir=output_dir,
                    dataset_name=dataset_name,
                    domain=domain,
                    split_name=str(sp_name),
                )
            )
    else:
        all_samples.extend(
            parse_hf_rows_to_canonical(
                rows=ds_dict,
                output_dir=output_dir,
                dataset_name=dataset_name,
                domain=domain,
                split_name="train",
            )
        )
    return all_samples


def load_combined_hf_presets(
    preset_names: list[str],
    output_dir: str | Path,
    max_samples: int | None = None,
) -> list[CanonicalSample]:
    """Load and merge multiple public HF Vietnamese datasets cleanly into one canonical directory."""
    combined: list[CanonicalSample] = []
    remaining = max_samples
    for idx, pname in enumerate(preset_names):
        cfg = HF_DATASET_PRESETS[pname]
        take: int | None = None
        if remaining is not None:
            left = len(preset_names) - idx
            take = max(1, (remaining + left - 1) // left)
        chunk = load_huggingface_caption_dataset(
            repo_id=cfg["repo_id"],
            output_dir=output_dir,
            dataset_name=pname,
            domain=cfg["domain"],
            max_samples=take,
        )
        combined.extend(chunk)
        if remaining is not None:
            remaining = max(0, remaining - len(chunk))
            if remaining == 0:
                break
    return combined


def save_canonical_jsonl(samples: list[CanonicalSample], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def load_canonical_jsonl(path: str | Path) -> list[CanonicalSample]:
    p = Path(path)
    samples: list[CanonicalSample] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(CanonicalSample.from_dict(json.loads(line)))
    return samples


def clean_canonical_dataset(
    data_dir: str | Path,
    *,
    min_words: int = 3,
    rebuild_artifacts: bool = True,
    bpe_vocab_size: int = 8000,
    word_min_freq: int = 1,
) -> dict[str, Any]:
    """Clean Vietnamese tone typos and filter degenerate (<min_words) captions in-place.

    Updates train/val/test JSONL splits and optionally rebuilds tokenizers + CIDEr-D IDF tables
    on the cleaned training split only (zero test leakage).
    """
    root = Path(data_dir)
    report: dict[str, Any] = {
        "data_dir": str(root),
        "min_words": min_words,
        "before_images": 0,
        "after_images": 0,
        "before_captions": 0,
        "after_captions": 0,
        "fixed_captions": 0,
        "fixed_segmented_captions": 0,
        "dropped_garbage_captions": [],
        "dropped_empty_images": [],
        "split_counts": {},
    }

    cleaned_splits: dict[str, list[CanonicalSample]] = {}
    for split in ("train", "val", "test"):
        split_path = root / f"{split}.jsonl"
        if not split_path.exists():
            continue
        samples = load_canonical_jsonl(split_path)
        report["before_images"] += len(samples)
        cleaned_list: list[CanonicalSample] = []

        for s in samples:
            new_caps: list[str] = []
            new_segs: list[str] = []
            orig_segs = s.captions_segmented if len(s.captions_segmented) == len(s.captions) else []
            for idx, cap in enumerate(s.captions):
                report["before_captions"] += 1
                fixed_cap = normalize_vietnamese_text(cap, lowercase=True, keep_punct=True)
                if not is_valid_caption(fixed_cap, min_words=min_words):
                    report["dropped_garbage_captions"].append(
                        {"split": split, "image_id": s.image_id, "caption": cap}
                    )
                    continue
                if fixed_cap != cap:
                    report["fixed_captions"] += 1

                if orig_segs:
                    seg_before = orig_segs[idx]
                    seg_fixed = normalize_vietnamese_text(seg_before, lowercase=True, keep_punct=True)
                    if seg_fixed != seg_before:
                        report["fixed_segmented_captions"] += 1
                else:
                    seg_fixed = segment_vietnamese_words(fixed_cap)

                if fixed_cap not in new_caps:
                    new_caps.append(fixed_cap)
                    new_segs.append(seg_fixed)

            if not new_caps:
                report["dropped_empty_images"].append({"split": split, "image_id": s.image_id})
                continue

            s.captions = new_caps
            s.captions_segmented = new_segs
            cleaned_list.append(s)
            report["after_captions"] += len(new_caps)

        save_canonical_jsonl(cleaned_list, split_path)
        cleaned_splits[split] = cleaned_list
        report["after_images"] += len(cleaned_list)
        report["split_counts"][split] = len(cleaned_list)

    if rebuild_artifacts and cleaned_splits.get("train"):
        from vicaption.data.tokenizer import ViSubwordTokenizer, ViWordTokenizer
        from vicaption.evaluation.cider_fast import FastCiderD

        train_samples = cleaned_splits["train"]
        train_caps = [cap for s in train_samples for cap in s.captions]
        tok_dir = root / "tokenizers"
        tok_dir.mkdir(parents=True, exist_ok=True)

        word_tok = ViWordTokenizer().fit(train_caps, min_freq=word_min_freq)
        word_tok.save(tok_dir / "word_vocab.json")

        bpe_tok = ViSubwordTokenizer.train_bpe(
            train_caps,
            vocab_size=bpe_vocab_size,
            min_freq=2 if len(train_caps) >= 500 else 1,
        )
        bpe_tok.save(tok_dir / "bpe_tokenizer")

        train_refs = [s.captions for s in train_samples]
        FastCiderD(mode="syllable").fit_idf(train_refs).save_idf(root / "cider_idf_syllable.pkl")
        FastCiderD(mode="word").fit_idf(train_refs).save_idf(root / "cider_idf_word.pkl")

        report["word_vocab_size"] = word_tok.vocab_size
        report["bpe_vocab_size"] = bpe_tok.vocab_size

        summary_path = root / "dataset_summary.json"
        summary: dict[str, Any] = {}
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                summary = {}
        summary["counts"] = dict(report["split_counts"])
        summary["word_vocab_size"] = word_tok.vocab_size
        summary["bpe_vocab_size"] = bpe_tok.vocab_size
        summary["cleaning_report"] = {
            "fixed_captions": report["fixed_captions"],
            "fixed_segmented_captions": report["fixed_segmented_captions"],
            "dropped_garbage_captions": len(report["dropped_garbage_captions"]),
            "dropped_empty_images": len(report["dropped_empty_images"]),
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return report
