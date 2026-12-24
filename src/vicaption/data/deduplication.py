"""Perceptual hash (pHash) deduplication and leakage-free train/val/test splitting."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from vicaption.contracts.types import CanonicalSample


def _fallback_dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def compute_image_phash(image_path: str | Path) -> str:
    """Compute hex perceptual hash string for an image file."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        try:
            import imagehash  # type: ignore[import-untyped]

            return str(imagehash.phash(rgb))
        except Exception:
            val = _fallback_dhash(rgb)
            return f"{val:016x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Compute bitwise Hamming distance between two hex hash strings."""
    if h1 == h2:
        return 0
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_leakage_free_splits(
    samples: list[CanonicalSample],
    images_root: str | Path,
    ratios: tuple[float, float, float] = (0.75, 0.125, 0.125),
    hamming_threshold: int = 4,
    seed: int = 42,
) -> dict[str, list[CanonicalSample]]:
    """Group exact/near-duplicate images by pHash and assign entire groups to one split."""
    if not samples:
        return {"train": [], "val": [], "test": []}

    root = Path(images_root)
    hashes: list[str] = []
    for s in samples:
        img_path = root / s.image_path
        if img_path.exists():
            h = compute_image_phash(img_path)
        else:
            h = f"{abs(hash(s.image_id)) & ((1 << 64) - 1):016x}"
        hashes.append(h)

    n = len(samples)
    uf = _UnionFind(n)
    # Fast exact-hash grouping first
    by_exact: dict[str, list[int]] = defaultdict(list)
    for idx, h in enumerate(hashes):
        by_exact[h].append(idx)
    for idxs in by_exact.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # Near-duplicate pairwise check on unique hashes (capped cleanly for huge corpora)
    unique_hashes = list(by_exact.keys())
    if hamming_threshold > 0 and len(unique_hashes) <= 5000:
        for i in range(len(unique_hashes)):
            hi = unique_hashes[i]
            rep_i = by_exact[hi][0]
            for j in range(i + 1, len(unique_hashes)):
                hj = unique_hashes[j]
                if hamming_distance_hex(hi, hj) <= hamming_threshold:
                    uf.union(rep_i, by_exact[hj][0])

    groups_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups_map[uf.find(idx)].append(idx)

    groups = list(groups_map.values())
    rng = random.Random(seed)
    rng.shuffle(groups)

    r_train, r_val, _ = ratios
    n_train_target = int(round(n * r_train))
    n_val_target = int(round(n * r_val))

    splits: dict[str, list[CanonicalSample]] = {"train": [], "val": [], "test": []}
    for grp in groups:
        if len(splits["train"]) < n_train_target or (
            not splits["train"] and n >= 3
        ):
            target = "train"
        elif len(splits["val"]) < n_val_target or (
            not splits["val"] and n >= 3
        ):
            target = "val"
        else:
            target = "test"
        for idx in grp:
            s = samples[idx]
            s.split = target
            s.metadata["phash"] = hashes[idx]
            splits[target].append(s)

    return splits


def verify_zero_leakage(
    splits: dict[str, list[CanonicalSample]],
    images_root: str | Path | None = None,
) -> tuple[bool, dict[str, int]]:
    """Verify zero image_id and exact pHash overlap across train/val/test splits."""
    names = ["train", "val", "test"]
    id_sets = {name: {s.image_id for s in splits.get(name, [])} for name in names}
    hash_sets: dict[str, set[str]] = {}
    for name in names:
        hs: set[str] = set()
        for s in splits.get(name, []):
            h = s.metadata.get("phash")
            if h is None and images_root is not None:
                img_path = Path(images_root) / s.image_path
                if img_path.exists():
                    h = compute_image_phash(img_path)
            if h:
                hs.add(str(h))
        hash_sets[name] = hs

    all_samples = [s for name in names for s in splits.get(name, [])]
    unique_ids = {s.image_id for s in all_samples}
    unique_paths = {s.image_path for s in all_samples}

    report: dict[str, int] = {
        "duplicate_image_ids": len(all_samples) - len(unique_ids),
        "duplicate_image_paths": len(all_samples) - len(unique_paths),
    }
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            report[f"id_overlap_{a}_{b}"] = len(id_sets[a] & id_sets[b])
            report[f"phash_overlap_{a}_{b}"] = len(hash_sets[a] & hash_sets[b])
    ok = all(v == 0 for v in report.values())
    return ok, report
