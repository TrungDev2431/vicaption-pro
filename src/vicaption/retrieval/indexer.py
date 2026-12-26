"""Hybrid Search Indexer: Dense Vector (Qdrant Local / Safetensors IP) + Vietnamese BM25.

Supports leakage-free indexing (`bm25_source="generated_only"`), where BM25 tokens
are built exclusively from model-generated captions rather than human ground-truth
reference captions, eliminating test-query leakage during retrieval evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image
from rank_bm25 import BM25Okapi
from safetensors.torch import load_file, save_file

from vicaption.contracts.types import CanonicalSample
from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.text_vn import fix_vietnamese_tone_placement, tokenize_for_eval

logger = get_logger("indexer")


class HybridSearchIndex:
    """Persists both dense visual embeddings and Vietnamese BM25 caption index."""

    def __init__(
        self,
        embeddings: np.ndarray,
        metadata: list[dict[str, Any]],
        bm25_tokens: list[list[str]],
        backend: str = "lightweight_local",
        model_name: str = "",
        qdrant_dir: str | Path | None = None,
        *,
        bm25_source: str = "all_captions",
        leakage_free: bool = False,
        contrastive_checkpoint: str | None = None,
        recommended_rrf: dict[str, float | int] | None = None,
    ) -> None:
        self.embeddings = embeddings.astype(np.float32)
        self.metadata = metadata
        self.bm25_tokens = bm25_tokens
        self.backend = backend
        self.model_name = model_name
        self.bm25_source = bm25_source
        self.leakage_free = bool(leakage_free)
        self.contrastive_checkpoint = contrastive_checkpoint
        self.recommended_rrf = dict(recommended_rrf) if recommended_rrf else None
        self.bm25 = BM25Okapi(bm25_tokens) if bm25_tokens else None
        self._qdrant_client: Any = None
        if qdrant_dir is not None and len(metadata) > 0:
            self._init_qdrant_optional(Path(qdrant_dir))

    def _init_qdrant_optional(self, qdrant_dir: Path) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams

            qdrant_dir.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(qdrant_dir))
            coll_name = "vicaption_images"
            dim = int(self.embeddings.shape[1])
            if client.collection_exists(coll_name):
                client.delete_collection(coll_name)
            client.create_collection(
                collection_name=coll_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            try:
                client.create_payload_index(
                    collection_name=coll_name,
                    field_name="domain",
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass
            points = [
                PointStruct(id=i, vector=self.embeddings[i].tolist(), payload=self.metadata[i])
                for i in range(len(self.metadata))
            ]
            client.upsert(collection_name=coll_name, points=points)
            self._qdrant_client = client
        except Exception:
            self._qdrant_client = None

    @classmethod
    def build_from_samples(
        cls,
        samples: list[CanonicalSample],
        images_root: str | Path,
        embedder: MultilingualVisualTextEmbedder,
        generated_captions: dict[str, str] | None = None,
        batch_size: int = 32,
        save_qdrant: bool = False,
        qdrant_dir: str | Path | None = None,
        bm25_source: Literal["auto", "generated_only", "all_captions"] = "auto",
    ) -> HybridSearchIndex:
        """Build dense + Vietnamese BM25 index.

        When `bm25_source == "generated_only"` (or `"auto"` with `generated_captions` provided),
        BM25 tokens are constructed EXCLUSIVELY from model-generated captions so ground-truth
        reference captions never leak into retrieval evaluation.
        """
        root = Path(images_root)
        emb_chunks: list[np.ndarray] = []
        metadata: list[dict[str, Any]] = []
        bm25_tokens: list[list[str]] = []

        effective_source: str
        if bm25_source == "generated_only":
            if not generated_captions:
                raise ValueError(
                    "bm25_source='generated_only' requires a non-empty `generated_captions` mapping "
                    "so ground-truth captions are strictly excluded from the BM25 index."
                )
            effective_source = "generated_only"
        elif bm25_source == "auto" and generated_captions is not None:
            effective_source = "generated_only"
        else:
            effective_source = "all_captions"

        leakage_free = effective_source == "generated_only"

        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            pil_images: list[Image.Image] = []
            for s in chunk:
                img_path = root / s.image_path
                with Image.open(img_path) as im:
                    pil_images.append(im.convert("RGB").copy())
            emb_chunks.append(embedder.encode_images(pil_images))
            for s in chunk:
                if effective_source == "generated_only":
                    gen_cap = str((generated_captions or {}).get(s.image_id, "")).strip()
                    bm25_text = gen_cap or "ảnh"
                else:
                    gen_cap = (generated_captions or {}).get(s.image_id, s.captions[0] if s.captions else "")
                    bm25_text = " ".join([gen_cap, *s.captions])
                tokens = tokenize_for_eval(bm25_text, mode="word") or ["ảnh"]
                bm25_tokens.append(tokens)
                metadata.append(
                    {
                        "image_id": s.image_id,
                        "image_path": str((root / s.image_path).resolve()),
                        "rel_path": s.image_path,
                        "domain": s.domain,
                        "split": s.split,
                        "generated_caption": gen_cap,
                        "ground_truth_captions": s.captions,
                    }
                )

        if emb_chunks:
            embeddings = np.concatenate(emb_chunks, axis=0)
        else:
            embeddings = np.zeros((0, embedder.dim), dtype=np.float32)

        return cls(
            embeddings=embeddings,
            metadata=metadata,
            bm25_tokens=bm25_tokens,
            backend=embedder.backend,
            model_name=embedder.model_name,
            qdrant_dir=qdrant_dir if save_qdrant else None,
            bm25_source=effective_source,
            leakage_free=leakage_free,
            contrastive_checkpoint=getattr(embedder, "checkpoint_dir", None),
        )

    def save(self, index_dir: str | Path) -> None:
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_file({"embeddings": torch.from_numpy(self.embeddings)}, str(out / "embeddings.safetensors"))
        payload: dict[str, Any] = {
            "backend": self.backend,
            "model_name": self.model_name,
            "bm25_source": self.bm25_source,
            "leakage_free": self.leakage_free,
            "contrastive_checkpoint": self.contrastive_checkpoint,
            "recommended_rrf": self.recommended_rrf,
            "items": self.metadata,
        }
        with (out / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        # Safe JSON serialization (avoids insecure pickle deserialization / CWE-502)
        with (out / "bm25_tokens.json").open("w", encoding="utf-8") as f:
            json.dump(self.bm25_tokens, f, ensure_ascii=False)

    @classmethod
    def load(cls, index_dir: str | Path) -> HybridSearchIndex:
        p = Path(index_dir)
        emb = load_file(str(p / "embeddings.safetensors"))["embeddings"].numpy()
        with (p / "metadata.json").open("r", encoding="utf-8") as f:
            meta_payload = json.load(f)
        bm25_source = str(meta_payload.get("bm25_source", "all_captions"))
        leakage_free = bool(meta_payload.get("leakage_free", bm25_source == "generated_only"))
        json_tokens_path = p / "bm25_tokens.json"
        if json_tokens_path.exists():
            with json_tokens_path.open("r", encoding="utf-8") as f:
                raw_tokens = json.load(f)
            # Repair legacy misplaced Vietnamese tones on load so clean queries always match
            bm25_tokens = [
                [fix_vietnamese_tone_placement(str(tok)) for tok in doc] or ["ảnh"]
                for doc in raw_tokens
            ]
        else:
            if (p / "bm25_tokens.pkl").exists():
                logger.info(
                    "Ignoring legacy pickle file %s (unsafe deserialization disabled); rebuilding BM25 tokens safely from metadata.json.",
                    p / "bm25_tokens.pkl",
                )
            bm25_tokens = [
                tokenize_for_eval(
                    str(item.get("generated_caption", ""))
                    if bm25_source == "generated_only"
                    else " ".join(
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
        return cls(
            embeddings=emb,
            metadata=list(meta_payload["items"]),
            bm25_tokens=bm25_tokens,
            backend=str(meta_payload.get("backend", "lightweight_local")),
            model_name=str(meta_payload.get("model_name", "")),
            bm25_source=bm25_source,
            leakage_free=leakage_free,
            contrastive_checkpoint=meta_payload.get("contrastive_checkpoint"),
            recommended_rrf=meta_payload.get("recommended_rrf"),
        )

    def __len__(self) -> int:
        return len(self.metadata)
