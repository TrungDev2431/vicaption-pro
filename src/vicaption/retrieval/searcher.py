"""Hybrid Vietnamese Cross-Modal Search (Dense + BM25 + Reciprocal Rank Fusion)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from PIL import Image

from vicaption.contracts.types import CanonicalSample
from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
from vicaption.retrieval.indexer import HybridSearchIndex
from vicaption.utils.text_vn import tokenize_for_eval


class HybridImageSearcher:
    """Supports Text-to-Image (Dense / BM25 / Hybrid RRF) and Reverse Image-to-Image search."""

    def __init__(
        self,
        index: HybridSearchIndex,
        embedder: MultilingualVisualTextEmbedder,
    ) -> None:
        self.index = index
        self.embedder = embedder

    def _filter_indices(self, domain_filter: str | None) -> list[int]:
        if not domain_filter or domain_filter == "all":
            return list(range(len(self.index)))
        return [i for i, m in enumerate(self.index.metadata) if m.get("domain") == domain_filter]

    def _rank_dense(self, query_vec: np.ndarray, allowed: list[int]) -> list[tuple[int, float]]:
        if not allowed:
            return []
        mat = self.index.embeddings[allowed]
        if mat.ndim != 2 or mat.shape[1] != query_vec.shape[0]:
            return []
        scores = mat @ query_vec.astype(np.float32)
        pairs = [(allowed[i], float(scores[i])) for i in range(len(allowed))]
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs

    def _rank_bm25(self, query_vi: str, allowed: list[int]) -> list[tuple[int, float]]:
        if not allowed or self.index.bm25 is None:
            return []
        q_tokens = tokenize_for_eval(query_vi, mode="word")
        if not q_tokens:
            return [(idx, 0.0) for idx in allowed]
        raw_scores = self.index.bm25.get_scores(q_tokens)
        pairs = [(idx, float(raw_scores[idx])) for idx in allowed]
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs

    def search_by_text(
        self,
        query_vi: str,
        top_k: int = 12,
        mode: Literal["hybrid_rrf", "dense", "bm25"] = "hybrid_rrf",
        domain_filter: str | None = None,
        rrf_k: int = 30,
        dense_weight: float = 0.25,
        bm25_weight: float = 1.0,
        prefetch_limit: int = 100,
    ) -> list[dict[str, Any]]:
        allowed = self._filter_indices(domain_filter)
        if not allowed:
            return []

        if mode == "dense":
            q_vec = self.embedder.encode_texts([query_vi])[0]
            ranked = self._rank_dense(q_vec, allowed)[:top_k]
            return self._format_hits(ranked, score_label="cosine")

        if mode == "bm25":
            ranked = self._rank_bm25(query_vi, allowed)[:top_k]
            return self._format_hits(ranked, score_label="bm25")

        # Hybrid Reciprocal Rank Fusion (RRF) with strictly bounded candidate prefetch per branch.
        # Bounding fusion at `prefetch_limit` prevents tail dense noise from polluting top-K ranks,
        # including when `evaluate_retrieval` requests top_k=len(index) to compute MedianRank.
        cand_limit = max(1, int(prefetch_limit))
        q_vec = self.embedder.encode_texts([query_vi])[0]
        dense_all = self._rank_dense(q_vec, allowed)
        bm25_all = self._rank_bm25(query_vi, allowed)
        dense_ranked = dense_all[:cand_limit]
        bm25_ranked = bm25_all[:cand_limit]

        fused: dict[int, float] = {}
        dense_scores = {idx: s for idx, s in dense_ranked}
        bm25_scores = {idx: s for idx, s in bm25_ranked}

        for rank, (idx, _) in enumerate(dense_ranked, start=1):
            fused[idx] = fused.get(idx, 0.0) + dense_weight / float(rrf_k + rank)
        for rank, (idx, sc) in enumerate(bm25_ranked, start=1):
            if sc > 0.0:
                fused[idx] = fused.get(idx, 0.0) + bm25_weight / float(rrf_k + rank)

        if not fused:
            # Fallback to BM25 ordering when query has zero positive lexical matches & no dense vectors
            for rank, (idx, _) in enumerate(bm25_all[:top_k], start=1):
                fused[idx] = bm25_weight / float(rrf_k + rank)

        ordered = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        if len(ordered) < top_k:
            seen = set(fused.keys())
            tail_base = (ordered[-1][1] * 0.5) if ordered else 1e-6
            tail_candidates = [idx for idx, sc in bm25_all if sc > 0.0 and idx not in seen]
            tail_seen = seen | set(tail_candidates)
            tail_candidates.extend(idx for idx, _ in dense_all if idx not in tail_seen)
            tail_seen.update(tail_candidates)
            tail_candidates.extend(idx for idx in allowed if idx not in tail_seen)
            for offset, idx in enumerate(tail_candidates[: max(0, top_k - len(ordered))], start=1):
                ordered.append((idx, tail_base / float(1 + offset)))

        ordered = ordered[:top_k]
        results = []
        for idx, rrf_score in ordered:
            meta = dict(self.index.metadata[idx])
            meta["score"] = round(float(rrf_score), 5)
            meta["dense_score"] = round(float(dense_scores.get(idx, 0.0)), 4)
            meta["bm25_score"] = round(float(bm25_scores.get(idx, 0.0)), 4)
            meta["mode"] = "hybrid_rrf"
            results.append(meta)
        return results

    def search_by_image(
        self,
        image_rgb: Image.Image,
        top_k: int = 12,
        domain_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        allowed = self._filter_indices(domain_filter)
        if not allowed:
            return []
        q_vec = self.embedder.encode_images([image_rgb.convert("RGB")])[0]
        ranked = self._rank_dense(q_vec, allowed)[:top_k]
        return self._format_hits(ranked, score_label="image_cosine")

    def _format_hits(self, ranked: list[tuple[int, float]], score_label: str) -> list[dict[str, Any]]:
        hits: list[dict[str, Any]] = []
        for idx, sc in ranked:
            meta = dict(self.index.metadata[idx])
            meta["score"] = round(float(sc), 4)
            meta["mode"] = score_label
            hits.append(meta)
        return hits

    def evaluate_retrieval(
        self,
        samples: list[CanonicalSample],
    ) -> dict[str, dict[str, float]]:
        """Evaluate Text-to-Image Recall@1, Recall@5, Recall@10, and Median Rank."""
        if not samples or len(self.index) == 0:
            return {}
        report: dict[str, dict[str, float]] = {}
        for mode in ("dense", "bm25", "hybrid_rrf"):
            ranks: list[int] = []
            for s in samples:
                query = s.captions[0]
                hits = self.search_by_text(query, top_k=len(self.index), mode=mode)  # type: ignore[arg-type]
                rank = len(self.index)
                for pos, h in enumerate(hits, start=1):
                    if h["image_id"] == s.image_id:
                        rank = pos
                        break
                ranks.append(rank)
            n = float(max(1, len(ranks)))
            report[mode] = {
                "R@1": round(100.0 * sum(1 for r in ranks if r <= 1) / n, 2),
                "R@5": round(100.0 * sum(1 for r in ranks if r <= 5) / n, 2),
                "R@10": round(100.0 * sum(1 for r in ranks if r <= 10) / n, 2),
                "MedianRank": float(np.median(ranks)),
            }
        return report
