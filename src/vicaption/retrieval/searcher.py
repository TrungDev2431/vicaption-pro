"""Hybrid Vietnamese Cross-Modal Search (Dense + BM25 + Reciprocal Rank Fusion)."""

from __future__ import annotations

from collections.abc import Collection, Iterable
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
        rec = index.recommended_rrf or {}
        self.default_rrf_k = int(rec.get("rrf_k", 30))
        self.default_dense_weight = float(rec.get("dense_weight", 0.55 if index.leakage_free else 0.25))
        self.default_bm25_weight = float(rec.get("bm25_weight", 0.45 if index.leakage_free else 1.0))

    def _filter_indices(
        self,
        domain_filter: str | None,
        allowed_image_ids: Collection[str] | None = None,
    ) -> list[int]:
        id_set = set(allowed_image_ids) if allowed_image_ids is not None else None
        out: list[int] = []
        for i, m in enumerate(self.index.metadata):
            if domain_filter and domain_filter != "all" and m.get("domain") != domain_filter:
                continue
            if id_set is not None and m.get("image_id") not in id_set:
                continue
            out.append(i)
        return out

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
        rrf_k: int | None = None,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        prefetch_limit: int = 100,
        allowed_image_ids: Collection[str] | None = None,
        _precomputed_q_vec: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        allowed = self._filter_indices(domain_filter, allowed_image_ids=allowed_image_ids)
        if not allowed:
            return []

        eff_k = self.default_rrf_k if rrf_k is None else int(rrf_k)
        eff_dw = self.default_dense_weight if dense_weight is None else float(dense_weight)
        eff_bw = self.default_bm25_weight if bm25_weight is None else float(bm25_weight)

        if mode == "dense":
            q_vec = _precomputed_q_vec if _precomputed_q_vec is not None else self.embedder.encode_texts([query_vi])[0]
            ranked = self._rank_dense(q_vec, allowed)[:top_k]
            return self._format_hits(ranked, score_label="cosine")

        if mode == "bm25":
            ranked = self._rank_bm25(query_vi, allowed)[:top_k]
            return self._format_hits(ranked, score_label="bm25")

        # Hybrid Reciprocal Rank Fusion (RRF) with strictly bounded candidate prefetch per branch.
        cand_limit = max(1, int(prefetch_limit))
        q_vec = _precomputed_q_vec if _precomputed_q_vec is not None else self.embedder.encode_texts([query_vi])[0]
        dense_all = self._rank_dense(q_vec, allowed)
        bm25_all = self._rank_bm25(query_vi, allowed)
        dense_ranked = dense_all[:cand_limit]
        bm25_ranked = bm25_all[:cand_limit]

        fused: dict[int, float] = {}
        dense_scores = {idx: s for idx, s in dense_ranked}
        bm25_scores = {idx: s for idx, s in bm25_ranked}

        for rank, (idx, _) in enumerate(dense_ranked, start=1):
            fused[idx] = fused.get(idx, 0.0) + eff_dw / float(eff_k + rank)
        for rank, (idx, sc) in enumerate(bm25_ranked, start=1):
            if sc > 0.0:
                fused[idx] = fused.get(idx, 0.0) + eff_bw / float(eff_k + rank)

        if not fused:
            for rank, (idx, _) in enumerate(bm25_all[:top_k], start=1):
                fused[idx] = eff_bw / float(eff_k + rank)

        ordered = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        if len(ordered) < top_k:
            seen = set(fused.keys())
            tail_base = (ordered[-1][1] * 0.5) if ordered else 1e-6
            # Preserve stronger branch priority in tail fallback
            primary_tail = dense_all if eff_dw >= eff_bw else bm25_all
            secondary_tail = bm25_all if eff_dw >= eff_bw else dense_all
            tail_candidates = [idx for idx, sc in primary_tail if (sc > 0.0 or primary_tail is dense_all) and idx not in seen]
            tail_seen = seen | set(tail_candidates)
            tail_candidates.extend(idx for idx, _ in secondary_tail if idx not in tail_seen)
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

    def _precompute_branch_rankings(
        self,
        queries: list[str],
        q_vecs: np.ndarray,
        allowed: list[int],
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Precompute exact dense & BM25 sorted index arrays once per query for fast RRF tuning/eval."""
        allowed_arr = np.asarray(allowed, dtype=np.int64)
        n_q = len(queries)
        dense_orders: list[np.ndarray] = []
        mat = self.index.embeddings[allowed_arr]
        if mat.ndim == 2 and q_vecs.ndim == 2 and mat.shape[1] == q_vecs.shape[1]:
            sim_mat = q_vecs.astype(np.float32) @ mat.T  # (Q, G)
            for i in range(n_q):
                order_d = np.argsort(-sim_mat[i], kind="stable")
                dense_orders.append(allowed_arr[order_d])
        else:
            empty_i = np.empty(0, dtype=np.int64)
            dense_orders = [empty_i for _ in range(n_q)]

        bm25_orders: list[np.ndarray] = []
        bm25_pos_counts: list[np.ndarray] = []
        for q_text in queries:
            if self.index.bm25 is None:
                bm25_orders.append(np.empty(0, dtype=np.int64))
                bm25_pos_counts.append(np.empty(0, dtype=np.bool_))
                continue
            q_tokens = tokenize_for_eval(q_text, mode="word")
            if not q_tokens:
                bm25_orders.append(allowed_arr)
                bm25_pos_counts.append(np.zeros(len(allowed_arr), dtype=np.bool_))
                continue
            raw_scores = np.asarray(self.index.bm25.get_scores(q_tokens), dtype=np.float64)
            sub_scores = raw_scores[allowed_arr]
            order_b = np.argsort(-sub_scores, kind="stable")
            bm25_orders.append(allowed_arr[order_b])
            bm25_pos_counts.append(sub_scores[order_b] > 0.0)
        return dense_orders, bm25_orders, bm25_pos_counts

    @staticmethod
    def _hybrid_rank_for_target(
        target_indices: set[int],
        dense_all: np.ndarray,
        bm25_all: np.ndarray,
        bm25_pos_mask: np.ndarray,
        allowed: list[int],
        *,
        rrf_k: int,
        dense_weight: float,
        bm25_weight: float,
        prefetch_limit: int,
        top_k: int,
        miss_rank: int,
    ) -> int:
        """Compute exact 1-based hybrid RRF rank of target index without copying metadata dicts."""
        cand_limit = max(1, int(prefetch_limit))
        dense_top = dense_all[:cand_limit]
        bm25_top = bm25_all[:cand_limit]
        bm25_top_pos = bm25_pos_mask[:cand_limit]

        fused: dict[int, float] = {}
        eff_k = float(rrf_k)
        for rank, idx in enumerate(dense_top.tolist(), start=1):
            fused[idx] = fused.get(idx, 0.0) + dense_weight / (eff_k + float(rank))
        for rank, (idx, is_pos) in enumerate(zip(bm25_top.tolist(), bm25_top_pos.tolist(), strict=True), start=1):
            if is_pos:
                fused[idx] = fused.get(idx, 0.0) + bm25_weight / (eff_k + float(rank))

        if not fused:
            for rank, idx in enumerate(bm25_all[:top_k].tolist(), start=1):
                fused[idx] = bm25_weight / (eff_k + float(rank))

        ordered_ids = [idx for idx, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]
        if len(ordered_ids) > top_k:
            ordered_ids = ordered_ids[:top_k]

        for pos, idx in enumerate(ordered_ids, start=1):
            if idx in target_indices:
                return pos

        if len(ordered_ids) >= top_k:
            return miss_rank

        # Exact tail fallback matching search_by_text()
        seen = set(fused.keys())
        pos = len(ordered_ids)
        primary_iter: Iterable[tuple[int, bool]]
        if dense_weight >= bm25_weight:
            primary_iter = ((int(idx), True) for idx in dense_all.tolist())
            secondary_iter = bm25_all.tolist()
        else:
            primary_iter = (
                (int(idx), bool(ok))
                for idx, ok in zip(bm25_all.tolist(), bm25_pos_mask.tolist(), strict=True)
            )
            secondary_iter = dense_all.tolist()

        for idx, ok in primary_iter:
            if not ok or idx in seen:
                continue
            seen.add(idx)
            pos += 1
            if idx in target_indices:
                return pos
            if pos >= top_k:
                return miss_rank

        for idx in secondary_iter:
            if idx in seen:
                continue
            seen.add(idx)
            pos += 1
            if idx in target_indices:
                return pos
            if pos >= top_k:
                return miss_rank

        for idx in allowed:
            if idx in seen:
                continue
            seen.add(idx)
            pos += 1
            if idx in target_indices:
                return pos
            if pos >= top_k:
                return miss_rank
        return miss_rank

    def tune_rrf_weights(
        self,
        val_samples: list[CanonicalSample],
        *,
        allowed_image_ids: Collection[str] | None = None,
        grid_weight_pairs: tuple[tuple[float, float], ...] = (
            (0.2, 0.8),
            (0.35, 0.65),
            (0.5, 0.5),
            (0.65, 0.35),
            (0.8, 0.2),
            (0.9, 0.1),
            (0.95, 0.05),
        ),
        grid_rrf_k: tuple[int, ...] = (20, 40, 60),
    ) -> dict[str, float | int]:
        """Tune Hybrid RRF weights strictly on validation queries (zero test-set leakage)."""
        if not val_samples or len(self.index) == 0:
            return {"dense_weight": self.default_dense_weight, "bm25_weight": self.default_bm25_weight, "rrf_k": self.default_rrf_k}

        valid_samples = [s for s in val_samples if s.captions]
        if not valid_samples:
            return {"dense_weight": self.default_dense_weight, "bm25_weight": self.default_bm25_weight, "rrf_k": self.default_rrf_k}

        allowed = self._filter_indices(None, allowed_image_ids=allowed_image_ids)
        gallery_sz = len(allowed)
        if gallery_sz == 0:
            return {"dense_weight": self.default_dense_weight, "bm25_weight": self.default_bm25_weight, "rrf_k": self.default_rrf_k}

        queries = [s.captions[0] for s in valid_samples]
        q_vecs = self.embedder.encode_texts(queries)
        dense_orders, bm25_orders, bm25_pos_masks = self._precompute_branch_rankings(queries, q_vecs, allowed)

        id_to_indices: dict[str, set[int]] = {}
        for idx in allowed:
            img_id = str(self.index.metadata[idx].get("image_id", ""))
            id_to_indices.setdefault(img_id, set()).add(idx)
        targets = [id_to_indices.get(s.image_id, set()) for s in valid_samples]

        top_k_eval = max(10, min(50, gallery_sz))
        best_score = (-1.0, -1.0, -1.0)
        best_cfg: dict[str, float | int] = {
            "dense_weight": self.default_dense_weight,
            "bm25_weight": self.default_bm25_weight,
            "rrf_k": self.default_rrf_k,
        }

        for dw, bw in grid_weight_pairs:
            for rk in grid_rrf_k:
                ranks: list[int] = [
                    self._hybrid_rank_for_target(
                        tgt,
                        d_ord,
                        b_ord,
                        b_pos,
                        allowed,
                        rrf_k=rk,
                        dense_weight=dw,
                        bm25_weight=bw,
                        prefetch_limit=100,
                        top_k=top_k_eval,
                        miss_rank=gallery_sz + 1,
                    )
                    for tgt, d_ord, b_ord, b_pos in zip(targets, dense_orders, bm25_orders, bm25_pos_masks, strict=True)
                ]
                r1 = sum(1 for r in ranks if r <= 1) / float(len(ranks))
                r5 = sum(1 for r in ranks if r <= 5) / float(len(ranks))
                mrr = float(np.mean([1.0 / float(r) for r in ranks]))
                if (r1, r5, mrr) > best_score:
                    best_score = (r1, r5, mrr)
                    best_cfg = {"dense_weight": float(dw), "bm25_weight": float(bw), "rrf_k": int(rk)}

        self.default_dense_weight = float(best_cfg["dense_weight"])
        self.default_bm25_weight = float(best_cfg["bm25_weight"])
        self.default_rrf_k = int(best_cfg["rrf_k"])
        self.index.recommended_rrf = dict(best_cfg)
        return best_cfg

    def evaluate_retrieval(
        self,
        samples: list[CanonicalSample],
        *,
        allowed_image_ids: Collection[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Evaluate Text-to-Image Recall@1, Recall@5, Recall@10, MRR, and Median Rank."""
        valid = [s for s in samples if s.captions]
        if not valid or len(self.index) == 0:
            return {}

        allowed = self._filter_indices(None, allowed_image_ids=allowed_image_ids)
        gallery_n = len(allowed)
        if gallery_n == 0:
            return {}

        queries = [s.captions[0] for s in valid]
        q_vecs = self.embedder.encode_texts(queries)
        dense_orders, bm25_orders, bm25_pos_masks = self._precompute_branch_rankings(queries, q_vecs, allowed)

        id_to_indices: dict[str, set[int]] = {}
        for idx in allowed:
            img_id = str(self.index.metadata[idx].get("image_id", ""))
            id_to_indices.setdefault(img_id, set()).add(idx)
        targets = [id_to_indices.get(s.image_id, set()) for s in valid]

        def _order_rank(order: np.ndarray, tgt: set[int]) -> int:
            if not tgt or order.size == 0:
                return gallery_n
            for pos, idx in enumerate(order.tolist(), start=1):
                if idx in tgt:
                    return pos
            return gallery_n

        mode_ranks: dict[str, list[int]] = {
            "dense": [_order_rank(d_ord, tgt) for d_ord, tgt in zip(dense_orders, targets, strict=True)],
            "bm25": [_order_rank(b_ord, tgt) for b_ord, tgt in zip(bm25_orders, targets, strict=True)],
            "hybrid_rrf": [
                self._hybrid_rank_for_target(
                    tgt,
                    d_ord,
                    b_ord,
                    b_pos,
                    allowed,
                    rrf_k=self.default_rrf_k,
                    dense_weight=self.default_dense_weight,
                    bm25_weight=self.default_bm25_weight,
                    prefetch_limit=100,
                    top_k=gallery_n,
                    miss_rank=gallery_n,
                )
                for tgt, d_ord, b_ord, b_pos in zip(targets, dense_orders, bm25_orders, bm25_pos_masks, strict=True)
            ],
        }

        report: dict[str, dict[str, float]] = {}
        for mode, ranks in mode_ranks.items():
            n = float(max(1, len(ranks)))
            report[mode] = {
                "R@1": round(100.0 * sum(1 for r in ranks if r <= 1) / n, 2),
                "R@5": round(100.0 * sum(1 for r in ranks if r <= 5) / n, 2),
                "R@10": round(100.0 * sum(1 for r in ranks if r <= 10) / n, 2),
                "MRR": round(100.0 * float(np.mean([1.0 / float(r) for r in ranks])), 2),
                "MedianRank": float(np.median(ranks)),
            }
        return report
