"""Fast pure-Python CIDEr-D implementation with precomputable IDF tables.

Implements Vedantam et al. (2015) CIDEr-D:
- 1..4-gram TF-IDF vectors with clipped hypothesis counts min(cnt_hyp, cnt_ref)
- Gaussian length penalty with sigma = 6.0
- Standard COCO scaling (0..10.0 raw float; multiply by 100 for display tables if desired)
"""

from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from vicaption.utils.text_vn import tokenize_for_eval


def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    counts: Counter[tuple[str, ...]] = Counter()
    m = len(tokens)
    if m < n:
        return counts
    for i in range(m - n + 1):
        counts[tuple(tokens[i : i + n])] += 1
    return counts


class FastCiderD:
    """Reusable CIDEr-D scorer for both benchmark evaluation and SCST rewards."""

    def __init__(
        self,
        n: int = 4,
        sigma: float = 6.0,
        mode: Literal["syllable", "word"] = "syllable",
    ) -> None:
        self.n = n
        self.sigma = sigma
        self.mode = mode
        self.document_frequency: defaultdict[tuple[str, ...], int] = defaultdict(int)
        self.num_docs: int = 0
        self._ref_log_den: float = 0.0

    def _to_tokens(self, text_or_tokens: str | Sequence[str]) -> list[str]:
        if isinstance(text_or_tokens, str):
            return tokenize_for_eval(text_or_tokens, mode=self.mode)
        return list(text_or_tokens)

    def fit_idf(self, ref_corpus: Iterable[Sequence[str | Sequence[str]]]) -> FastCiderD:
        """Fit document frequencies on a reference corpus (one list of refs per image)."""
        self.document_frequency = defaultdict(int)
        self.num_docs = 0
        for refs in ref_corpus:
            seen_in_doc: set[tuple[str, ...]] = set()
            for ref in refs:
                tokens = self._to_tokens(ref)
                for k in range(1, self.n + 1):
                    for ng in _ngrams(tokens, k):
                        seen_in_doc.add(ng)
            for ng in seen_in_doc:
                self.document_frequency[ng] += 1
            self.num_docs += 1
        self._ref_log_den = math.log(max(1.0, float(self.num_docs)))
        return self

    def save_idf(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n": self.n,
            "sigma": self.sigma,
            "mode": self.mode,
            "num_docs": self.num_docs,
            "document_frequency": dict(self.document_frequency),
        }
        with p.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load_idf(cls, path: str | Path) -> FastCiderD:
        p = Path(path)
        with p.open("rb") as f:
            payload = pickle.load(f)
        scorer = cls(n=int(payload["n"]), sigma=float(payload["sigma"]), mode=payload["mode"])
        scorer.num_docs = int(payload["num_docs"])
        scorer.document_frequency = defaultdict(int, payload["document_frequency"])
        scorer._ref_log_den = math.log(max(1.0, float(scorer.num_docs)))
        return scorer

    def _counts_to_vec(
        self,
        cnts: Counter[tuple[str, ...]],
        ref_len_log: float,
        use_idf: bool,
    ) -> tuple[list[dict[tuple[str, ...], float]], list[float], int]:
        vecs: list[dict[tuple[str, ...], float]] = [{} for _ in range(self.n)]
        norms: list[float] = [0.0 for _ in range(self.n)]
        total_grams = sum(cnts.values())
        if total_grams == 0:
            return vecs, norms, 0

        # Compute length per n-gram order
        by_order_total: list[float] = [0.0 for _ in range(self.n)]
        for ng, c in cnts.items():
            by_order_total[len(ng) - 1] += c

        for ng, c in cnts.items():
            idx = len(ng) - 1
            if use_idf:
                df = self.document_frequency.get(ng, 0)
                idf = max(0.0, ref_len_log - math.log(max(1.0, float(df))))
            else:
                idf = 1.0
            tf = float(c) / max(1.0, by_order_total[idx])
            val = tf * idf
            vecs[idx][ng] = val
            norms[idx] += val * val
        norms = [math.sqrt(v) for v in norms]
        return vecs, norms, total_grams

    def _extract_ngram_counts(self, tokens: Sequence[str]) -> Counter[tuple[str, ...]]:
        counts: Counter[tuple[str, ...]] = Counter()
        for k in range(1, self.n + 1):
            counts.update(_ngrams(tokens, k))
        return counts

    def score_single(
        self,
        hypothesis: str | Sequence[str],
        references: Sequence[str | Sequence[str]],
        use_corpus_idf: bool = True,
    ) -> float:
        """Compute CIDEr-D score (0..10.0) for one hypothesis against multiple references."""
        if not references:
            return 0.0
        hyp_tokens = self._to_tokens(hypothesis)
        ref_tokens_list = [self._to_tokens(r) for r in references]

        # Build local IDF if corpus IDF wasn't fitted
        use_idf = use_corpus_idf and self.num_docs > 1
        ref_log_den = self._ref_log_den if use_idf else 0.0

        hyp_cnts = self._extract_ngram_counts(hyp_tokens)
        hyp_len = len(hyp_tokens)
        hyp_vecs, hyp_norms, _ = self._counts_to_vec(hyp_cnts, ref_log_den, use_idf)

        score_per_order = np.zeros(self.n, dtype=np.float64)
        for ref_tokens in ref_tokens_list:
            ref_cnts = self._extract_ngram_counts(ref_tokens)
            ref_len = len(ref_tokens)
            ref_vecs, ref_norms, _ = self._counts_to_vec(ref_cnts, ref_log_den, use_idf)

            delta = float(hyp_len - ref_len)
            length_penalty = math.exp(-(delta * delta) / (2.0 * self.sigma * self.sigma))

            for k in range(self.n):
                if hyp_norms[k] <= 1e-12 or ref_norms[k] <= 1e-12:
                    continue
                dot = 0.0
                hv = hyp_vecs[k]
                rv = ref_vecs[k]
                for ng, rval in rv.items():
                    if ng in hv:
                        # Clipping per CIDEr-D
                        h_clipped = min(hv[ng], rval)
                        dot += h_clipped * rval
                sim = dot / (hyp_norms[k] * ref_norms[k])
                score_per_order[k] += sim * length_penalty

        score_per_order /= float(len(ref_tokens_list))
        # Vedantam et al. factor of 10.0
        return float(10.0 * np.mean(score_per_order))

    def compute_score(
        self,
        preds: Mapping[str, str | Sequence[str]],
        refs: Mapping[str, Sequence[str | Sequence[str]]],
    ) -> tuple[float, dict[str, float]]:
        """Score a dictionary of predictions against references.

        If IDF has not been fitted yet, computes IDF from `refs` automatically.
        """
        keys = sorted(refs.keys())
        if not keys:
            return 0.0, {}

        local_scorer = self
        if self.num_docs <= 1 and len(keys) > 1:
            local_scorer = FastCiderD(n=self.n, sigma=self.sigma, mode=self.mode)
            local_scorer.fit_idf([refs[k] for k in keys])

        per_image: dict[str, float] = {}
        for k in keys:
            hyp = preds.get(k, "")
            per_image[k] = local_scorer.score_single(hyp, refs[k], use_corpus_idf=True)
        mean_score = float(np.mean(list(per_image.values())))
        return mean_score, per_image
