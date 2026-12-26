"""Semantic evaluation metrics for Vietnamese Image Captioning.

Implements:
1. Multilingual CLIPScore & RefCLIPScore (Hessel et al., EMNLP 2021) backed by
   SigLIP-2 / OpenCLIP / injectable offline embedder.
2. PhoBERT BERTScore (Zhang et al., ICLR 2020) with mandatory Vietnamese word
   segmentation (`pyvi`) prior to PhoBERT tokenization, supporting ungated
   PhoBERT-base semantic encoders (`bkai-foundation-models/vietnamese-bi-encoder`)
   with automatic fallback when `vinai/phobert-base-v2` is gated.

All scorers return corpus means (on 0..100 scale) AND per-image score dictionaries
so paired Bootstrap and Wilcoxon signed-rank tests operate over exact image IDs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vicaption.retrieval.embedder import MultilingualVisualTextEmbedder
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.reproducibility import get_device, resolve_amp_dtype
from vicaption.utils.text_vn import normalize_vietnamese_text, segment_vietnamese_words

logger = get_logger("semantic_metrics")

DEFAULT_CLIP_MODEL = "google/siglip2-base-patch16-224"
DEFAULT_PHOBERT_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"
PHOBERT_FALLBACK_MODELS: tuple[str, ...] = (
    "bkai-foundation-models/vietnamese-bi-encoder",
    "VoVanPhuc/sup-SimCSE-VietNamese-phobert-base",
)


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (arr / norms).astype(np.float32)


class MultilingualCLIPScorer:
    """Computes Multilingual CLIPScore & RefCLIPScore with cached image embeddings."""

    def __init__(
        self,
        embedder: MultilingualVisualTextEmbedder | None = None,
        *,
        backend: str = "siglip",
        model_name: str = DEFAULT_CLIP_MODEL,
        checkpoint_dir: str | Path | None = None,
        device: str = "auto",
        local_files_only: bool = False,
        weight: float = 2.5,
        batch_size: int = 32,
    ) -> None:
        self.weight = float(weight)
        self.batch_size = max(1, int(batch_size))
        if embedder is not None:
            self.embedder = embedder
        else:
            self.embedder = MultilingualVisualTextEmbedder(
                backend=backend,  # type: ignore[arg-type]
                model_name=model_name,
                checkpoint_dir=checkpoint_dir,
                device=device,
                local_files_only=local_files_only,
            )
        self.model_name = self.embedder.model_name or model_name
        self._image_cache: dict[str, np.ndarray] = {}
        self._ref_text_cache: dict[str, np.ndarray] = {}

    def precompute_images(self, image_paths: Mapping[str, str | Path]) -> dict[str, np.ndarray]:
        """Encode and cache L2-normalized image vectors once across multiple candidate models."""
        missing_ids = [k for k in sorted(image_paths.keys()) if k not in self._image_cache]
        for start in range(0, len(missing_ids), self.batch_size):
            chunk_ids = missing_ids[start : start + self.batch_size]
            pil_imgs: list[Image.Image] = []
            valid_ids: list[str] = []
            for img_id in chunk_ids:
                p = Path(image_paths[img_id])
                if not p.exists():
                    continue
                with Image.open(p) as im:
                    pil_imgs.append(im.convert("RGB").copy())
                valid_ids.append(img_id)
            if not pil_imgs:
                continue
            embs = _l2_normalize_rows(self.embedder.encode_images(pil_imgs))
            for img_id, vec in zip(valid_ids, embs, strict=True):
                self._image_cache[img_id] = vec
        return self._image_cache

    def _encode_texts_batched(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedder.dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            chunks.append(_l2_normalize_rows(self.embedder.encode_texts(batch)))
        return np.concatenate(chunks, axis=0)

    def _ensure_ref_embeddings(self, refs: Mapping[str, Sequence[str]]) -> None:
        missing_ids = [k for k in sorted(refs.keys()) if k not in self._ref_text_cache]
        if not missing_ids:
            return
        flat_texts: list[str] = []
        slices: list[tuple[str, int, int]] = []
        for img_id in missing_ids:
            caps = [
                clean
                for c in refs[img_id]
                if (clean := normalize_vietnamese_text(c, lowercase=True, keep_punct=False))
            ]
            if not caps:
                self._ref_text_cache[img_id] = np.zeros((0, self.embedder.dim), dtype=np.float32)
                continue
            s_idx = len(flat_texts)
            flat_texts.extend(caps)
            slices.append((img_id, s_idx, len(flat_texts)))
        if not flat_texts:
            return
        all_embs = self._encode_texts_batched(flat_texts)
        for img_id, s_idx, e_idx in slices:
            self._ref_text_cache[img_id] = all_embs[s_idx:e_idx]

    def score(
        self,
        preds: Mapping[str, str],
        image_paths: Mapping[str, str | Path],
        refs: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Compute reference-free CLIPScore (and RefCLIPScore when refs are provided).

        Uses Hessel et al. (2021):
            CLIPScore = 100 * w * max(cos(e_img, e_txt), 0), with w = 2.5
            RefCLIPScore = HMean(CLIPScore, 100 * max_r max(cos(e_txt, e_ref_r), 0))
        Empty predictions strictly receive 0.0 (never substituted with placeholder words).
        """
        self.precompute_images(image_paths)
        keys = [k for k in sorted(image_paths.keys()) if k in self._image_cache]
        if not keys:
            return {
                "CLIPScore": 0.0,
                "CLIPCosine": 0.0,
                "RefCLIPScore": None,
                "per_image": {},
                "per_image_ref": {},
                "model_name": self.model_name,
            }

        clean_preds = [
            normalize_vietnamese_text(preds.get(k, ""), lowercase=True, keep_punct=False)
            for k in keys
        ]
        non_empty_indices = [i for i, txt in enumerate(clean_preds) if txt]

        cos_vals = np.zeros(len(keys), dtype=np.float64)
        pred_embs = np.zeros((len(keys), self.embedder.dim), dtype=np.float32)
        if non_empty_indices:
            enc_non_empty = self._encode_texts_batched([clean_preds[i] for i in non_empty_indices])
            img_non_empty = np.stack([self._image_cache[keys[i]] for i in non_empty_indices], axis=0)
            cos_non_empty = np.sum(img_non_empty * enc_non_empty, axis=-1).astype(np.float64)
            for local_i, orig_i in enumerate(non_empty_indices):
                pred_embs[orig_i] = enc_non_empty[local_i]
                cos_vals[orig_i] = cos_non_empty[local_i]

        clip_scores = 100.0 * self.weight * np.maximum(cos_vals, 0.0)
        per_image = {k: round(float(sc), 4) for k, sc in zip(keys, clip_scores, strict=True)}

        ref_mean: float | None = None
        per_image_ref: dict[str, float] = {}
        if refs is not None:
            self._ensure_ref_embeddings(refs)
            ref_list: list[float] = []
            for idx, k in enumerate(keys):
                if not clean_preds[idx]:
                    rc = 0.0
                else:
                    r_mat = self._ref_text_cache.get(k)
                    cs = float(clip_scores[idx])
                    if r_mat is None or r_mat.shape[0] == 0:
                        rc = cs
                    else:
                        txt_sims = r_mat @ pred_embs[idx]
                        ref_s = 100.0 * max(0.0, float(np.max(txt_sims)))
                        rc = (2.0 * cs * ref_s / (cs + ref_s)) if (cs + ref_s) > 1e-12 else 0.0
                per_image_ref[k] = round(rc, 4)
                ref_list.append(rc)
            ref_mean = round(float(np.mean(ref_list)), 2) if ref_list else None

        return {
            "CLIPScore": round(float(np.mean(clip_scores)), 2),
            "CLIPCosine": round(100.0 * float(np.mean(cos_vals)), 2),
            "RefCLIPScore": ref_mean,
            "per_image": per_image,
            "per_image_ref": per_image_ref,
            "model_name": self.model_name,
        }


def compute_clipscore(
    preds: Mapping[str, str],
    image_paths: Mapping[str, str | Path],
    refs: Mapping[str, Sequence[str]] | None = None,
    scorer: MultilingualCLIPScorer | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Functional convenience wrapper around MultilingualCLIPScorer."""
    sc = scorer if scorer is not None else MultilingualCLIPScorer(**kwargs)
    return sc.score(preds=preds, image_paths=image_paths, refs=refs)


def _greedy_token_bertscore(cand_vecs: np.ndarray, ref_vecs: np.ndarray) -> tuple[float, float, float]:
    """Compute exact token-level greedy-matching BERTScore (Precision, Recall, F1) in [0, 1]."""
    if cand_vecs.ndim != 2 or ref_vecs.ndim != 2 or cand_vecs.shape[0] == 0 or ref_vecs.shape[0] == 0:
        return 0.0, 0.0, 0.0
    sim = torch.matmul(
        torch.from_numpy(np.ascontiguousarray(cand_vecs, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(ref_vecs, dtype=np.float32)).T,
    ).numpy()  # (L_cand, L_ref)
    precision = max(0.0, min(1.0, float(np.mean(np.max(sim, axis=1)))))
    recall = max(0.0, min(1.0, float(np.mean(np.max(sim, axis=0)))))
    if precision <= 1e-12 or recall <= 1e-12:
        return precision, recall, 0.0
    f1 = 2.0 * precision * recall / (precision + recall)
    return precision, recall, f1


def _is_gated_or_auth_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    name = type(exc).__name__.lower()
    return (
        "gated" in name
        or "gated" in msg
        or "401" in msg
        or "403" in msg
        or "cannot access" in msg
    )


class PhoBERTScorer:
    """Token-level Vietnamese BERTScore powered by PhoBERT with mandatory `pyvi` segmentation.

    Supports dependency injection via `token_embed_fn` for fast deterministic offline unit tests.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_PHOBERT_MODEL,
        *,
        device: str = "auto",
        batch_size: int = 32,
        max_length: int = 128,
        layer: int = -1,
        local_files_only: bool = False,
        token_embed_fn: Callable[[list[str]], list[np.ndarray]] | None = None,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(8, int(max_length))
        self.layer = int(layer)
        self.device = get_device(device)
        self._token_embed_fn = token_embed_fn
        self._tokenizer: Any = None
        self._model: Any = None
        self._ref_cache: dict[str, list[np.ndarray]] = {}
        self.model_name = model_name

        if token_embed_fn is not None:
            self.model_name = f"custom:{model_name}"
            return

        from transformers import AutoModel, AutoTokenizer

        candidates = [model_name] + [m for m in PHOBERT_FALLBACK_MODELS if m != model_name]
        last_err: Exception | None = None
        for idx, cand in enumerate(candidates):
            try:
                tok = AutoTokenizer.from_pretrained(cand, local_files_only=local_files_only)
                mdl = (
                    AutoModel.from_pretrained(cand, local_files_only=local_files_only)
                    .to(self.device)
                    .eval()
                )
                self._tokenizer = tok
                self._model = mdl
                self.model_name = cand
                if idx > 0:
                    logger.warning(
                        "Requested PhoBERT model '%s' was unavailable/gated; using ungated PhoBERT backbone '%s'.",
                        model_name,
                        cand,
                    )
                return
            except Exception as exc:
                last_err = exc
                if idx + 1 < len(candidates):
                    reason = "gated/auth" if _is_gated_or_auth_error(exc) else type(exc).__name__
                    logger.warning(
                        "PhoBERT repo '%s' unavailable (%s); trying fallback '%s'.",
                        cand,
                        reason,
                        candidates[idx + 1],
                    )
                    continue
        raise RuntimeError(f"Failed to load PhoBERT encoder '{model_name}': {last_err}") from last_err

    def _preprocess_vi(self, text: str) -> str:
        """Apply canonical Vietnamese NFC cleanup + mandatory PhoBERT word segmentation."""
        clean = normalize_vietnamese_text(text, lowercase=True, keep_punct=False)
        if not clean:
            return ""
        return segment_vietnamese_words(clean)

    def _autocast(self):
        use_amp, dtype, _ = resolve_amp_dtype(self.device, "auto")
        if use_amp and dtype is not None:
            return torch.amp.autocast("cuda", dtype=dtype)
        return torch.amp.autocast("cpu", enabled=False)

    @torch.no_grad()
    def encode_token_embeddings(self, texts: list[str]) -> list[np.ndarray]:
        """Return a list of L2-normalized token embedding matrices (L_i, D) per input sentence."""
        segmented = [self._preprocess_vi(t) for t in texts]
        if self._token_embed_fn is not None:
            raw_list = self._token_embed_fn(segmented)
            return [_l2_normalize_rows(np.asarray(m, dtype=np.float32)) if len(m) else np.zeros((0, 1), dtype=np.float32) for m in raw_list]

        assert self._tokenizer is not None and self._model is not None
        out_vecs: list[np.ndarray] = []
        # Exclude only boundary/padding special tokens (preserve <unk> as a real content token)
        special_ids: set[int] = {
            int(tid)
            for attr in ("cls_token_id", "sep_token_id", "bos_token_id", "eos_token_id", "pad_token_id")
            if (tid := getattr(self._tokenizer, attr, None)) is not None
        }

        for start in range(0, len(segmented), self.batch_size):
            batch_txt = segmented[start : start + self.batch_size]
            non_empty_indices = [i for i, t in enumerate(batch_txt) if t.strip()]
            batch_results: list[np.ndarray] = [np.zeros((0, 1), dtype=np.float32) for _ in batch_txt]
            if not non_empty_indices:
                out_vecs.extend(batch_results)
                continue

            sub_texts = [batch_txt[i] for i in non_empty_indices]
            enc = self._tokenizer(
                sub_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            with self._autocast():
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=(self.layer != -1),
                )
            if self.layer == -1:
                hidden = outputs.last_hidden_state.float()
            else:
                hidden = outputs.hidden_states[self.layer].float()
            hidden = F.normalize(hidden, dim=-1).cpu().numpy()
            ids_np = input_ids.cpu().numpy()
            mask_np = attention_mask.cpu().numpy()

            for local_i, orig_i in enumerate(non_empty_indices):
                keep = [
                    pos
                    for pos in range(ids_np.shape[1])
                    if int(mask_np[local_i, pos]) == 1 and int(ids_np[local_i, pos]) not in special_ids
                ]
                if keep:
                    batch_results[orig_i] = hidden[local_i, keep, :].astype(np.float32)
                else:
                    # Fallback to all attended tokens if sentence consisted only of special tokens
                    att = [pos for pos in range(ids_np.shape[1]) if int(mask_np[local_i, pos]) == 1]
                    batch_results[orig_i] = hidden[local_i, att, :].astype(np.float32) if att else np.zeros((0, hidden.shape[-1]), dtype=np.float32)
            out_vecs.extend(batch_results)
        return out_vecs

    def _ensure_refs(self, refs: Mapping[str, Sequence[str]]) -> None:
        missing = [k for k in sorted(refs.keys()) if k not in self._ref_cache]
        if not missing:
            return
        flat: list[str] = []
        slices: list[tuple[str, int, int]] = []
        for k in missing:
            r_list = list(refs[k])
            s_i = len(flat)
            flat.extend(r_list)
            slices.append((k, s_i, len(flat)))
        all_vecs = self.encode_token_embeddings(flat)
        for k, s_i, e_i in slices:
            self._ref_cache[k] = all_vecs[s_i:e_i]

    def score(
        self,
        preds: Mapping[str, str],
        refs: Mapping[str, Sequence[str]],
    ) -> dict[str, Any]:
        """Compute multi-reference PhoBERT BERTScore (P/R/F1 on 0..100 scale + per-image F1)."""
        keys = sorted(refs.keys())
        if not keys:
            return {
                "BERTScore-P": 0.0,
                "BERTScore-R": 0.0,
                "BERTScore-F1": 0.0,
                "per_image_f1": {},
                "model_name": self.model_name,
            }

        self._ensure_refs(refs)
        cand_vecs = self.encode_token_embeddings([preds.get(k, "") for k in keys])

        p_list: list[float] = []
        r_list: list[float] = []
        f1_list: list[float] = []
        per_image_f1: dict[str, float] = {}

        for k, c_vec in zip(keys, cand_vecs, strict=True):
            best_p, best_r, best_f1 = 0.0, 0.0, 0.0
            for r_vec in self._ref_cache.get(k, []):
                p_val, r_val, f1_val = _greedy_token_bertscore(c_vec, r_vec)
                if f1_val > best_f1:
                    best_p, best_r, best_f1 = p_val, r_val, f1_val
            p_list.append(100.0 * best_p)
            r_list.append(100.0 * best_r)
            f1_list.append(100.0 * best_f1)
            per_image_f1[k] = round(100.0 * best_f1, 4)

        return {
            "BERTScore-P": round(float(np.mean(p_list)), 2),
            "BERTScore-R": round(float(np.mean(r_list)), 2),
            "BERTScore-F1": round(float(np.mean(f1_list)), 2),
            "per_image_f1": per_image_f1,
            "model_name": self.model_name,
        }


def compute_phobert_bertscore(
    preds: Mapping[str, str],
    refs: Mapping[str, Sequence[str]],
    scorer: PhoBERTScorer | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Functional convenience wrapper around PhoBERTScorer."""
    sc = scorer if scorer is not None else PhoBERTScorer(**kwargs)
    return sc.score(preds=preds, refs=refs)
