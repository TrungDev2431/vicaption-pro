"""Unified decoding strategies: Greedy, Beam Search (with n-gram blocking), Nucleus, CLIP-Rerank."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vicaption.contracts.interfaces import BaseCaptionDecoder
from vicaption.contracts.types import BOS_ID, EOS_ID, EncoderOutput


@dataclass
class DecodedCandidate:
    """Single decoded hypothesis with log-probability and per-step spatial attention."""

    token_ids: list[int]
    log_prob: float
    attn_steps: list[torch.Tensor]  # each: (N_patches,) on CPU
    clip_score: float = 0.0
    combined_score: float = 0.0


def _banned_ngram_tokens(seq: list[int], n: int) -> set[int]:
    if n <= 0 or len(seq) < n - 1:
        return set()
    if n == 1:
        return set(seq)
    prefix = tuple(seq[-(n - 1) :])
    banned: set[int] = set()
    for i in range(len(seq) - n + 1):
        if tuple(seq[i : i + n - 1]) == prefix:
            banned.add(seq[i + n - 1])
    return banned


def _slice_encoder_output(enc_out: EncoderOutput, idx: int) -> EncoderOutput:
    return EncoderOutput(
        grid_features=enc_out.grid_features[idx : idx + 1],
        global_feature=enc_out.global_feature[idx : idx + 1],
        spatial_hw=enc_out.spatial_hw,
    )


@torch.no_grad()
def greedy_decode(
    decoder: BaseCaptionDecoder,
    encoder_out: EncoderOutput,
    max_len: int = 28,
    bos_id: int = BOS_ID,
    eos_id: int = EOS_ID,
    no_repeat_ngram_size: int = 3,
    return_attn: bool = True,
) -> list[DecodedCandidate]:
    """Batch greedy decoding with optional no-repeat n-gram blocking."""
    bsz = encoder_out.grid_features.size(0)
    device = encoder_out.grid_features.device
    state = decoder.init_state(encoder_out)
    prev_tok = torch.full((bsz,), bos_id, dtype=torch.long, device=device)

    seqs: list[list[int]] = [[] for _ in range(bsz)]
    attns: list[list[torch.Tensor]] = [[] for _ in range(bsz)]
    log_probs = [0.0 for _ in range(bsz)]
    finished = [False for _ in range(bsz)]

    for _ in range(max_len):
        logits_t, state, alpha_t = decoder.step(
            prev_tok, state, encoder_out, return_attn_weights=return_attn
        )
        lp_t = F.log_softmax(logits_t.float(), dim=-1)
        if no_repeat_ngram_size > 0:
            for i in range(bsz):
                if not finished[i]:
                    banned = _banned_ngram_tokens(seqs[i], no_repeat_ngram_size)
                    if banned:
                        lp_t[i, list(banned)] = -1e9
        best_lp, best_tok = lp_t.max(dim=-1)
        tok_list = best_tok.cpu().tolist()
        lp_list = best_lp.cpu().tolist()
        alpha_cpu = alpha_t.detach().cpu() if return_attn else None

        for i in range(bsz):
            if finished[i]:
                continue
            tid = int(tok_list[i])
            if tid == eos_id:
                finished[i] = True
                continue
            seqs[i].append(tid)
            log_probs[i] += float(lp_list[i])
            if alpha_cpu is not None:
                attns[i].append(alpha_cpu[i])

        prev_tok = best_tok
        if all(finished):
            break

    return [
        DecodedCandidate(token_ids=seqs[i], log_prob=log_probs[i], attn_steps=attns[i])
        for i in range(bsz)
    ]


def _length_normalized_score(log_prob: float, length: int, alpha: float) -> float:
    denom = ((5.0 + float(max(1, length))) / 6.0) ** alpha
    return log_prob / denom


@torch.no_grad()
def beam_search_decode(
    decoder: BaseCaptionDecoder,
    encoder_out: EncoderOutput,
    beam_size: int = 3,
    max_len: int = 28,
    length_penalty: float = 0.7,
    no_repeat_ngram_size: int = 3,
    bos_id: int = BOS_ID,
    eos_id: int = EOS_ID,
    return_attn: bool = True,
) -> list[list[DecodedCandidate]]:
    """Beam search decoding returning top-B ranked candidates per image in the batch."""
    if beam_size <= 1:
        single = greedy_decode(
            decoder,
            encoder_out,
            max_len=max_len,
            bos_id=bos_id,
            eos_id=eos_id,
            no_repeat_ngram_size=no_repeat_ngram_size,
            return_attn=return_attn,
        )
        return [[c] for c in single]

    bsz = encoder_out.grid_features.size(0)
    device = encoder_out.grid_features.device
    all_results: list[list[DecodedCandidate]] = []

    for b_idx in range(bsz):
        single_enc = _slice_encoder_output(encoder_out, b_idx)
        init_state = decoder.init_state(single_enc)
        # Active beams: (token_ids, log_prob, prev_tok_tensor, state, attn_steps, finished)
        beams: list[tuple[list[int], float, int, object, list[torch.Tensor], bool]] = [
            ([], 0.0, bos_id, init_state, [], False)
        ]

        for _ in range(max_len):
            candidates: list[tuple[list[int], float, int, object, list[torch.Tensor], bool]] = []
            all_done = True
            for seq, lp, prev_tok_id, state, attn_list, done in beams:
                if done:
                    candidates.append((seq, lp, prev_tok_id, state, attn_list, True))
                    continue
                all_done = False
                prev_t = torch.tensor([prev_tok_id], dtype=torch.long, device=device)
                logits_t, next_state, alpha_t = decoder.step(
                    prev_t, state, single_enc, return_attn_weights=return_attn
                )
                log_probs = F.log_softmax(logits_t[0].float(), dim=-1)
                if no_repeat_ngram_size > 0:
                    banned = _banned_ngram_tokens(seq, no_repeat_ngram_size)
                    if banned:
                        log_probs[list(banned)] = -1e9
                k_top = min(beam_size, int(log_probs.numel()))
                top_lp, top_idx = torch.topk(log_probs, k=k_top)
                alpha_step = alpha_t[0].detach().cpu() if return_attn else None

                for rank in range(k_top):
                    tid = int(top_idx[rank].item())
                    new_lp = lp + float(top_lp[rank].item())
                    if tid == eos_id:
                        candidates.append((seq, new_lp, tid, next_state, attn_list, True))
                    else:
                        new_attn = [*attn_list, alpha_step] if alpha_step is not None else attn_list
                        candidates.append(([*seq, tid], new_lp, tid, next_state, new_attn, False))

            if all_done:
                break
            candidates.sort(
                key=lambda item: _length_normalized_score(item[1], len(item[0]), length_penalty),
                reverse=True,
            )
            beams = candidates[:beam_size]

        ranked = [
            DecodedCandidate(
                token_ids=seq,
                log_prob=lp,
                attn_steps=attn_list,
                combined_score=_length_normalized_score(lp, len(seq), length_penalty),
            )
            for seq, lp, _, _, attn_list, _ in beams
        ]
        all_results.append(ranked)
    return all_results


@torch.no_grad()
def nucleus_sample(
    decoder: BaseCaptionDecoder,
    encoder_out: EncoderOutput,
    max_len: int = 24,
    temperature: float = 0.9,
    top_p: float = 0.9,
    bos_id: int = BOS_ID,
    eos_id: int = EOS_ID,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample diverse captions using top-p (nucleus) filtering; returns (token_ids, log_probs)."""
    bsz = encoder_out.grid_features.size(0)
    device = encoder_out.grid_features.device
    state = decoder.init_state(encoder_out)
    prev_tok = torch.full((bsz,), bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)

    all_toks: list[torch.Tensor] = []
    all_lps: list[torch.Tensor] = []

    for _ in range(max_len):
        logits_t, state, _ = decoder.step(prev_tok, state, encoder_out, return_attn_weights=False)
        scaled = logits_t.float() / max(1e-4, temperature)
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)

        remove_mask = cum_probs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, -1e9)
        filtered_logits = torch.full_like(scaled, -1e9).scatter(-1, sorted_indices, sorted_logits)

        log_probs = F.log_softmax(filtered_logits, dim=-1)
        next_tok = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
        step_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)

        all_toks.append(next_tok)
        all_lps.append(step_lp * (~finished).float())
        finished = finished | (next_tok == eos_id)
        prev_tok = next_tok
        if finished.all():
            break

    return torch.stack(all_toks, dim=1), torch.stack(all_lps, dim=1)


def clip_rerank_candidates(
    image_embed: torch.Tensor,
    candidates: list[DecodedCandidate],
    decode_fn: Callable[[list[int]], str],
    text_embed_fn: Callable[[list[str]], torch.Tensor],
    beta: float = 0.35,
    alpha: float = 0.7,
) -> list[DecodedCandidate]:
    """Rerank beam candidates using joint LM log-prob + CLIP cosine similarity."""
    if not candidates:
        return candidates
    texts = [decode_fn(c.token_ids) for c in candidates]
    txt_embs = text_embed_fn(texts).float()  # (K, D), L2-normalized
    img_emb = F.normalize(image_embed.float().reshape(1, -1), dim=-1).to(txt_embs.device)
    sims = (txt_embs @ img_emb.T).squeeze(-1).detach().cpu().tolist()
    if isinstance(sims, float):
        sims = [sims]

    for cand, cos_sim in zip(candidates, sims, strict=True):
        cand.clip_score = float(cos_sim)
        lm_score = _length_normalized_score(cand.log_prob, len(cand.token_ids), alpha)
        cand.combined_score = (1.0 - beta) * lm_score + beta * (float(cos_sim) * 10.0)

    candidates.sort(key=lambda c: c.combined_score, reverse=True)
    return candidates


def cosine_to_confidence_pct(cos_sim: float) -> float:
    """Map CLIP cosine similarity heuristically to a user-friendly [0, 100] grounding badge."""
    # Typical cross-modal cosines fall in [0.0, 0.45] for CLIP or [-1, 1] for local embedder
    scaled = (cos_sim + 0.05) / 0.45 * 100.0
    return round(float(max(5.0, min(99.0, scaled))), 1)
