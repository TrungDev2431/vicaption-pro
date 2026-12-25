"""Training losses: LabelSmoothingXE, DoublyStochasticAttention, and MultiSampleSCST."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from vicaption.contracts.interfaces import BaseCaptionDecoder, BaseTokenizer
from vicaption.contracts.types import BOS_ID, EOS_ID, PAD_ID, EncoderOutput
from vicaption.evaluation.cider_fast import FastCiderD


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy loss with label smoothing ignoring PAD tokens."""

    def __init__(self, smoothing: float = 0.1, ignore_index: int = PAD_ID) -> None:
        super().__init__()
        self.smoothing = float(smoothing)
        self.ignore_index = int(ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (B, L, V), targets: (B, L)
        vocab = logits.size(-1)
        flat_logits = logits.reshape(-1, vocab)
        flat_targets = targets.reshape(-1)
        valid_mask = flat_targets != self.ignore_index
        if not valid_mask.any():
            return flat_logits.sum() * 0.0

        log_probs = F.log_softmax(flat_logits[valid_mask].float(), dim=-1)
        gold = flat_targets[valid_mask]
        nll = -log_probs.gather(dim=-1, index=gold.unsqueeze(-1)).squeeze(-1)
        if self.smoothing <= 0.0:
            return nll.mean()
        smooth_loss = -log_probs.mean(dim=-1)
        return ((1.0 - self.smoothing) * nll + self.smoothing * smooth_loss).mean()


class DoublyStochasticAttentionLoss(nn.Module):
    """Encourages spatial attention to cover all visual regions evenly across decoding steps."""

    def __init__(self, lambda_ds: float = 1.0) -> None:
        super().__init__()
        self.lambda_ds = float(lambda_ds)

    def forward(
        self,
        attn_weights: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # attn_weights: (B, L, N_patches)
        if self.lambda_ds <= 0.0:
            return attn_weights.sum() * 0.0
        w = attn_weights.float()
        if attention_mask is not None:
            mask = attention_mask.to(torch.float32).unsqueeze(-1)  # (B, L, 1)
            w = w * mask
        coverage = w.sum(dim=1)  # (B, N_patches)
        penalty = ((1.0 - coverage) ** 2).mean()
        return self.lambda_ds * penalty


class MultiSampleSCSTLoss(nn.Module):
    """Variance-reduced Multi-Sample Self-Critical Sequence Training (CIDEr-D + XE anchor).

    Samples K independent captions per image, uses leave-one-out mean CIDEr-D as baseline b^(k),
    and mixes in a small Cross-Entropy fluency anchor to prevent repetition/collapse.
    """

    def __init__(
        self,
        cider_scorer: FastCiderD,
        tokenizer: BaseTokenizer,
        num_samples: int = 5,
        temperature: float = 1.0,
        max_len: int = 24,
        xe_anchor_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.cider_scorer = cider_scorer
        self.tokenizer = tokenizer
        self.num_samples = max(2, int(num_samples))
        self.temperature = float(temperature)
        self.max_len = int(max_len)
        self.xe_anchor_weight = float(xe_anchor_weight)
        self.xe_loss = LabelSmoothingCrossEntropy(smoothing=0.0, ignore_index=PAD_ID)

    def forward(
        self,
        decoder: BaseCaptionDecoder,
        encoder_out: EncoderOutput,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        raw_captions: list[list[str]],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = encoder_out.grid_features.size(0)
        device = encoder_out.grid_features.device
        k_samples = self.num_samples

        # Repeat encoder output K times along batch dimension
        rep_enc = EncoderOutput(
            grid_features=encoder_out.grid_features.repeat_interleave(k_samples, dim=0),
            global_feature=encoder_out.global_feature.repeat_interleave(k_samples, dim=0),
            spatial_hw=encoder_out.spatial_hw,
        )

        # Sample K sequences autoregressively with gradients kept on log_probs
        state = decoder.init_state(rep_enc)
        prev_tok = torch.full((bsz * k_samples,), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros((bsz * k_samples,), dtype=torch.bool, device=device)

        sampled_ids: list[torch.Tensor] = []
        seq_log_probs = torch.zeros((bsz * k_samples,), dtype=torch.float32, device=device)
        seq_lengths = torch.zeros((bsz * k_samples,), dtype=torch.float32, device=device)

        for _ in range(self.max_len):
            logits_t, state, _ = decoder.step(prev_tok, state, rep_enc, return_attn_weights=False)
            # Clamp & sanitize logits for FP16 T4/P100 numerical stability before multinomial sampling
            scaled_logits = torch.nan_to_num(
                logits_t.float() / max(1e-4, self.temperature),
                nan=0.0,
                posinf=30.0,
                neginf=-30.0,
            ).clamp(-30.0, 30.0)
            log_probs_t = F.log_softmax(scaled_logits, dim=-1)
            probs_t = F.softmax(scaled_logits, dim=-1).clamp_min(1e-8)
            probs_t = probs_t / probs_t.sum(dim=-1, keepdim=True)
            next_tok = torch.multinomial(probs_t, num_samples=1).squeeze(-1)

            chosen_lp = log_probs_t.gather(dim=-1, index=next_tok.unsqueeze(-1)).squeeze(-1)
            active = (~finished).to(torch.float32)
            seq_log_probs = seq_log_probs + chosen_lp * active
            seq_lengths = seq_lengths + active

            sampled_ids.append(next_tok)
            finished = finished | (next_tok == EOS_ID)
            prev_tok = next_tok
            if finished.all():
                break

        tokens_mat = torch.stack(sampled_ids, dim=1)  # (B*K, T)
        rewards = torch.zeros((bsz, k_samples), dtype=torch.float32, device=device)

        for i in range(bsz):
            refs = raw_captions[i]
            for k in range(k_samples):
                row_ids = tokens_mat[i * k_samples + k].detach().cpu().tolist()
                hyp_text = self.tokenizer.decode(row_ids, skip_special_tokens=True)
                r = self.cider_scorer.score_single(hyp_text, refs, use_corpus_idf=True)
                rewards[i, k] = r

        # Leave-one-out baseline: b^(k) = mean_{j != k} r^(j)
        reward_sum = rewards.sum(dim=1, keepdim=True)
        baselines = (reward_sum - rewards) / float(k_samples - 1)
        advantages = (rewards - baselines).detach()  # (B, K)

        # Length-normalized sequence log-prob avoids overly short rewards
        norm_log_probs = (seq_log_probs / seq_lengths.clamp_min(1.0)).view(bsz, k_samples)
        scst_loss = -(advantages * norm_log_probs).mean()

        # Fluency XE anchor loss on ground-truth caption
        anchor_loss = torch.zeros((), device=device)
        if self.xe_anchor_weight > 0.0:
            dec_out = decoder(encoder_out, input_ids)
            anchor_loss = self.xe_loss(dec_out.logits, target_ids)

        total_loss = scst_loss + self.xe_anchor_weight * anchor_loss
        stats = {
            "scst_loss": float(scst_loss.detach().cpu().item()),
            "xe_anchor": float(anchor_loss.detach().cpu().item()),
            "mean_cider_reward": float(rewards.mean().detach().cpu().item()),
            "mean_abs_adv": float(advantages.abs().mean().detach().cpu().item()),
        }
        return total_loss, stats
