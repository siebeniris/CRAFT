"""
Instance-level latent refinement for Approach 1 (CLIP-image -> T5-text).

Idea: W * CLIP(image) is noisy and often falls off the manifold of real T5
pooled embeddings. We can iteratively pull it back by alternating decode and
T5 re-encode:

    z_0 = W * CLIP(image)
    for t in 0..T:
        text_t  = decode(z_t)
        y_t     = T5_encoder_pool(text_t)         # "clean" manifold point
        z_{t+1} = alpha_t * z_0 + (1 - alpha_t) * y_t

Best caption is selected by CLIP-text-cosine to the image embedding. We
keep the running argmax so a noisy iteration can never make the result
worse than the initial decode.

This is a pure function over (decode_fn, t5_encode_fn, clip_score_fn). It is
called from AlignedDecoderInverter — see aligned_eval.py.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import torch
import torch.nn.functional as F


def _safe_pad_stack(seqs: List[torch.Tensor], pad_id: int) -> torch.Tensor:
    """Right-pad a list of 1D LongTensors to a single 2D tensor."""
    if not seqs:
        return torch.empty(0, 0, dtype=torch.long)
    max_len = max(s.size(0) for s in seqs)
    out = torch.full(
        (len(seqs), max_len), pad_id, dtype=torch.long, device=seqs[0].device
    )
    for i, s in enumerate(seqs):
        out[i, : s.size(0)] = s
    return out


@torch.no_grad()
def latent_refine_generate(
    *,
    z0: torch.Tensor,                                # (B, D_text) initial W*CLIP(image)
    clip_image_emb: torch.Tensor,                    # (B, D_clip) for scoring
    decode_from_pooled: Callable[[torch.Tensor], torch.Tensor],
    t5_pool_text: Callable[[torch.Tensor], torch.Tensor],
    clip_score_text: Callable[[torch.Tensor], torch.Tensor],
    pad_token_id: int,
    max_iters: int = 3,
    alpha_schedule: Optional[Sequence[float]] = None,
    early_stop_no_improve: bool = True,
) -> torch.Tensor:
    """
    Run T iterations of latent refinement and return the best decoded
    sequence (right-padded LongTensor of shape (B, L_max)) per example.

    Args:
        z0: image-projected latent in T5 pooled space.
        clip_image_emb: target CLIP image embedding (already L2-normalized).
        decode_from_pooled(z) -> sequences (B, L). Must return a LongTensor.
        t5_pool_text(seqs) -> (B, D_text). Re-encodes decoded text through T5.
        clip_score_text(seqs) -> (B,). CLIP-text cosine to clip_image_emb.
            Should return higher = better.
        pad_token_id: tokenizer pad id, for padding the running best buffer.
        max_iters: number of refinement steps (>=1).
        alpha_schedule: blend weights for z_0 vs y_t. If None, defaults to
            linspace(1.0 -> 0.5) over max_iters. Length is clipped/padded to
            max_iters.
        early_stop_no_improve: if True, stop iterating once a full step
            produces no improvement on any example.
    """
    if max_iters < 1:
        raise ValueError("max_iters must be >= 1")

    if alpha_schedule is None:
        alpha_schedule = torch.linspace(1.0, 0.5, max_iters).tolist()
    alpha_schedule = list(alpha_schedule)
    if len(alpha_schedule) < max_iters:
        alpha_schedule = alpha_schedule + [alpha_schedule[-1]] * (max_iters - len(alpha_schedule))

    z_t = z0
    # First decode at iteration 0 (alpha=1.0 effectively — we use z0 itself).
    seqs_t = decode_from_pooled(z_t)
    scores_t = clip_score_text(seqs_t)

    best_seqs: List[torch.Tensor] = [seqs_t[i].clone() for i in range(seqs_t.size(0))]
    best_scores = scores_t.clone()

    for t in range(max_iters):
        alpha = float(alpha_schedule[t])
        y_t = t5_pool_text(seqs_t)
        # Blend toward T5 manifold while staying anchored to z0 by `alpha`.
        z_t = alpha * z0 + (1.0 - alpha) * y_t
        seqs_t = decode_from_pooled(z_t)
        scores_t = clip_score_text(seqs_t)

        improved = scores_t > best_scores
        for i in range(seqs_t.size(0)):
            if bool(improved[i]):
                best_seqs[i] = seqs_t[i].clone()
        best_scores = torch.where(improved, scores_t, best_scores)

        if early_stop_no_improve and not bool(improved.any()):
            break

    return _safe_pad_stack(best_seqs, pad_id=pad_token_id)
