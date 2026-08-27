"""
N-best reranker.

Given the output of HuggingFace `generate(..., num_return_sequences=K,
return_dict_in_generate=True, output_scores=True)`, plus a CombinedScorer and
a context dict whose tensors are already broadcast to (B*K, ...), pick one
sequence per batch row.
"""
from __future__ import annotations

from typing import Any, Dict

import torch

from .scorers import CombinedScorer


def nbest_rerank(
    sequences: torch.Tensor,                # (B*K, L)
    batch_size: int,
    num_candidates: int,
    tokenizer,
    combined_scorer: CombinedScorer,
    context: Dict[str, Any],
    return_breakdown: bool = False,
) -> torch.Tensor:
    """
    Returns the chosen sequences with shape (B, L). If return_breakdown is
    True, also returns (per-candidate combined scores (B, K), per-scorer raw
    scores dict).
    """
    if sequences.size(0) != batch_size * num_candidates:
        raise ValueError(
            f"sequences.size(0)={sequences.size(0)} != B*K={batch_size*num_candidates}"
        )

    texts = tokenizer.batch_decode(sequences, skip_special_tokens=True)
    texts = [t.strip() for t in texts]

    if return_breakdown:
        scores, breakdown = combined_scorer.score(texts, context, breakdown=True)
    else:
        scores = combined_scorer.score(texts, context)

    scores_b = scores.reshape(batch_size, num_candidates)
    sequences_b = sequences.reshape(batch_size, num_candidates, -1)
    best = scores_b.argmax(dim=1)
    chosen = sequences_b[torch.arange(batch_size, device=sequences.device), best]

    if return_breakdown:
        breakdown_b = {k: v.reshape(batch_size, num_candidates) for k, v in breakdown.items()}
        return chosen, scores_b, breakdown_b
    return chosen


def broadcast_context(
    per_batch_tensors: Dict[str, torch.Tensor], num_candidates: int
) -> Dict[str, torch.Tensor]:
    """
    Convenience: take a dict of (B, ...) tensors and repeat_interleave each
    along dim 0 to (B*K, ...).
    """
    return {k: v.repeat_interleave(num_candidates, dim=0)
            for k, v in per_batch_tensors.items()}
