"""
Pluggable scorers for adversarial-decoding-style reranking and beam search.

A scorer takes a list of decoded candidate strings (length B*K) and a `context`
dict carrying any tensors it needs (already broadcast to B*K rows where
appropriate). It returns a (B*K,) float tensor of higher-is-better scores.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from src.inversion_utils import mean_pool


class BaseScorer:
    name: str = "base"

    def score(self, candidate_texts: List[str], context: Dict[str, Any]) -> torch.Tensor:
        raise NotImplementedError


class LMSequenceScorer(BaseScorer):
    """
    Pulls HF generate() length-normalized log-prob from
    `context['lm_sequence_scores']` (shape (B*K,)).
    """
    name = "lm"

    def score(self, candidate_texts, context):
        return context["lm_sequence_scores"].float()


class T5EncoderCosineScorer(BaseScorer):
    """
    Re-encode each candidate via the trained T5 encoder + mean-pool, compare
    by cosine similarity to context['target_t5_pooled'] (shape (B*K, D)).

    Use case: Approach 1 self-rerank where the target lives in T5 encoder
    space (= W . CLIP_image).
    """
    name = "t5_cos"

    def __init__(self, t5_encoder, tokenizer, max_length: int, device):
        self.encoder = t5_encoder
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = device

    @torch.no_grad()
    def score(self, candidate_texts, context):
        tokens = self.tokenizer(
            candidate_texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        was_train = self.encoder.training
        self.encoder.eval()
        try:
            hidden = self.encoder(
                input_ids=tokens["input_ids"],
                attention_mask=tokens["attention_mask"],
            ).last_hidden_state
        finally:
            self.encoder.train(was_train)
        cand = mean_pool(hidden, tokens["attention_mask"])
        cand = F.normalize(cand.float(), p=2, dim=1, eps=1e-6)

        target = context["target_t5_pooled"].to(cand.device).float()
        target = F.normalize(target, p=2, dim=1, eps=1e-6)
        return F.cosine_similarity(cand, target, dim=1)


class CLIPTextCosineScorer(BaseScorer):
    """
    Re-encode each candidate via CLIP text tower + text_projection + L2 norm,
    compare by cosine similarity to context['target_clip_image']
    (shape (B*K, D), already normalized — i.e. visual_projection(pooler) +
    L2 norm).

    Use case: any pipeline that wants to ground generation in CLIP joint
    image/text space.
    """
    name = "clip_cos"

    # CLIP's text tower hard-caps at 77 tokens.
    CLIP_MAX_LEN = 77

    def __init__(
        self,
        clip_text_encoder,
        clip_tokenizer,
        text_projection,
        device,
        max_length: Optional[int] = None,
    ):
        self.text_encoder = clip_text_encoder
        self.tokenizer = clip_tokenizer
        self.projection = text_projection
        self.device = device
        self.max_length = min(max_length or self.CLIP_MAX_LEN, self.CLIP_MAX_LEN)

    @torch.no_grad()
    def score(self, candidate_texts, context):
        # CLIP tokenizer chokes on empty strings; substitute a single space.
        texts = [t if t.strip() else " " for t in candidate_texts]
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        was_train = self.text_encoder.training
        self.text_encoder.eval()
        try:
            outputs = self.text_encoder(
                input_ids=tokens["input_ids"],
                attention_mask=tokens["attention_mask"],
            )
        finally:
            self.text_encoder.train(was_train)
        proj = self.projection(outputs.pooler_output)
        cand = F.normalize(proj.float(), p=2, dim=1, eps=1e-6)

        target = context["target_clip_image"].to(cand.device).float()
        target = F.normalize(target, p=2, dim=1, eps=1e-6)
        return F.cosine_similarity(cand, target, dim=1)


class CombinedScorer:
    """
    Weighted sum of (scorer, weight, optional bound) — mirrors the
    `CombinedScorer` from collinzrj/adversarial_decoding, adapted to the
    text-rerank setting where each candidate is scored independently.

    Each per-candidate raw score is optionally clamped to its bound (lo, hi)
    before being multiplied by the weight and summed.
    """

    def __init__(
        self,
        scorers: List[BaseScorer],
        weights: Optional[List[float]] = None,
        bounds: Optional[List[Optional[Tuple[float, float]]]] = None,
    ):
        if not scorers:
            raise ValueError("CombinedScorer needs at least one scorer.")
        n = len(scorers)
        self.scorers = list(scorers)
        self.weights = list(weights) if weights is not None else [1.0] * n
        self.bounds = list(bounds) if bounds is not None else [None] * n
        if len(self.weights) != n or len(self.bounds) != n:
            raise ValueError(
                f"weights/bounds length must match scorers ({n}); "
                f"got weights={len(self.weights)}, bounds={len(self.bounds)}"
            )

    def score(
        self,
        candidate_texts: List[str],
        context: Dict[str, Any],
        breakdown: bool = False,
    ):
        per_scorer = [sc.score(candidate_texts, context) for sc in self.scorers]
        device = per_scorer[0].device
        total = torch.zeros_like(per_scorer[0], device=device)
        for raw, w, bnd in zip(per_scorer, self.weights, self.bounds):
            v = raw.to(device)
            if bnd is not None:
                lo, hi = bnd
                v = v.clamp(min=lo, max=hi)
            total = total + w * v
        if breakdown:
            return total, {sc.name: per_scorer[i].detach().cpu()
                           for i, sc in enumerate(self.scorers)}
        return total

    def describe(self) -> str:
        parts = []
        for sc, w, b in zip(self.scorers, self.weights, self.bounds):
            bstr = f"@{b}" if b is not None else ""
            parts.append(f"{sc.name}*{w:g}{bstr}")
        return "+".join(parts)
