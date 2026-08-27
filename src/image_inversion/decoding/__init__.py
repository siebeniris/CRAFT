"""
Modular decoding utilities for ablating different scoring/reranking strategies.

Inspired by collinzrj/adversarial_decoding (CombinedScorer + step-level beam),
adapted for image-inversion: scorers operate on text candidates and consume a
context dict carrying modality-specific targets (T5 hidden, CLIP image emb).
"""

from .scorers import (
    BaseScorer,
    LMSequenceScorer,
    T5EncoderCosineScorer,
    CLIPTextCosineScorer,
    CombinedScorer,
)
from .rerank import nbest_rerank
from .beam_search import (
    adversarial_beam_search,
    make_t5_next_token_fn,
    make_causal_next_token_fn,
)

__all__ = [
    "BaseScorer",
    "LMSequenceScorer",
    "T5EncoderCosineScorer",
    "CLIPTextCosineScorer",
    "CombinedScorer",
    "nbest_rerank",
    "adversarial_beam_search",
    "make_t5_next_token_fn",
    "make_causal_next_token_fn",
]
