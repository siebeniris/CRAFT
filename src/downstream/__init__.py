"""Downstream-utility tasks for embedding-defense evaluation.

Pairs with src/defenses/. The defense is applied to the *image* embedding
before the downstream metric is computed; text embeddings stay clean (the
threat model is image-side embedding leakage). Privacy (inversion BLEU
drop) and utility (retrieval R@K, classification accuracy) sweep over the
SAME (defense, parameter) cells, so the two halves of the privacy-utility
plot are aligned.

Tasks:
  - retrieval (image-text)         : COCO 5K, Flickr30K        — R@1/5/10
  - classification (zero-shot CLIP): ROCOv2 modality           — top-1 accuracy

The CLI entry is `python -m src.downstream.eval_downstream --task ...`.
"""

from .retrieval import compute_retrieval_metrics
from .classification import compute_classification_metrics

__all__ = ["compute_retrieval_metrics", "compute_classification_metrics"]
