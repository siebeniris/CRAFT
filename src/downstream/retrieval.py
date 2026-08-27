"""Image-text retrieval R@1/R@5/R@10 (COCO 5K, Flickr30K).

Standard CLIP retrieval protocol (Radford et al. 2021): for each image,
its 5 ground-truth captions are positives; for each caption, the source
image is the single positive. R@K counts how often a positive ends up in
the top-K of the cosine-similarity matrix.

Dataset shape expected (from a JSON file):
    {
        "image_id_1": {
            "image": "relative/or/absolute/path/to/img.jpg",
            "captions": ["cap1", "cap2", ...],
        },
        ...
    }

This is the same per-image structure prep_rocov2.py (and similar prep
scripts) write under data/<dataset>/{train,val}_dict.json — so swapping
datasets is a single --pairs_json flag.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional

import torch
from PIL import Image

from ._embeds import CLIPDefenseEmbedder


def load_pairs(pairs_json: str, image_root: str,
               num_images: Optional[int] = None,
               captions_per_image: Optional[int] = 5):
    """Return (images: list[PIL], captions_flat: list[str], img_to_caps: list[list[int]]).

    img_to_caps[i] = indices in captions_flat that belong to image i.
    """
    with open(pairs_json, "r") as f:
        data = json.load(f)

    items = list(data.items())
    if num_images is not None:
        items = items[:num_images]

    images: List[Image.Image] = []
    captions_flat: List[str] = []
    img_to_caps: List[List[int]] = []
    cap_idx = 0
    for _img_id, item in items:
        img_path = item["image"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(image_root, img_path)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise FileNotFoundError(f"failed to open {img_path}: {e}")
        caps = item.get("captions") or item.get("caption")
        if isinstance(caps, str):
            caps = [caps]
        if captions_per_image is not None:
            caps = caps[:captions_per_image]
        if not caps:
            continue
        images.append(img)
        cap_indices = list(range(cap_idx, cap_idx + len(caps)))
        captions_flat.extend(caps)
        img_to_caps.append(cap_indices)
        cap_idx += len(caps)

    return images, captions_flat, img_to_caps


def _dcg(rels: List[float], k: int) -> float:
    """Standard DCG = sum_{i=0..k-1} rel_i / log2(i + 2)."""
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))


def _ndcg_at_k(rels: List[float], n_positives: int, k: int) -> float:
    if n_positives <= 0:
        return 0.0
    dcg = _dcg(rels, k)
    ideal_rels = [1.0] * min(n_positives, k) + [0.0] * max(0, k - n_positives)
    idcg = _dcg(ideal_rels, k)
    return dcg / idcg if idcg > 0 else 0.0


def compute_retrieval_metrics(image_emb: torch.Tensor,
                              text_emb: torch.Tensor,
                              img_to_caps: List[List[int]],
                              ks=(1, 5, 10)) -> Dict[str, float]:
    """Compute image-text retrieval metrics from L2-normalized embeddings.

    image_emb: (N_img, D)
    text_emb:  (N_txt, D)
    img_to_caps[i] = list of caption indices belonging to image i.

    Reports R@K, NDCG@K, MRR for both i2t and t2i directions.
      - i2t multi-positive (each image has multiple ground-truth captions):
        NDCG and MRR are computed against the SET of positive captions.
      - t2i has a single positive (the source image of the caption);
        NDCG@K reduces to a log-discounted indicator and MRR is the standard
        mean reciprocal rank.
    """
    n_img = image_emb.shape[0]
    n_txt = text_emb.shape[0]
    assert sum(len(c) for c in img_to_caps) == n_txt, \
        f"img_to_caps spans {sum(len(c) for c in img_to_caps)} captions but "\
        f"text_emb has {n_txt}"

    sim = image_emb @ text_emb.T   # (N_img, N_txt)
    sim_T = sim.T                  # (N_txt, N_img)
    max_k = max(ks)

    cap_to_img = [0] * n_txt
    for img_i, caps in enumerate(img_to_caps):
        for c in caps:
            cap_to_img[c] = img_i

    metrics: Dict[str, float] = {}

    # ---- i2t: rank all captions for each image ---------------------------
    i2t_full_rank = sim.argsort(dim=1, descending=True)  # (N_img, N_txt)
    i2t_top_max = i2t_full_rank[:, :max_k]
    for k in ks:
        hits = 0
        ndcg_sum = 0.0
        for i in range(n_img):
            positives = set(img_to_caps[i])
            top_k = i2t_top_max[i, :k].tolist()
            if any(c in positives for c in top_k):
                hits += 1
            rels = [1.0 if c in positives else 0.0 for c in top_k]
            ndcg_sum += _ndcg_at_k(rels, len(positives), k)
        metrics[f"i2t_R@{k}"] = 100.0 * hits / n_img
        metrics[f"i2t_NDCG@{k}"] = 100.0 * ndcg_sum / n_img

    # i2t MRR: rank of FIRST positive caption.
    mrr_sum = 0.0
    for i in range(n_img):
        positives = set(img_to_caps[i])
        for r, idx in enumerate(i2t_full_rank[i].tolist()):
            if idx in positives:
                mrr_sum += 1.0 / (r + 1)
                break
    metrics["i2t_MRR"] = 100.0 * mrr_sum / n_img

    # ---- t2i: rank all images for each caption ---------------------------
    t2i_full_rank = sim_T.argsort(dim=1, descending=True)  # (N_txt, N_img)
    t2i_top_max = t2i_full_rank[:, :max_k]
    for k in ks:
        hits = 0
        ndcg_sum = 0.0
        for c in range(n_txt):
            top_k = t2i_top_max[c, :k].tolist()
            target = cap_to_img[c]
            if target in top_k:
                hits += 1
            rels = [1.0 if x == target else 0.0 for x in top_k]
            ndcg_sum += _ndcg_at_k(rels, 1, k)
        metrics[f"t2i_R@{k}"] = 100.0 * hits / n_txt
        metrics[f"t2i_NDCG@{k}"] = 100.0 * ndcg_sum / n_txt

    # t2i MRR.
    mrr_sum = 0.0
    for c in range(n_txt):
        ranking = t2i_full_rank[c].tolist()
        rank_pos = ranking.index(cap_to_img[c]) + 1
        mrr_sum += 1.0 / rank_pos
    metrics["t2i_MRR"] = 100.0 * mrr_sum / n_txt

    # ---- Means across directions ----------------------------------------
    for k in ks:
        metrics[f"mean_R@{k}"] = (metrics[f"i2t_R@{k}"] + metrics[f"t2i_R@{k}"]) / 2.0
        metrics[f"mean_NDCG@{k}"] = (metrics[f"i2t_NDCG@{k}"] + metrics[f"t2i_NDCG@{k}"]) / 2.0
    metrics["mean_MRR"] = (metrics["i2t_MRR"] + metrics["t2i_MRR"]) / 2.0

    return metrics


def run_retrieval(clip_model_name: str, pairs_json: str, image_root: str,
                  defense=None, num_images: Optional[int] = None,
                  captions_per_image: int = 5, batch_size: int = 64,
                  device: Optional[str] = None) -> Dict[str, float]:
    """End-to-end: load pairs → embed → metrics. Returns metrics dict."""
    embedder = CLIPDefenseEmbedder(clip_model_name, defense=defense, device=device)

    images, captions, img_to_caps = load_pairs(
        pairs_json, image_root,
        num_images=num_images, captions_per_image=captions_per_image,
    )
    print(f"[retrieval] {len(images)} images, {len(captions)} captions "
          f"(loaded from {pairs_json})")

    image_emb = embedder.embed_images(images, batch_size=batch_size, apply_defense=True)
    text_emb = embedder.embed_texts(captions, batch_size=batch_size * 4)

    metrics = compute_retrieval_metrics(image_emb, text_emb, img_to_caps)
    metrics["num_images"] = len(images)
    metrics["num_captions"] = len(captions)
    return metrics
