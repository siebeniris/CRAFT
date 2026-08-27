"""Zero-shot CLIP classification — primarily for ROCOv2 modality.

Two label-source modes:

  (1) `--labels_json`: a precomputed {image_id: label} JSON. The script
      then expects a parallel pairs JSON keyed by the same image_id.
      Use this if you have ground-truth labels (modality, organ, …).

  (2) heuristic-from-caption (default for ROCOv2): scan each caption for
      modality keywords and assign the first hit. The label set is fixed:
      X-ray, CT, MRI, ultrasound, PET, fluoroscopy, mammography,
      angiography. Examples without any keyword are dropped.

Zero-shot evaluation uses the standard CLIP template
    "a {modality} medical image"
(adapted from Radford et al. 2021's photo-template; the exact template
is configurable). The label-prompt embeddings are class prototypes; the
defended image embedding's argmax-cosine label is the prediction.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image

from ._embeds import CLIPDefenseEmbedder


# Default ROCOv2 modality keywords (case-insensitive). Order matters —
# more specific patterns come first so "ct angiography" → CT, not the
# generic "angiography" bucket.
DEFAULT_MODALITY_PATTERNS: List[Tuple[str, str]] = [
    ("MRI",            r"\b(MRI|magnetic\s+resonance)\b"),
    ("CT",             r"\b(CT|computed\s+tomography)\b"),
    ("X-ray",          r"\b(x[-\s]?ray|radiograph)\b"),
    ("ultrasound",     r"\b(ultrasound|sonograph|sonogram|US\s+(?:image|imaging|scan))\b"),
    ("PET",            r"\b(PET|positron\s+emission)\b"),
    ("mammography",    r"\b(mammogr|mammogram)\b"),
    ("angiography",    r"\b(angiograph)\b"),
    ("fluoroscopy",    r"\b(fluoroscop)\b"),
]

DEFAULT_TEMPLATE = "a {label} medical image"


def derive_label_from_caption(caption: str,
                              patterns=DEFAULT_MODALITY_PATTERNS
                              ) -> Optional[str]:
    """Return the first matching label name, or None."""
    for label, pat in patterns:
        if re.search(pat, caption, flags=re.IGNORECASE):
            return label
    return None


def load_classification_data(pairs_json: str, image_root: str,
                             labels_json: Optional[str] = None,
                             num_images: Optional[int] = None,
                             label_template: str = DEFAULT_TEMPLATE,
                             ) -> Tuple[List[Image.Image], List[int], List[str], List[str]]:
    """Return (images, label_indices, label_names, prompts).

    label_names    : the classes present (sorted alphabetically).
    prompts        : ["a {name} medical image" for each label_name].
    label_indices  : per-image index into label_names.
    """
    with open(pairs_json, "r") as f:
        data = json.load(f)

    explicit: Dict[str, str] = {}
    if labels_json is not None:
        with open(labels_json, "r") as f:
            explicit = json.load(f)

    images: List[Image.Image] = []
    raw_labels: List[str] = []
    items = list(data.items())
    if num_images is not None:
        items = items[:num_images]

    for img_id, item in items:
        img_path = item["image"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(image_root, img_path)

        if labels_json is not None:
            lab = explicit.get(img_id) or explicit.get(str(img_id))
            if not lab:
                continue
        else:
            cap = item.get("captions") or item.get("caption")
            if isinstance(cap, list):
                cap = " ".join(cap)
            lab = derive_label_from_caption(cap or "")
            if lab is None:
                continue

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            continue
        images.append(img)
        raw_labels.append(lab)

    if not images:
        raise RuntimeError(
            f"no images survived the label-extraction pass. Check pairs_json/labels_json."
        )

    label_names = sorted(set(raw_labels))
    label_to_idx = {lab: i for i, lab in enumerate(label_names)}
    label_indices = [label_to_idx[lab] for lab in raw_labels]
    prompts = [label_template.format(label=lab) for lab in label_names]

    return images, label_indices, label_names, prompts


def compute_classification_metrics(image_emb: torch.Tensor,
                                   prompt_emb: torch.Tensor,
                                   label_indices: List[int],
                                   label_names: List[str]) -> Dict[str, float]:
    """Top-1 accuracy + per-class accuracy from L2-normalized embeddings."""
    sim = image_emb @ prompt_emb.T   # (N, C)
    preds = sim.argmax(dim=1).tolist()
    n = len(label_indices)
    correct = sum(int(p == y) for p, y in zip(preds, label_indices))
    metrics: Dict[str, float] = {
        "top1_accuracy": 100.0 * correct / n,
        "num_examples": n,
        "num_classes": len(label_names),
    }
    # Per-class.
    per_class: Dict[str, Dict[str, float]] = {}
    for c, lab in enumerate(label_names):
        idxs = [i for i, y in enumerate(label_indices) if y == c]
        if not idxs:
            continue
        c_correct = sum(int(preds[i] == c) for i in idxs)
        per_class[lab] = {
            "n": len(idxs),
            "accuracy": 100.0 * c_correct / len(idxs),
        }
    metrics["per_class"] = per_class
    return metrics


def run_classification(clip_model_name: str, pairs_json: str, image_root: str,
                       defense=None, labels_json: Optional[str] = None,
                       label_template: str = DEFAULT_TEMPLATE,
                       num_images: Optional[int] = None,
                       batch_size: int = 64,
                       device: Optional[str] = None) -> Dict[str, float]:
    """End-to-end: load → embed images (defended) + label prompts (clean) → metrics."""
    embedder = CLIPDefenseEmbedder(clip_model_name, defense=defense, device=device)

    images, label_indices, label_names, prompts = load_classification_data(
        pairs_json, image_root,
        labels_json=labels_json, num_images=num_images,
        label_template=label_template,
    )
    print(f"[classification] {len(images)} images, {len(label_names)} classes: {label_names}")

    image_emb = embedder.embed_images(images, batch_size=batch_size, apply_defense=True)
    prompt_emb = embedder.embed_texts(prompts, batch_size=64)

    metrics = compute_classification_metrics(
        image_emb, prompt_emb, label_indices, label_names
    )
    metrics["template"] = label_template
    metrics["clip_model"] = clip_model_name
    return metrics
