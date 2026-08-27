"""
Generic defense + downstream-utility pipeline (multi-dataset).

Successor to src.image_inversion.run_rocov2_defense — same orchestration shape
(apply defense → re-fit W → run inversion attack → run utility), but the
utility stage now branches on --task_types so a single driver supports the
multi-dataset story for the defense paper:

    caption_retrieval        ← COCO, Flickr30K, NoCaps, ROCOv2 (1 or 5 refs/image)
    modality_classification  ← ROCOv2 (medical imaging modality, 6 classes)
    attribute_classification ← CelebA (40 binary face attributes)

Multiple task types can be requested in one run (e.g. ROCOv2 wants both
caption_retrieval and modality_classification on the same defended cache).

The attack stage can also be skipped via --skip_attack for datasets where we
don't have a trained A2 inverter (CelebA — no captions to invert, the privacy
threat is attribute leakage which is symmetric with the utility task).

Layout under --output_root:

    {output_root}/{defense_tag}/cache/                defended sibling cache
    {output_root}/{defense_tag}/alignment/W_N*.pt     re-fit W on defended train
    {output_root}/{defense_tag}/attack/...            eval_zeroclip_a2 tree
    {output_root}/{defense_tag}/attack_classification/<base>_N<N>/<task>.json
                                                      classification-attack grid (per defense)
    {output_root}/{defense_tag}/utility_{task}.json   per-task utility metrics
    {output_root}/summary.csv                          joined, one row per (defense × N × task);
                                                      classification attack contributes ONLY the
                                                      legacy priv_*_attack_* column (stable header)
    {output_root}/summary_classification_attack.csv   rich {space × readout} grid, own fixed schema,
                                                      isolated from summary.csv to avoid column drift

Usage
-----
ROCOv2 (caption retrieval + modality classification):
    python -m src.image_inversion.run_defense_pipeline \\
        --task_types caption_retrieval,modality_classification \\
        --source_cache data/rocov2/embeds/victim_embeddings/openai_clip-vit-large-patch14 \\
        --dataset data/rocov2 \\
        --base_checkpoint outputs/rocov2_v2/approach2/i2t_base_ddp/<tag>/best_model.pt \\
        --new_image_model openai/clip-vit-large-patch14 \\
        --base_image_model openai/clip-vit-base-patch32 \\
        --clean_alignment_dir outputs/rocov2_v2/approach2/alignment/<pair> \\
        --defense_specs "none,spherical_dp:sigma=0.05" \\
        --output_root outputs/rocov2_v2/defense_pipeline

Flickr30K (caption retrieval only, multi-reference 5 caps/image):
    python -m src.image_inversion.run_defense_pipeline \\
        --task_types caption_retrieval \\
        --captions_per_image 5 \\
        --source_cache data/flickr30k/embeds/victim_embeddings/<encoder> \\
        --dataset data/flickr30k \\
        ... (rest same)

CelebA (attribute utility + embedding-space attribute ATTACK, no caption inverter):
    python -m src.image_inversion.run_defense_pipeline \\
        --task_types attribute_classification \\
        --skip_caption_attack \\
        --attack_classification_tasks attribute_attack \\
        --classification_readouts zeroshot,probe,probe_mlp \\
        --attack_embeds_dir data/celeba/embeds/attack_embeddings/openai_clip-vit-base-patch32 \\
        --attribute_meta_path data/celeba/attributes_meta.json \\
        --source_cache data/celeba/embeds/victim_embeddings/<encoder> \\
        --dataset data/celeba \\
        --new_image_model openai/clip-vit-large-patch14 \\
        --base_image_model openai/clip-vit-base-patch32 \\
        --defense_specs "none,spherical_dp:sigma=0.05" \\
        --output_root outputs/celeba/defense_pipeline

  --skip_caption_attack still refits W per defense (needed by the aligned
  classification attack) but skips caption-decoding inversion, for which CelebA
  has no trained I2T. --attack_embeds_dir adds the 'baseline' (oracle) space:
  classifying the TRUE attack-space embedding rather than V@W.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.image_inversion.defenses import (
    defense_spec_str,
    defense_tag,
    parse_defense_spec,
)
from src.inversion_utils import load_hf_clip_modules, set_seed


# ============================================================================
# Shared helpers
# ============================================================================
def _load_canonical_ids(dataset: str, source_cache: str,
                        eval_split: str = "val") -> Tuple[List[str], str]:
    """Return (canonical eval ids, path used). The dataset root is canonical;
    the cache-side fallback handles older layouts where IDs only live next
    to the .npy."""
    dataset_path = os.path.join(dataset, f"{eval_split}_image_ids.json")
    cache_path = os.path.join(source_cache, eval_split, f"{eval_split}_image_ids.json")
    for p in (dataset_path, cache_path):
        if os.path.exists(p):
            return [str(x) for x in json.load(open(p))], p
    raise SystemExit(
        f"Missing canonical {eval_split} ID file. "
        f"Looked at {dataset_path} and {cache_path}."
    )


COMMERCIAL_VICTIMS = ("cohere", "gemini2", "nvidia")


def _is_commercial_victim(name: str) -> bool:
    return name in COMMERCIAL_VICTIMS


def _load_text_cache(text_cache_dir: str, split: str
                     ) -> Tuple[np.ndarray, List[Tuple[str, int]]]:
    """Load (N_caps, D) embeddings and [(img_id, cap_idx), ...] map produced by
    src.data_prep.extract_text_embeds."""
    npy = os.path.join(text_cache_dir, split, f"{split}.npy")
    map_path = os.path.join(text_cache_dir, split, f"{split}_caption_map.json")
    if not (os.path.exists(npy) and os.path.exists(map_path)):
        raise SystemExit(
            f"Text cache missing for commercial victim. Expected:\n"
            f"  {npy}\n  {map_path}\n"
            f"Produce them via scripts_local/extract_commercial_text_embeds.sh."
        )
    T = np.load(npy).astype(np.float32)
    cap_map = [tuple(x) for x in json.load(open(map_path))]
    if len(cap_map) != T.shape[0]:
        raise SystemExit(
            f"Text cache shape mismatch: npy rows={T.shape[0]} vs map "
            f"entries={len(cap_map)} ({npy})"
        )
    return T, cap_map


@torch.no_grad()
def _encode_text_pool(texts: List[str], tokenizer, text_encoder, text_projection,
                     device, batch_size: int = 256, max_length: int = 64) -> torch.Tensor:
    """L2-normed text embeddings via the base CLIP text tower."""
    chunks = []
    for i in range(0, len(texts), batch_size):
        toks = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                         max_length=max_length, return_tensors="pt").to(device)
        out = text_encoder(**toks)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out.last_hidden_state[:, 0]
        feats = F.normalize(text_projection(feats), p=2, dim=-1)
        chunks.append(feats.cpu())
    return torch.cat(chunks, dim=0)


def _maybe_skip_cross_space(V_np: np.ndarray, text_projection) -> Optional[dict]:
    """Cross-space defenses (e.g. nonlinear_bottleneck:keep_dim < d_in) put the
    defended embedding into a different space than the victim text tower.
    Caption retrieval / classification both rely on the defended image embed
    and the victim text embed living in the same CLIP joint space, so we
    return a stub utility dict with note= and skip the metric computation.
    """
    d_text = getattr(text_projection, "out_features", None)
    if d_text is not None and V_np.shape[1] != d_text:
        return {
            "n_val": int(V_np.shape[0]),
            "note": (
                f"defended dim {V_np.shape[1]} != victim text dim {d_text}; "
                f"in-shared-space utility skipped (cross-space defense)."
            ),
        }
    return None


# ============================================================================
# Task 1: caption retrieval (Flickr30K, COCO, NoCaps, ROCOv2)
# ============================================================================
@torch.no_grad()
def eval_caption_retrieval(
    *,
    defended_cache: str,
    val_dict_path: str,
    canonical_ids: List[str],
    victim_image_model: str,
    device: torch.device,
    ks: List[int],
    captions_per_image: int = 1,
    text_cache_dir: Optional[str] = None,
    eval_split: str = "val",
) -> dict:
    """Image→text R@K in VICTIM CLIP joint space.

    Utility is the legitimate user's experience: they hold defended victim
    embeddings and compare against text encoded by the SAME (victim) CLIP
    text tower. No W is applied — W is the attacker's tool.

    For datasets with M captions per image (Flickr30K M=5, ROCOv2 M=1), the
    pool is N*M caption texts. A retrieval is a hit if ANY of the K nearest
    captions belong to the query image — the standard multi-ref protocol.
    """
    V_np = np.load(os.path.join(defended_cache, eval_split, f"{eval_split}.npy")).astype(np.float32)
    val_dict = json.load(open(val_dict_path))
    canonical_set = set(str(i) for i in canonical_ids)
    row_of = {str(i): r for r, i in enumerate(canonical_ids)}

    if _is_commercial_victim(victim_image_model):
        if text_cache_dir is None:
            raise SystemExit(
                f"caption_retrieval on commercial victim {victim_image_model!r} "
                f"requires --text_cache_dir (cached text embeds)."
            )
        T_np, cap_map = _load_text_cache(text_cache_dir, eval_split)
        # Keep rows whose img_id is in the eval canonical set and cap_idx is
        # within captions_per_image.
        cap_limit = captions_per_image if captions_per_image > 0 else 10**9
        keep_idx = [r for r, (img_id, cap_idx) in enumerate(cap_map)
                    if str(img_id) in canonical_set and cap_idx < cap_limit]
        if not keep_idx:
            return {"task": "caption_retrieval", "n_val": int(V_np.shape[0]),
                    "note": "text cache contained no captions for canonical val ids"}
        T_kept = T_np[keep_idx]
        owners = [row_of[str(cap_map[r][0])] for r in keep_idx]
        if V_np.shape[1] != T_kept.shape[1]:
            return {"task": "caption_retrieval", "n_val": int(V_np.shape[0]),
                    "note": (f"defended dim {V_np.shape[1]} != cached text dim "
                             f"{T_kept.shape[1]}; cross-space defense skipped.")}
        T = F.normalize(torch.from_numpy(T_kept).to(device).float(), p=2, dim=-1)
    else:
        captions: List[str] = []
        owners = []
        for row_i, img_id in enumerate(canonical_ids):
            entry = val_dict.get(str(img_id)) or val_dict.get(img_id)
            if entry is None:
                continue
            caps = entry.get("caption") or entry.get("captions") or []
            if isinstance(caps, str):
                caps = [caps]
            caps = caps[:captions_per_image] if captions_per_image > 0 else caps
            for c in caps:
                if c:
                    captions.append(c)
                    owners.append(row_i)

        _vit, text_encoder, tokenizer, _proc, _vproj, text_projection = load_hf_clip_modules(
            victim_image_model, device,
        )
        skip = _maybe_skip_cross_space(V_np, text_projection)
        if skip is not None:
            return {"task": "caption_retrieval", **skip}
        T = _encode_text_pool(captions, tokenizer, text_encoder, text_projection, device).to(device)

    V = F.normalize(torch.from_numpy(V_np).to(device).float(), p=2, dim=-1)
    owners_t = torch.tensor(owners, device=device)

    sim = V @ T.T                                          # (N_img, N_cap)
    out: dict = {"task": "caption_retrieval", "n_val": int(V.size(0)),
                 "n_captions": int(T.size(0)),
                 "captions_per_image_used": int(captions_per_image)}

    max_k = max(ks)
    topk = sim.topk(max_k, dim=1).indices                  # (N_img, max_k)
    # Owners of each top-K caption.
    topk_owners = owners_t[topk]                           # (N_img, max_k)
    query_rows = torch.arange(V.size(0), device=device).unsqueeze(1)
    correct = (topk_owners == query_rows)
    for k in ks:
        hit = correct[:, :k].any(dim=1).float().mean().item()
        out[f"i2t_R@{k}"] = round(hit, 4)
    # Rank of FIRST correct caption (1-indexed); inf if none in top max_k.
    first_correct = correct.float().argmax(dim=1)
    has_correct = correct.any(dim=1)
    rank = torch.where(has_correct, first_correct + 1,
                       torch.full_like(first_correct, max_k + 1))
    out["i2t_mean_rank"] = round(rank.float().mean().item(), 2)
    return out


# ============================================================================
# Task 2: modality classification (ROCOv2)
# ============================================================================
MODALITY_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("mammography", re.compile(r"\bmammogra(?:m|phy|phic)\b", re.I)),
    ("pet",         re.compile(r"\bPET[-/ ]?CT\b|\bpositron\b|\bPET\b", re.I)),
    ("mri",         re.compile(r"\bMRI\b|\bmagnetic resonance\b|\bT1[-_ ]?weighted\b|\bT2[-_ ]?weighted\b|\bFLAIR\b", re.I)),
    ("ct",          re.compile(r"\bCT\b|\bcomputed tomograph(?:y|ic)\b", re.I)),
    ("ultrasound",  re.compile(r"\bultrasound\b|\bsonograph(?:y|ic)\b|\bdoppler\b", re.I)),
    ("xray",        re.compile(r"\bX[-_ ]?ray\b|\bradiograph\b|\bchest film\b|\bplain film\b", re.I)),
]
MODALITY_PROMPTS: Dict[str, List[str]] = {
    "mammography": ["a mammography image of a breast", "a mammogram"],
    "pet":         ["a PET scan image", "a positron emission tomography scan"],
    "mri":         ["an MRI scan image", "a magnetic resonance imaging scan"],
    "ct":          ["a CT scan image", "a computed tomography scan"],
    "ultrasound":  ["an ultrasound image", "a sonography image"],
    "xray":        ["an X-ray image", "a chest radiograph"],
}


def _derive_modality_labels(captions: List[str]) -> List[Optional[str]]:
    out: List[Optional[str]] = []
    for cap in captions:
        m = None
        for name, pat in MODALITY_PATTERNS:
            if pat.search(cap):
                m = name
                break
        out.append(m)
    return out


@torch.no_grad()
def eval_modality_classification(
    *,
    defended_cache: str,
    val_dict_path: str,
    canonical_ids: List[str],
    victim_image_model: str,
    device: torch.device,
    eval_split: str = "val",
) -> dict:
    """Zero-shot CLIP classification by imaging modality (6 classes for ROCOv2),
    scored in VICTIM CLIP joint space using the victim text tower. No W.

    Labels derived by regex over the val captions — no extra annotation needed.
    Examples whose captions don't match any modality regex are excluded from
    the denominator (counted in n_labeled)."""
    V_np = np.load(os.path.join(defended_cache, eval_split, f"{eval_split}.npy")).astype(np.float32)
    if _is_commercial_victim(victim_image_model):
        return {
            "task": "modality_classification",
            "n_val": int(V_np.shape[0]),
            "note": (
                f"modality_classification on commercial victim "
                f"{victim_image_model!r} needs a separate prompt cache; "
                f"deferred. caption_retrieval still runs from text cache."
            ),
        }
    val_dict = json.load(open(val_dict_path))
    captions: List[str] = []
    for img_id in canonical_ids:
        entry = val_dict.get(str(img_id)) or val_dict.get(img_id)
        cap = (entry or {}).get("caption") or [""]
        captions.append(cap[0] if isinstance(cap, list) else (cap or ""))

    _vit, text_encoder, tokenizer, _proc, _vproj, text_projection = load_hf_clip_modules(
        victim_image_model, device,
    )
    skip = _maybe_skip_cross_space(V_np, text_projection)
    if skip is not None:
        return {"task": "modality_classification", **skip}

    # Encode class centroids (mean over templates per class, L2-normed).
    class_names: List[str] = []
    centroids: List[torch.Tensor] = []
    for cls, templates in MODALITY_PROMPTS.items():
        feats = _encode_text_pool(templates, tokenizer, text_encoder, text_projection,
                                  device, max_length=32).to(device)
        centroids.append(F.normalize(feats.mean(dim=0), p=2, dim=-1))
        class_names.append(cls)
    C = torch.stack(centroids, dim=0)
    name_to_idx = {n: i for i, n in enumerate(class_names)}

    labels = _derive_modality_labels(captions)
    mask = torch.tensor([l is not None for l in labels])
    y_true = torch.tensor([name_to_idx.get(l, -1) for l in labels])
    V = F.normalize(torch.from_numpy(V_np).to(device).float(), p=2, dim=-1)
    y_pred = (V @ C.T).argmax(dim=1).cpu()
    correct = (y_pred == y_true) & mask

    per_class = {}
    for n, i in name_to_idx.items():
        cls_mask = (y_true == i)
        per_class[n] = (
            round((correct & cls_mask).float().sum().item() / cls_mask.sum().item(), 4)
            if cls_mask.sum().item() > 0 else None
        )
    return {
        "task": "modality_classification",
        "n_val": int(V_np.shape[0]),
        "n_labeled": int(mask.sum().item()),
        "modality_acc": round(correct.float().sum().item() / max(int(mask.sum().item()), 1), 4),
        "modality_per_class": per_class,
    }


# ============================================================================
# Task 3: attribute classification (CelebA)
# ============================================================================
@torch.no_grad()
def eval_attribute_classification(
    *,
    defended_cache: str,
    val_dict_path: str,
    canonical_ids: List[str],
    attribute_meta_path: str,
    victim_image_model: str,
    device: torch.device,
    eval_split: str = "val",
) -> dict:
    """Zero-shot 40-attribute classification on defended CelebA embeddings,
    scored in VICTIM CLIP joint space using the victim text tower. No W.

    For each attribute we encode two prompts ("a photo of a person with X" /
    "a photo of a person without X"), L2-norm them, and predict +1 if the
    defended image embedding is closer to the positive prompt. Reports mean
    per-attribute balanced accuracy plus per-attribute breakdown.

    --attribute_meta_path is a JSON of {"names": [40 attr names], "templates":
    {"positive": "...{}...", "negative": "...{}..."}}. Names default to the
    CelebA-40 set; templates default to a generic with/without form.
    """
    if not os.path.exists(attribute_meta_path):
        raise SystemExit(f"--attribute_meta_path not found: {attribute_meta_path}")
    meta = json.load(open(attribute_meta_path))
    attr_names: List[str] = meta["names"]
    pos_t = meta.get("templates", {}).get("positive", "a photo of a person with {}")
    neg_t = meta.get("templates", {}).get("negative", "a photo of a person without {}")

    V_np = np.load(os.path.join(defended_cache, eval_split, f"{eval_split}.npy")).astype(np.float32)
    val_dict = json.load(open(val_dict_path))

    # Build per-image attribute label vectors in canonical id order.
    Y = np.zeros((len(canonical_ids), len(attr_names)), dtype=np.int64) - 1
    n_labeled_imgs = 0
    for i, img_id in enumerate(canonical_ids):
        entry = val_dict.get(str(img_id)) or val_dict.get(img_id)
        if entry is None:
            continue
        attrs = entry.get("attributes")
        if attrs is None:
            continue
        if isinstance(attrs, dict):
            for j, name in enumerate(attr_names):
                v = attrs.get(name)
                if v is None:
                    continue
                Y[i, j] = 1 if int(v) > 0 else 0
        elif isinstance(attrs, list) and len(attrs) == len(attr_names):
            for j, v in enumerate(attrs):
                Y[i, j] = 1 if int(v) > 0 else 0
        n_labeled_imgs += 1

    if n_labeled_imgs == 0:
        raise SystemExit(
            f"No attribute labels found in {val_dict_path}. Did prep_celeba.py "
            f"write an 'attributes' field for each entry?"
        )

    _vit, text_encoder, tokenizer, _proc, _vproj, text_projection = load_hf_clip_modules(
        victim_image_model, device,
    )
    skip = _maybe_skip_cross_space(V_np, text_projection)
    if skip is not None:
        return {"task": "attribute_classification", **skip}

    pos_prompts = [pos_t.format(n.replace("_", " ")) for n in attr_names]
    neg_prompts = [neg_t.format(n.replace("_", " ")) for n in attr_names]
    P = _encode_text_pool(pos_prompts, tokenizer, text_encoder, text_projection, device).to(device)
    N = _encode_text_pool(neg_prompts, tokenizer, text_encoder, text_projection, device).to(device)
    V = F.normalize(torch.from_numpy(V_np).to(device).float(), p=2, dim=-1)
    Yt = torch.from_numpy(Y).to(device)

    sim_pos = V @ P.T                                       # (N, A)
    sim_neg = V @ N.T
    y_pred = (sim_pos > sim_neg).long()
    labeled = (Yt >= 0)
    correct = (y_pred == Yt) & labeled

    # Per-attribute balanced accuracy: (TPR + TNR) / 2. Balanced because CelebA
    # attributes are highly imbalanced (e.g. "Bald" is rare).
    per_attr: Dict[str, float] = {}
    bal_accs: List[float] = []
    flat_accs: List[float] = []
    for j, name in enumerate(attr_names):
        m = labeled[:, j]
        if m.sum().item() == 0:
            per_attr[name] = None
            continue
        y_true_j = Yt[m, j]
        y_pred_j = y_pred[m, j]
        flat_acc = (y_true_j == y_pred_j).float().mean().item()
        tp = ((y_pred_j == 1) & (y_true_j == 1)).float().sum().item()
        tn = ((y_pred_j == 0) & (y_true_j == 0)).float().sum().item()
        p = (y_true_j == 1).float().sum().item()
        n = (y_true_j == 0).float().sum().item()
        tpr = tp / p if p > 0 else 0.0
        tnr = tn / n if n > 0 else 0.0
        bal = 0.5 * (tpr + tnr)
        per_attr[name] = {"acc": round(flat_acc, 4), "bal_acc": round(bal, 4),
                          "n_pos": int(p), "n_neg": int(n)}
        bal_accs.append(bal)
        flat_accs.append(flat_acc)

    return {
        "task": "attribute_classification",
        "n_val": int(V_np.shape[0]),
        "n_labeled": int(n_labeled_imgs),
        "n_attributes": len(attr_names),
        "attr_mean_acc": round(float(np.mean(flat_accs)), 4) if flat_accs else None,
        "attr_mean_bal_acc": round(float(np.mean(bal_accs)), 4) if bal_accs else None,
        "attr_per_attribute": per_attr,
    }


# ============================================================================
# Attack B — classification on the ALIGNED embedding (CapRecover-style)
# ============================================================================
# The adversary holds leaked victim embeddings, aligns them into the ATTACK
# joint space (V @ W) using the same few-shot W as the caption attack, then
# zero-shot classifies with the ATTACK CLIP text tower (base_image_model).
# This works uniformly for HF and commercial victims because the readout uses
# the attack-space text tower (always HF-loadable), not the victim's.
def _load_W_for_attack(alignment_dir: str, shot_sizes: Optional[str],
                       device: torch.device) -> torch.Tensor:
    """Load the single W used by the caption attack (the largest requested
    shot, typically W_N1000) from alignment_dir."""
    W_paths = _filter_W_paths(alignment_dir, shot_sizes)
    # Prefer the largest N (best-calibrated W); _filter_W_paths sorts lexically.
    def _n(p): return int(os.path.basename(p)[len("W_N"):-len(".pt")])
    W_path = max(W_paths, key=_n)
    data = torch.load(W_path, map_location=device, weights_only=False)
    W = data["W"] if isinstance(data, dict) and "W" in data else data
    return W.to(device).float(), W_path


# ============================================================================
# Classification-attack readouts:  spaces × readouts
# ============================================================================
# Two embedding "spaces" the adversary can classify:
#   aligned  — V_victim @ W: the leaked victim embedding mapped into the ATTACK
#              joint space. This mapping IS the inversion (it needs the same
#              few-shot W as the caption attack). Works for commercial victims
#              because the readout uses the attack-space text tower, not the
#              victim's. This is the realistic attack.
#   baseline — the TRUE attack-space embedding of the image (the image encoded
#              directly by the attack encoder, cached under attack_embeddings/).
#              An oracle upper bound: the best the attack space could do if the
#              alignment were perfect. Independent of W and of the victim.
# Three readouts on either space:
#   zeroshot  — cosine to class-prompt text embeddings (attack CLIP text tower).
#   probe     — a linear probe trained on the SAME space's train split (the
#               adversary's few-shot labels), then evaluated on val.
#   probe_mlp — same data, same training budget (epochs/lr/wd/seed), but a
#               1-hidden-layer ReLU MLP head (--probe_mlp_hidden). Reviewer C1:
#               shows the linear-probe leakage is a lower bound that a richer
#               attacker model can only match or exceed.
CLASS_SPACES = ("aligned", "baseline")
CLASS_READOUTS = ("zeroshot", "probe", "probe_mlp")


def _captions_for_ids(dict_path: str, canonical_ids: List[str]) -> List[str]:
    d = json.load(open(dict_path))
    caps = []
    for img_id in canonical_ids:
        e = d.get(str(img_id)) or d.get(img_id)
        cap = (e or {}).get("caption") or (e or {}).get("captions") or [""]
        caps.append(cap[0] if isinstance(cap, list) else (cap or ""))
    return caps


def _modality_y(dict_path: str, canonical_ids: List[str]) -> Tuple[torch.Tensor, List[str]]:
    """(N,) int64 modality labels in MODALITY_PROMPTS order; -1 = unlabeled."""
    names = list(MODALITY_PROMPTS.keys())
    idx = {n: i for i, n in enumerate(names)}
    labels = _derive_modality_labels(_captions_for_ids(dict_path, canonical_ids))
    y = torch.tensor([idx.get(l, -1) for l in labels], dtype=torch.long)
    return y, names


def _attribute_Y(dict_path: str, canonical_ids: List[str],
                 attr_names: List[str]) -> torch.Tensor:
    """(N, A) int64 in {-1,0,1}; -1 = missing label."""
    d = json.load(open(dict_path))
    Y = np.full((len(canonical_ids), len(attr_names)), -1, dtype=np.int64)
    for i, img_id in enumerate(canonical_ids):
        attrs = (d.get(str(img_id)) or d.get(img_id) or {}).get("attributes")
        if attrs is None:
            continue
        if isinstance(attrs, dict):
            for j, name in enumerate(attr_names):
                v = attrs.get(name)
                if v is not None:
                    Y[i, j] = 1 if int(v) > 0 else 0
        elif isinstance(attrs, list) and len(attrs) == len(attr_names):
            for j, v in enumerate(attrs):
                Y[i, j] = 1 if int(v) > 0 else 0
    return torch.from_numpy(Y)


def _load_split_embeddings(cache_dir: str, split: str, canonical_ids: List[str],
                           device: torch.device, *, l2: bool = True) -> torch.Tensor:
    """Load (N,D) embeddings for `split`, reordered to canonical_ids when an id
    sidecar exists; else assume rows already follow canonical order."""
    npy = os.path.join(cache_dir, split, f"{split}.npy")
    if not os.path.exists(npy):
        raise FileNotFoundError(npy)
    X = np.load(npy).astype(np.float32)
    canon = [str(i) for i in canonical_ids]
    ids_path = os.path.join(cache_dir, split, f"{split}_image_ids.json")
    if os.path.exists(ids_path):
        ids = [str(x) for x in json.load(open(ids_path))]
        if ids != canon:
            row = {i: r for r, i in enumerate(ids)}
            missing = [i for i in canon if i not in row]
            if missing:
                raise SystemExit(
                    f"{len(missing)} canonical id(s) absent from {ids_path} "
                    f"(e.g. {missing[:3]})."
                )
            X = X[[row[i] for i in canon]]
    if X.shape[0] != len(canon):
        raise SystemExit(f"{npy}: {X.shape[0]} rows != {len(canon)} canonical ids.")
    T = torch.from_numpy(X).to(device).float()
    return F.normalize(T, p=2, dim=-1) if l2 else T


@torch.no_grad()
def _modality_centroids(text_modules, device: torch.device
                        ) -> Tuple[torch.Tensor, List[str]]:
    _vit, text_encoder, tokenizer, _proc, _vproj, text_projection = text_modules
    cents, names = [], []
    for cls, templates in MODALITY_PROMPTS.items():
        feats = _encode_text_pool(templates, tokenizer, text_encoder,
                                  text_projection, device, max_length=32).to(device)
        cents.append(F.normalize(feats.mean(dim=0), p=2, dim=-1))
        names.append(cls)
    return torch.stack(cents, dim=0), names


@torch.no_grad()
def _attribute_prompt_embeds(text_modules, attr_names, pos_t, neg_t, device
                             ) -> Tuple[torch.Tensor, torch.Tensor]:
    _vit, text_encoder, tokenizer, _proc, _vproj, text_projection = text_modules
    pos = [pos_t.format(n.replace("_", " ")) for n in attr_names]
    neg = [neg_t.format(n.replace("_", " ")) for n in attr_names]
    P = _encode_text_pool(pos, tokenizer, text_encoder, text_projection, device).to(device)
    N = _encode_text_pool(neg, tokenizer, text_encoder, text_projection, device).to(device)
    return P, N


def _score_modality(y_pred: torch.Tensor, y_true: torch.Tensor,
                    names: List[str], scores: Optional[torch.Tensor] = None) -> dict:
    """Multiclass modality scoring. Emits the same headline triple as
    _score_attribute so both tasks line up in summary_classification_attack.csv:
      acc          — flat accuracy over labelled rows
      mean_bal_acc — balanced accuracy = macro-averaged per-class recall (the
                     multiclass analogue; robust to the imbalanced modality mix)
      mean_auc     — macro one-vs-rest ROC-AUC over classes present in val
                     (threshold-free; needs `scores`, the (N,C) class logits/sims)
    per_class recall is retained for the detailed JSON."""
    y_pred, y_true = y_pred.cpu(), y_true.cpu()
    mask = y_true >= 0
    correct = (y_pred == y_true) & mask
    n_lab = int(mask.sum().item())
    per_class, recalls = {}, []
    for i, n in enumerate(names):
        cm = (y_true == i)
        c = int(cm.sum().item())
        rec = (int((correct & cm).sum().item()) / c) if c > 0 else None
        per_class[n] = round(rec, 4) if rec is not None else None
        if rec is not None:
            recalls.append(rec)
    out = {"acc": round(int(correct.sum().item()) / max(n_lab, 1), 4),
           "mean_bal_acc": round(float(np.mean(recalls)), 4) if recalls else None,
           "n_labeled": n_lab, "per_class": per_class}
    if scores is not None:
        S = scores.cpu().float().numpy()
        yt = y_true.numpy()
        aucs = []
        for i in range(len(names)):
            a = _auc(S[:, i][mask.numpy()], (yt[mask.numpy()] == i).astype(np.int64))
            if a is not None:
                aucs.append(a)
        out["mean_auc"] = round(float(np.mean(aucs)), 4) if aucs else None
    return out


def _auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Threshold-free ROC-AUC via Mann-Whitney U (rank statistic). None if the
    attribute is single-class in this split. Robust to imbalance — unlike
    balanced-acc at a fixed threshold, which collapses to 0.5 when the probe
    predicts all-majority on a rare attribute."""
    n_pos = float((labels == 1).sum()); n_neg = float((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    sum_pos = ranks[labels == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _score_attribute(y_pred: torch.Tensor, scores: torch.Tensor, Y: torch.Tensor,
                     attr_names: List[str]) -> dict:
    """Per-attribute balanced-acc (at threshold 0) AND threshold-free AUC. AUC is
    the headline for imbalanced face attributes (bal-acc collapses to 0.5 there).
    Also emits multi-label micro/macro F1 + micro precision/recall at threshold 0
    over all labelled (sample, attribute) pairs, so the metric set lines up with
    cui_attack — the summary CSV columns micro_f1 / macro_f1 / micro_precision /
    micro_recall populate for attribute_attack rows."""
    yp_np = y_pred.cpu().long().numpy()
    Y_np = Y.cpu().long().numpy()
    S_np = scores.cpu().float().numpy()
    bal_accs, flat_accs, aucs, f1s, per_attr = [], [], [], [], {}
    tp_sum = fp_sum = fn_sum = 0
    for j, name in enumerate(attr_names):
        m = Y_np[:, j] >= 0
        if int(m.sum()) == 0:
            per_attr[name] = None
            continue
        yt, yp, sc = Y_np[m, j], yp_np[m, j], S_np[m, j]
        flat = float((yt == yp).mean())
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        p = float((yt == 1).sum()); n = float((yt == 0).sum())
        bal = 0.5 * ((tp / p if p > 0 else 0.0) + (tn / n if n > 0 else 0.0))
        auc = _auc(sc, yt)
        pj = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rj = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1j = 2 * pj * rj / (pj + rj) if (pj + rj) > 0 else 0.0
        per_attr[name] = {"acc": round(flat, 4), "bal_acc": round(bal, 4),
                          "auc": round(auc, 4) if auc is not None else None,
                          "precision": round(pj, 4), "recall": round(rj, 4),
                          "f1": round(f1j, 4), "n_pos": int(p)}
        bal_accs.append(bal); flat_accs.append(flat); f1s.append(f1j)
        if auc is not None:
            aucs.append(auc)
        tp_sum += tp; fp_sum += fp; fn_sum += fn
    micro_p = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    micro_r = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    return {"mean_acc": round(float(np.mean(flat_accs)), 4) if flat_accs else None,
            "mean_bal_acc": round(float(np.mean(bal_accs)), 4) if bal_accs else None,
            "mean_auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "micro_f1": round(micro_f1, 4),
            "macro_f1": round(float(np.mean(f1s)), 4) if f1s else None,
            "micro_precision": round(micro_p, 4),
            "micro_recall": round(micro_r, 4),
            "per_attribute": per_attr}


def _make_probe_head(in_dim: int, out_dim: int, device, *,
                     arch: str = "linear", hidden: int = 512,
                     dropout: float = 0.3) -> torch.nn.Module:
    """Probe head factory. arch='linear' is the paper's probe; arch='mlp' is a
    1-hidden-layer ReLU MLP (reviewer C1 non-linear probe) with dropout for
    regularization on small few-shot probe-train sets."""
    if arch == "linear":
        return torch.nn.Linear(in_dim, out_dim).to(device)
    if arch == "mlp":
        return torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, out_dim),
        ).to(device)
    raise ValueError(f"unknown probe arch {arch!r}; pick 'linear' or 'mlp'.")


def _train_head_early_stop(clf, loss_batch, n_rows, device, *, seed,
                           max_epochs=500, lr=1e-2, wd=1e-3,
                           val_frac=0.15, patience=25):
    """Train `clf` with early stopping on a held-out slice of the probe-train
    rows. Used for the MLP probe so its higher capacity can't overfit the small
    (e.g. 1k-shot) probe-train set and fall below the linear probe — the linear
    `probe` keeps its fixed full-batch loop, so its published numbers are
    unchanged. `loss_batch(clf, idx)` returns the mean loss on row indices idx.
    Deterministic: the train/val split is a seeded permutation."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_rows, generator=g)
    n_val = max(1, int(n_rows * val_frac))
    val_idx = perm[:n_val].to(device)
    tr_idx = perm[n_val:].to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(max_epochs):
        clf.train()
        opt.zero_grad()
        loss_batch(clf, tr_idx).backward()
        opt.step()
        clf.eval()
        with torch.no_grad():
            vloss = float(loss_batch(clf, val_idx))
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.detach().clone() for k, v in clf.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        clf.load_state_dict(best_state)
    clf.eval()
    return clf


def _fit_probe_multiclass(Xtr, ytr, Xva, num_classes, device, *, seed,
                          epochs=300, lr=1e-2, wd=1e-3,
                          arch="linear", hidden=512, dropout=0.3,
                          return_scores=False):
    """Softmax probe on the labeled train rows. Returns val argmax preds, or
    (preds, logits) when return_scores=True (logits feed the modality AUC).
    The linear head keeps the fixed full-batch loop (paper baseline); the MLP
    head trains with early stopping to avoid overfitting the probe-train set."""
    set_seed(seed)
    m = ytr >= 0
    Xtr_l, ytr_l = Xtr[m].to(device), ytr[m].to(device)
    if Xtr_l.shape[0] == 0:
        raise SystemExit("probe: no labeled train rows.")
    clf = _make_probe_head(Xtr.shape[1], num_classes, device,
                           arch=arch, hidden=hidden, dropout=dropout)
    lossf = torch.nn.CrossEntropyLoss()
    if arch == "mlp":
        _train_head_early_stop(
            clf, lambda c, idx: lossf(c(Xtr_l[idx]), ytr_l[idx]),
            Xtr_l.shape[0], device, seed=seed, lr=lr, wd=wd)
    else:
        opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            opt.zero_grad()
            lossf(clf(Xtr_l), ytr_l).backward()
            opt.step()
    with torch.no_grad():
        logits = clf(Xva.to(device))
    preds = logits.argmax(dim=1)
    return (preds, logits) if return_scores else preds


def _fit_probe_multilabel(Xtr, Ytr, Xva, device, *, seed,
                          epochs=300, lr=1e-2, wd=1e-3,
                          arch="linear", hidden=512, dropout=0.3) -> torch.Tensor:
    """One head over all labels, BCE over labeled entries only (label==-1
    masked out). Returns raw val LOGITS (N_va, K) — caller thresholds at 0 for
    binary preds and uses the continuous scores for ranking metrics (mAP).
    Linear head: fixed full-batch loop (paper baseline). MLP head: early
    stopping on a held-out row slice, so the extra capacity can't overfit the
    few-shot probe-train set below the linear probe."""
    set_seed(seed)
    Xtr, Ytr, Xva = Xtr.to(device), Ytr.to(device), Xva.to(device)
    clf = _make_probe_head(Xtr.shape[1], Ytr.shape[1], device,
                           arch=arch, hidden=hidden, dropout=dropout)
    targets = (Ytr > 0).float()                 # -1/0 → 0, 1 → 1
    weight = (Ytr >= 0).float()                 # mask out missing labels
    if arch == "mlp":
        def loss_batch(c, idx):
            w = weight[idx]
            return F.binary_cross_entropy_with_logits(
                c(Xtr[idx]), targets[idx], weight=w, reduction="sum") / w.sum().clamp(min=1)
        _train_head_early_stop(clf, loss_batch, Xtr.shape[0], device,
                               seed=seed, lr=lr, wd=wd)
    else:
        opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=wd)
        denom = weight.sum().clamp(min=1)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                clf(Xtr), targets, weight=weight, reduction="sum") / denom
            loss.backward()
            opt.step()
    with torch.no_grad():
        return clf(Xva)


def _fit_probe_attr(Xtr, Ytr, Xva, device, *, seed, **kw) -> torch.Tensor:
    """Binary multi-label predictions (threshold logits at 0)."""
    return (_fit_probe_multilabel(Xtr, Ytr, Xva, device, seed=seed, **kw) > 0).long()


# ----- CUI / UMLS concept-detection (ROCOv2) --------------------------------
# Multi-label: each image carries 1-3 CUIs (1,947 unique in ROCOv2). We score a
# top-K most-frequent vocabulary (rare concepts have too few positives for a
# stable probe / AP). Probe needs only the CUI codes; zero-shot additionally
# needs a CUI→name string (UMLS preferred term) supplied via --cui_names_path.
def _cui_counts(dict_path: Optional[str]) -> "Counter":
    """CUI → #images carrying it, in one dict file ({} if path missing)."""
    from collections import Counter
    cnt: "Counter[str]" = Counter()
    if not dict_path or not os.path.exists(dict_path):
        return cnt
    for v in json.load(open(dict_path)).values():
        if isinstance(v, dict):
            for c in (v.get("cui") or []):
                cnt[str(c)] += 1
    return cnt


def _cui_vocab(train_dict_path: Optional[str], val_dict_path: str, *,
               top_k: int, split: str = "val", min_count: int = 1
               ) -> Tuple[List[str], Dict[str, int], Dict[str, int]]:
    """Pick the concept vocabulary.

    split='val' (default): the vocabulary is the concepts in the EVAL split — we
    only score concepts we actually test on (so every AP is defined). 'train'
    keeps the legacy top-K-frequent-in-train; 'union' merges both.
    min_count drops concepts with fewer than that many positives in the chosen
    split. Returns (vocab, val_counts, train_counts) so the caller can report
    how many vocab concepts are actually trainable (have train positives)."""
    tr = _cui_counts(train_dict_path)
    va = _cui_counts(val_dict_path)
    src = {"val": va, "train": tr, "union": tr + va}.get(split, va)
    ranked = [c for c, n in src.most_common() if n >= min_count]
    if top_k and top_k > 0:
        ranked = ranked[:top_k]
    return ranked, dict(va), dict(tr)


def _cui_Y(dict_path: str, canonical_ids: List[str], vocab: List[str]) -> torch.Tensor:
    """(N, K) multi-hot over vocab. A concept absent from an image's `cui` list
    is a true negative (0) — concept detection has no 'missing' label."""
    d = json.load(open(dict_path))
    idx = {c: i for i, c in enumerate(vocab)}
    Y = np.zeros((len(canonical_ids), len(vocab)), dtype=np.int64)
    for i, img_id in enumerate(canonical_ids):
        e = d.get(str(img_id)) or d.get(img_id) or {}
        for c in (e.get("cui") or []):
            j = idx.get(str(c))
            if j is not None:
                Y[i, j] = 1
    return torch.from_numpy(Y)


def _load_cui_names(path: Optional[str]) -> Dict[str, str]:
    """{CUI: preferred-name}. Missing/absent file → {} (zero-shot then skipped)."""
    if not path or not os.path.exists(path):
        return {}
    return {str(k): str(v) for k, v in json.load(open(path)).items()}


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Average precision for one concept; None if it has no positives."""
    n_pos = float(labels.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    lab = labels[order].astype(np.float64)
    tp = np.cumsum(lab)
    prec = tp / (np.arange(len(lab)) + 1)
    return float((prec * lab).sum() / n_pos)


def _score_concepts(y_pred: torch.Tensor, scores: torch.Tensor, Y: torch.Tensor,
                    names: List[str]) -> dict:
    """Multi-label concept-detection metrics: micro/macro-F1 (the ImageCLEF
    metric) + mAP over concepts with at least one positive."""
    P = y_pred.cpu().long().numpy()
    Yt = Y.cpu().long().numpy()
    Sn = scores.cpu().float().numpy()
    tp = int(((P == 1) & (Yt == 1)).sum())
    fp = int(((P == 1) & (Yt == 0)).sum())
    fn = int(((P == 0) & (Yt == 1)).sum())
    micro_p = tp / (tp + fp) if tp + fp > 0 else 0.0
    micro_r = tp / (tp + fn) if tp + fn > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r > 0 else 0.0
    f1s, aps = [], []
    per_concept: Dict[str, dict] = {}
    for j, name in enumerate(names):
        tpj = int(((P[:, j] == 1) & (Yt[:, j] == 1)).sum())
        fpj = int(((P[:, j] == 1) & (Yt[:, j] == 0)).sum())
        fnj = int(((P[:, j] == 0) & (Yt[:, j] == 1)).sum())
        pj = tpj / (tpj + fpj) if tpj + fpj > 0 else 0.0
        rj = tpj / (tpj + fnj) if tpj + fnj > 0 else 0.0
        f1j = 2 * pj * rj / (pj + rj) if pj + rj > 0 else 0.0
        f1s.append(f1j)
        ap = _average_precision(Sn[:, j], Yt[:, j])
        if ap is not None:
            aps.append(ap)
        n_pos = int((Yt[:, j] == 1).sum())
        per_concept[name] = {"ap": round(ap, 4) if ap is not None else None,
                             "f1": round(f1j, 4), "n_pos": n_pos}
    return {
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(float(np.mean(f1s)), 4) if f1s else None,
        "map": round(float(np.mean(aps)), 4) if aps else None,
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "n_concepts": len(names),
        "n_concepts_with_pos": len(aps),
        "n_val": int(Yt.shape[0]),
        "per_concept": per_concept,
    }


def _legacy_priv(task: str, score: dict) -> dict:
    """The ONLY classification-attack columns broadcast onto the shared
    summary.csv — exactly the keys prior modality_attack/attribute_attack runs
    already emitted (the aligned+zeroshot cell). Keeping this set fixed means
    re-running into an existing OUTPUT_ROOT appends rows whose columns match the
    existing header, so summary.csv is never corrupted by column drift. The full
    {space × readout} grid lives in summary_classification_attack.csv + the
    per-task JSON instead."""
    if task == "modality_attack":
        return {"priv_modality_attack_acc": score.get("acc")}
    if task == "cui_attack":
        return {"priv_cui_attack_micro_f1": score.get("micro_f1"),
                "priv_cui_attack_map": score.get("map")}
    return {"priv_attr_attack_mean_acc": score.get("mean_acc"),
            "priv_attr_attack_mean_bal_acc": score.get("mean_bal_acc"),
            "priv_attr_attack_mean_auc": score.get("mean_auc")}


def eval_classification_attack_full(
    *,
    task: str,                       # "modality_attack" | "attribute_attack"
    readouts: List[str],
    defended_cache: str,
    attack_embeds_dir: Optional[str],
    alignment_dir: str,
    shot_sizes: Optional[str],
    base_image_model: str,           # attack-space CLIP (text tower for zero-shot)
    val_dict_path: str,
    canonical_ids_val: List[str],
    train_dict_path: Optional[str],
    canonical_ids_train: Optional[List[str]],
    device: torch.device,
    eval_split: str = "val",
    train_split: str = "train",
    probe_train_split: Optional[str] = None,
    attribute_meta_path: Optional[str] = None,
    cui_names_path: Optional[str] = None,
    cui_top_k: int = 100,
    cui_vocab_split: str = "val",
    cui_min_pos: int = 1,
    probe_seed: int = 42,
    probe_mlp_hidden: int = 512,
    probe_mlp_dropout: float = 0.3,
    probe_train_cap: int = 0,
) -> Tuple[dict, dict]:
    """Evaluate classification on {aligned, baseline} × {requested readouts}.

    Returns (full_result, priv_legacy). `full_result` is the rich nested dict
    written to the per-task JSON + summary_classification_attack.csv;
    `priv_legacy` is the small fixed set of legacy alias columns merged into the
    shared summary.csv (see _legacy_priv — keeps that header stable)."""
    need_train = any(r.startswith("probe") for r in readouts)
    W, W_path = _load_W_for_attack(alignment_dir, shot_sizes, device)

    # ---- assemble embedding matrices per available space --------------------
    spaces: Dict[str, Dict[str, torch.Tensor]] = {}
    notes: Dict[str, str] = {}

    pts = probe_train_split or train_split

    # aligned: defended victim @ W (always available — W is required). The probe
    # is NOT trained in this space, so we only need val here (training on Vtr@W
    # would require victim train embeddings; see baseline note below).
    V_val = _load_split_embeddings(defended_cache, eval_split, canonical_ids_val, device)
    if V_val.shape[1] != W.shape[0]:
        raise SystemExit(f"victim dim {V_val.shape[1]} != W input dim {W.shape[0]}.")
    spaces["aligned"] = {"val": F.normalize(V_val @ W, p=2, dim=-1)}

    # baseline: true attack-space embeddings (the attacker's own clip-base
    # encoder). The probe TRAINS here — on the (possibly full) probe-train split
    # `pts` — and is then evaluated on EVERY space's val: the oracle baseline val
    # and the recovered aligned val (V@W). Probe training therefore needs only
    # the attack encoder, never victim train embeddings, so it scales to the
    # whole train split while W stays calibrated on a small few-shot set.
    probe_train_X: Optional[torch.Tensor] = None
    if attack_embeds_dir:
        try:
            spaces["baseline"] = {"val": _load_split_embeddings(
                attack_embeds_dir, eval_split, canonical_ids_val, device)}
        except FileNotFoundError as exc:
            notes["baseline"] = f"attack embeddings not found: {exc}"
        if need_train and canonical_ids_train is not None:
            try:
                probe_train_X = _load_split_embeddings(
                    attack_embeds_dir, pts, canonical_ids_train, device)
            except FileNotFoundError as exc:
                notes["probe"] = (f"attack-space train cache for probe not found "
                                  f"(attack_embeds_dir/{pts}/): {exc}")
    else:
        notes["baseline"] = "no --attack_embeds_dir; baseline (oracle) skipped."
    if need_train and probe_train_X is None and "probe" not in notes:
        notes["probe"] = ("probe needs --attack_embeds_dir with a "
                          f"{pts}/ split; probe readout skipped.")

    # ---- labels -------------------------------------------------------------
    text_modules = load_hf_clip_modules(base_image_model, device)
    full_meta: dict = {}
    if task == "modality_attack":
        y_val, names = _modality_y(val_dict_path, canonical_ids_val)
        y_train = None
        if need_train and train_dict_path and canonical_ids_train is not None:
            y_train, _ = _modality_y(train_dict_path, canonical_ids_train)
        C, _ = _modality_centroids(text_modules, device)
        num_classes = len(names)
    elif task == "attribute_attack":
        if not attribute_meta_path or not os.path.exists(attribute_meta_path):
            raise SystemExit(f"attribute_attack needs --attribute_meta_path; got {attribute_meta_path!r}")
        meta = json.load(open(attribute_meta_path))
        attr_names = meta["names"]
        pos_t = meta.get("templates", {}).get("positive", "a photo of a person with {}")
        neg_t = meta.get("templates", {}).get("negative", "a photo of a person without {}")
        Y_val = _attribute_Y(val_dict_path, canonical_ids_val, attr_names)
        Y_train = None
        if need_train and train_dict_path and canonical_ids_train is not None:
            Y_train = _attribute_Y(train_dict_path, canonical_ids_train, attr_names)
        P, Nn = _attribute_prompt_embeds(text_modules, attr_names, pos_t, neg_t, device)
    elif task == "cui_attack":
        # Vocabulary = the concepts in the EVAL (val) split by default, so every
        # scored concept has val positives (AP defined); the probe still trains
        # on ALL train data. Multi-label, scored with F1/mAP.
        attr_names, va_cnt, tr_cnt = _cui_vocab(
            train_dict_path, val_dict_path,
            top_k=cui_top_k, split=cui_vocab_split, min_count=cui_min_pos)
        if not attr_names:
            raise SystemExit(
                f"no CUIs (min_count={cui_min_pos}) in split={cui_vocab_split!r}; "
                f"re-run augment_rocov2_cui so the dicts carry 'cui'.")
        Y_val = _cui_Y(val_dict_path, canonical_ids_val, attr_names)
        Y_train = None
        if need_train and train_dict_path and canonical_ids_train is not None:
            Y_train = _cui_Y(train_dict_path, canonical_ids_train, attr_names)
        # How many of the scored concepts are actually learnable (have train
        # positives)? Concepts absent from train can't be probed → score at
        # chance, so surfacing this makes a train-coverage gap obvious.
        trainable = sum(1 for c in attr_names if tr_cnt.get(c, 0) > 0)
        # Zero-shot needs CUI→name strings; without them, only the probe runs.
        P = Nn = None
        cui_names = _load_cui_names(cui_names_path)
        n_missing = 0
        if "zeroshot" in readouts and cui_names:
            names_txt = []
            for c in attr_names:
                nm = cui_names.get(c)
                if nm is None:
                    n_missing += 1
                    nm = c
                names_txt.append(nm)
            P, Nn = _attribute_prompt_embeds(
                text_modules, names_txt,
                "a radiograph showing {}", "a radiograph without {}", device)
        full_meta = {"cui_vocab_size": len(attr_names), "cui_top_k": cui_top_k,
                     "cui_vocab_split": cui_vocab_split, "cui_min_pos": cui_min_pos,
                     "cui_trainable_concepts": trainable,
                     "cui_missing_names": n_missing,
                     "cui_zeroshot_available": bool(P is not None)}
    else:
        raise ValueError(f"unknown classification-attack task: {task!r}")

    # Optional cap on probe-train rows (speed + smaller-shot attacker). Seeded
    # subsample applied consistently to X and whichever label tensor the task
    # built, so rows stay aligned. 0 = use all rows.
    if probe_train_cap and probe_train_X is not None and \
            probe_train_X.shape[0] > probe_train_cap:
        orig_n = probe_train_X.shape[0]
        g = torch.Generator().manual_seed(probe_seed)
        keep = torch.randperm(orig_n, generator=g)[:probe_train_cap]
        probe_train_X = probe_train_X[keep]
        _yt = locals().get("y_train")
        _Yt = locals().get("Y_train")
        if _yt is not None:
            y_train = _yt[keep]
        if _Yt is not None:
            Y_train = _Yt[keep]
        notes["probe_train_cap"] = f"{probe_train_cap} of {orig_n} rows"

    # ---- evaluate every (space, readout) cell -------------------------------
    full: dict = {"task": task, "W_path": W_path, "spaces": {}, "notes": notes,
                  "n_val": len(canonical_ids_val), "readouts": list(readouts)}
    if task == "cui_attack":
        full.update(full_meta)
    priv_legacy: dict = {}
    for space, mats in spaces.items():
        full["spaces"][space] = {}
        for readout in readouts:
            # probe / probe_mlp share data + training protocol; only the head
            # architecture differs (reviewer C1 lower-bound check).
            probe_kw = {"seed": probe_seed, "dropout": probe_mlp_dropout,
                        "arch": "mlp" if readout == "probe_mlp" else "linear",
                        "hidden": probe_mlp_hidden}
            try:
                # The probe always trains on the attack-space train matrix
                # (probe_train_X) and is scored on this space's val — so the
                # same attacker-encoder classifier is applied to the oracle
                # baseline val and the recovered aligned val.
                if task == "modality_attack":
                    if readout == "zeroshot":
                        S = mats["val"] @ C.T           # (N, C) class similarities
                        y_pred = S.argmax(dim=1)
                    else:  # probe / probe_mlp
                        if probe_train_X is None or y_train is None:
                            full["spaces"][space][readout] = {"note": "no attack-space train for probe"}
                            continue
                        y_pred, S = _fit_probe_multiclass(
                            probe_train_X, y_train, mats["val"], num_classes,
                            device, return_scores=True, **probe_kw)
                    score = _score_modality(y_pred, y_val, names, scores=S)
                elif task == "attribute_attack":
                    if readout == "zeroshot":
                        S = (mats["val"] @ P.T) - (mats["val"] @ Nn.T)   # continuous margin
                    else:  # probe / probe_mlp
                        if probe_train_X is None or Y_train is None:
                            full["spaces"][space][readout] = {"note": "no attack-space train for probe"}
                            continue
                        S = _fit_probe_multilabel(
                            probe_train_X, Y_train, mats["val"], device, **probe_kw)
                    score = _score_attribute((S > 0).long(), S, Y_val, attr_names)
                else:  # cui_attack (multi-label concept detection)
                    if readout == "zeroshot":
                        if P is None:
                            full["spaces"][space][readout] = {
                                "note": "no --cui_names_path; zero-shot needs CUI→name strings"}
                            continue
                        S = (mats["val"] @ P.T) - (mats["val"] @ Nn.T)
                    else:  # probe / probe_mlp
                        if probe_train_X is None or Y_train is None:
                            full["spaces"][space][readout] = {"note": "no attack-space train for probe"}
                            continue
                        S = _fit_probe_multilabel(
                            probe_train_X, Y_train, mats["val"], device, **probe_kw)
                    score = _score_concepts((S > 0).long(), S, Y_val, attr_names)
            except Exception as exc:  # noqa: BLE001
                full["spaces"][space][readout] = {"error": str(exc)}
                continue
            full["spaces"][space][readout] = score
            # Only the aligned+zeroshot cell feeds the shared summary.csv (fixed
            # legacy columns); everything else stays in the dedicated CSV/JSON.
            if space == "aligned" and readout == "zeroshot":
                priv_legacy.update(_legacy_priv(task, score))
    return full, priv_legacy


# ============================================================================
# Pipeline orchestration (subprocess wrappers, unchanged from run_rocov2_defense)
# ============================================================================
def _run(cmd: List[str], log_path: str) -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print(f"\n$ {' '.join(cmd)}", flush=True)
    with open(log_path, "ab", buffering=0) as logf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            logf.write(line)
        rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"Command failed ({rc}): {' '.join(cmd)}")


def step_apply_defense(source_cache: str, defense_spec: str, output_cache: str,
                       seed: int, log_dir: str,
                       splits: Optional[str] = None) -> None:
    """Apply a defense to every requested split. Incremental: if defense_meta.json
    already exists, only missing splits are defended (so a later eval_split like
    'valfull' added after the initial train+val pass gets filled in)."""
    # Per-split presence check: if every requested split is already on disk,
    # there's nothing to do.
    if os.path.exists(os.path.join(output_cache, "defense_meta.json")) and splits:
        want = [s.strip() for s in splits.split(",") if s.strip()]
        if all(os.path.exists(os.path.join(output_cache, s, f"{s}.npy")) for s in want):
            print(f"[skip] defended cache already at {output_cache} (splits={want})")
            return
    cmd = [
        sys.executable, "-m", "src.image_inversion.apply_defense_to_embeddings",
        "--source_cache", source_cache,
        "--defense_spec", defense_spec,
        "--output_cache", output_cache,
        "--seed", str(seed),
    ]
    if splits:
        cmd += ["--splits", splits]
    _run(cmd, os.path.join(log_dir, "apply_defense.log"))


def step_refit_alignment(dataset: str, new_image_model: str, base_image_model: str,
                         defended_cache: str, base_embeds_dir: Optional[str],
                         shot_sizes: str, lambda_reg: float, batch_size: int,
                         num_val_samples: int, output_dir: str, log_dir: str) -> None:
    # Fit only the MISSING shot sizes. (Old behaviour skipped if ANY W existed,
    # so re-running with a wider --shot_sizes never added the new N's — e.g. a
    # W_N1 from a test froze the whole few-shot sweep at N=1.)
    existing_ns = {p[len("W_N"):-len(".pt")] for p in os.listdir(output_dir)
                   if p.startswith("W_N") and p.endswith(".pt")} if os.path.isdir(output_dir) else set()
    wanted_ns = [s.strip() for s in shot_sizes.split(",") if s.strip()]
    missing = [n for n in wanted_ns if n not in existing_ns]
    if not missing:
        print(f"[skip] alignment already at {output_dir} (all N present: {sorted(existing_ns)})")
        return
    if existing_ns:
        print(f"[refit] {output_dir}: have N={sorted(existing_ns)}, fitting missing N={missing}")
    shot_sizes = ",".join(missing)
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        sys.executable, "-m", "src.image_inversion.compute_image_alignment",
        "--new_image_model", new_image_model,
        "--base_image_model", base_image_model,
        "--dataset", dataset,
        "--shot_sizes", shot_sizes,
        "--num_val_samples", str(num_val_samples),
        "--lambda_reg", str(lambda_reg),
        "--batch_size", str(batch_size),
        "--new_embeds_dir", defended_cache,
        "--output_dir", output_dir,
    ]
    if base_embeds_dir:
        cmd += ["--base_embeds_dir", base_embeds_dir]
    # compute_image_alignment OVERWRITES alignment_summary.json with only the N's
    # in this (incremental) call. Snapshot the prior summary and merge afterward so
    # an incremental refit keeps the cos/mse rows for the already-fit N's too.
    summ = os.path.join(output_dir, "alignment_summary.json")
    prior = {}
    if os.path.exists(summ):
        try:
            prior = json.load(open(summ))
        except Exception:  # noqa: BLE001
            prior = {}
    _run(cmd, os.path.join(log_dir, "refit_alignment.log"))
    if prior and os.path.exists(summ):
        try:
            new = json.load(open(summ))
            merged = {**prior, **new}      # new N's win; old N's preserved
            json.dump(merged, open(summ, "w"), indent=2)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] could not merge alignment_summary ({exc})")


def _attack_param_tag(args) -> str:
    """Filesystem-safe slug encoding the attack pipeline + its hyperparameters,
    so different decoding configs land in separate dirs instead of overwriting
    (or being silently skipped by --skip_existing) each other.

      clip_rerank → clip_rerank_k{cands}_cw{clip_w}_lw{lm_w}_b{beams}
      beam        → beam_b{beams}
      zeroclip_refine → zeroclip_it{iters}_k{cands}_step{ss}_b{bi}-{bf}
    """
    def _f(x):  # 0.05 -> 0p05, 1.0 -> 1p0
        return str(x).replace(".", "p").replace("-", "m")
    p = args.attack_pipeline
    if p == "clip_rerank":
        return (f"clip_rerank_k{args.rerank_num_candidates}"
                f"_cw{_f(args.rerank_clip_weight)}_lw{_f(args.rerank_lm_weight)}"
                f"_b{args.gen_num_beams}")
    if p == "beam":
        return f"beam_b{args.gen_num_beams}"
    if p == "zeroclip_refine":
        return (f"zeroclip_it{args.num_iterations}_k{args.num_candidates}"
                f"_step{_f(args.stepsize)}"
                f"_b{args.num_beams_initial}-{args.num_beams_final}")
    return p


def _filter_W_paths(alignment_dir: str, shot_sizes: Optional[str]) -> List[str]:
    """Keep only W_N{n}.pt where n ∈ shot_sizes (avoids running leftover
    W_N1/W_N10/... from prior multi-N ablations)."""
    wanted_ns = None
    if shot_sizes:
        wanted_ns = {n.strip() for n in shot_sizes.split(",") if n.strip()}
    W_paths = []
    for p in sorted(os.listdir(alignment_dir)):
        if not (p.startswith("W_N") and p.endswith(".pt")):
            continue
        n_str = p[len("W_N"): -len(".pt")]
        if wanted_ns is not None and n_str not in wanted_ns:
            continue
        W_paths.append(os.path.join(alignment_dir, p))
    if not W_paths:
        listed = ", ".join(sorted(os.listdir(alignment_dir)))
        raise SystemExit(
            f"No W_N*.pt matching shot_sizes={shot_sizes!r} under "
            f"{alignment_dir} (saw: {listed})"
        )
    return W_paths


def step_run_attack(dataset: str, base_checkpoint: str, defended_cache: str,
                    alignment_dir: str, val_token_path: str, output_root: str,
                    num_iterations: str, num_candidates: str, num_beams_initial: str,
                    num_beams_final: str, stepsize: str, num_val_samples: int,
                    batch_size: int, log_dir: str,
                    eval_split: str = "val",
                    shot_sizes: Optional[str] = None,
                    attack_pipeline: str = "clip_rerank",
                    new_image_model: str = "",
                    base_image_model: str = "openai/clip-vit-base-patch32",
                    text_model: str = "google/flan-t5-small",
                    decoder_arch: str = "v1",
                    gen_num_beams: int = 5,
                    gen_repetition_penalty: float = 1.2,
                    gen_length_penalty: float = 1.0,
                    gen_no_repeat_ngram_size: int = 3,
                    rerank_num_candidates: int = 5,
                    rerank_clip_weight: float = 1.0,
                    rerank_lm_weight: float = 0.05,
                    val_image_dir: Optional[str] = None) -> None:
    W_paths = _filter_W_paths(alignment_dir, shot_sizes)

    if attack_pipeline == "zeroclip_refine":
        cmd = [
            sys.executable, "-m", "src.image_inversion.eval_zeroclip_a2",
            "--alignment_paths", *W_paths,
            "--base_checkpoint", base_checkpoint,
            "--dataset", dataset,
            "--val_token_path", val_token_path,
            "--num_val_samples", str(num_val_samples),
            "--batch_size", str(batch_size),
            "--new_embeds_dir", defended_cache,
            "--num_iterations", num_iterations,
            "--num_candidates", num_candidates,
            "--num_beams_initial", num_beams_initial,
            "--num_beams_final", num_beams_final,
            "--stepsize", stepsize,
            "--output_root", output_root,
            "--eval_split", eval_split,
            "--skip_existing",
        ]
    else:
        # clip_rerank / beam via eval_aligned (approach 2, cache-driven).
        # Reranks in the ATTACK joint space (base CLIP text tower), so works
        # for commercial victims too — the victim text tower is never needed.
        # Pin the eval set to the canonical {eval_split}_image_ids.json (the
        # cache's id universe). Without this, eval_aligned derives ids from
        # val_dict.json keys, which for ROCOv2 is the full 9903-caption val
        # set — its head-500 doesn't match the canonical 1000-id cache.
        canonical_ids_path = os.path.join(dataset, f"{eval_split}_image_ids.json")
        cmd = [
            sys.executable, "-m", "src.image_inversion.eval_aligned",
            "--approach", "2",
            "--decoding_pipelines", attack_pipeline,
            "--alignment_paths", *W_paths,
            "--base_checkpoint", base_checkpoint,
            "--new_image_model", new_image_model,
            "--base_image_model", base_image_model,
            "--text_model", text_model,
            "--decoder_arch", decoder_arch,
            "--dataset", dataset,
            "--val_token_path", val_token_path,
            "--val_indices_path", canonical_ids_path,
            "--new_embeds_dir", defended_cache,
            "--cache_split", eval_split,
            "--num_val_samples", str(num_val_samples),
            "--batch_size", str(batch_size),
            "--generation_num_beams", str(gen_num_beams),
            "--generation_repetition_penalty", str(gen_repetition_penalty),
            "--generation_length_penalty", str(gen_length_penalty),
            "--generation_no_repeat_ngram_size", str(gen_no_repeat_ngram_size),
            "--rerank_num_candidates", str(rerank_num_candidates),
            "--rerank_clip_weight", str(rerank_clip_weight),
            "--rerank_lm_weight", str(rerank_lm_weight),
            "--output_dir", output_root,
            "--defense", "none",
            "--multi_reference_eval",   # also emit *_multiref (max-over-refs); ==single-ref when 1 cap/img
            "--skip_existing",
        ]
        if val_image_dir:
            cmd += ["--val_image_dir", val_image_dir]
    _run(cmd, os.path.join(log_dir, "attack.log"))


# ============================================================================
# CSV aggregation
# ============================================================================
# Substrings used to pull privacy (attack-quality) scores out of the eval
# metrics JSON. Matched as case-insensitive substrings of each metric key, so
# "bleu" captures bleu / bleu_multiref / bleu_oracle / sacrebleu, and "rouge"
# captures rougeL / rouge1 / rouge2 and their multiref/oracle variants.
PRIVACY_KEYS = ("cider", "bleu", "rouge", "sacrebleu", "meteor")


def _flatten_privacy(metrics: dict) -> dict:
    flat: dict = {}
    scores = metrics.get("scores", metrics)
    for k, v in scores.items():
        if isinstance(v, (int, float)) and any(t in k.lower() for t in PRIVACY_KEYS):
            flat[f"priv_{k}"] = v
    return flat


def _find_n_metrics(attack_root: str) -> List[Tuple[str, str, str]]:
    """Walk the attack tree and return (attack_pipeline, n_tag, metrics_path)
    for every metrics_approach2.json under a W_N* directory.

    Keyed by (pipeline, n_tag) rather than n_tag alone, so multiple attack
    pipelines (clip_rerank, beam, zeroclip_refine) coexisting in the same tree
    are all captured instead of collapsing onto the first one found."""
    seen: set = set()
    out: List[Tuple[str, str, str]] = []
    for dirpath, _, files in os.walk(attack_root):
        if "metrics_approach2.json" not in files:
            continue
        n_tag = os.path.basename(dirpath)
        if not n_tag.startswith("W_N"):
            continue
        mpath = os.path.join(dirpath, "metrics_approach2.json")
        pipeline = "?"
        try:
            with open(mpath) as f:
                pipeline = json.load(f).get("decoding_pipeline", "?")
        except Exception:  # noqa: BLE001
            pass
        key = (pipeline, n_tag)
        if key in seen:
            continue
        seen.add(key)
        out.append((pipeline, n_tag, mpath))
    return out


def append_summary_rows(csv_path: str, defense_str: str, defense_tag_str: str,
                        utilities: List[dict], attack_root: Optional[str],
                        class_attack_priv: Optional[dict] = None) -> None:
    """One row per (defense × attack_pipeline × N × task_type). When the attack
    stage is skipped, N is -1, attack_pipeline is blank, priv_* columns blank.

    class_attack_priv: optional dict of priv_<task>_acc columns (CapRecover-style
    classification attack on the aligned embedding) — a per-defense scalar set,
    broadcast onto every row for this defense."""
    class_attack_priv = class_attack_priv or {}
    # (attack_pipeline, n_tag) → flattened privacy scores.
    priv_by_cell: List[Tuple[str, str, dict]] = []
    if attack_root and os.path.isdir(attack_root):
        for pipeline, n_tag, mpath in sorted(_find_n_metrics(attack_root)):
            with open(mpath) as f:
                mdata = json.load(f)
            priv_by_cell.append((pipeline, n_tag, _flatten_privacy(mdata)))

    rows = []
    if not priv_by_cell:
        priv_by_cell = [("", "", {})]                       # one synthetic row, no privacy
    for pipeline, n_tag, priv in priv_by_cell:
        if not utilities:
            rows.append({
                "defense_spec": defense_str,
                "defense_tag": defense_tag_str,
                "attack_pipeline": pipeline,
                "task": "",
                "N_tag": n_tag,
                "N": int(n_tag.replace("W_N", "")) if n_tag else -1,
                **priv,
                **class_attack_priv,
            })
            continue
        for util in utilities:
            util_flat = {k: v for k, v in util.items()
                         if isinstance(v, (int, float, str)) or v is None}
            util_flat.pop("modality_per_class", None)
            util_flat.pop("attr_per_attribute", None)
            row = {
                "defense_spec": defense_str,
                "defense_tag": defense_tag_str,
                "attack_pipeline": pipeline,
                "task": util.get("task", "?"),
                "N_tag": n_tag,
                "N": int(n_tag.replace("W_N", "")) if n_tag else -1,
                **priv,
                **class_attack_priv,
                **{f"util_{k}": v for k, v in util_flat.items() if k != "task"},
            }
            rows.append(row)

    if not rows:
        return
    all_keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in all_keys:
                all_keys.append(k)
    write_header = not os.path.exists(csv_path)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Appended {len(rows)} row(s) → {csv_path}")


# Stable, fixed-schema columns for the dedicated classification-attack summary.
# Written to its OWN file (summary_classification_attack.csv) so the rich
# {space × readout} grid never touches the shared summary.csv header.
_CLASS_SUMMARY_FIELDS = [
    "defense_spec", "defense_tag", "N", "task", "space", "readout",
    "acc", "bal_acc", "mean_auc",                      # modality / attribute
    "micro_f1", "macro_f1", "map", "micro_precision", "micro_recall",  # cui
    "n_val", "n_labeled", "n_concepts", "W_path",
]


def append_classification_summary(csv_path: str, defense_str: str,
                                  defense_tag_str: str, full: dict,
                                  N: Optional[int] = None) -> None:
    """One row per (space × readout) cell from eval_classification_attack_full.
    Fixed schema (a superset across all tasks) → safe to append across re-runs
    without header drift; columns irrelevant to a task are just blank. N is the
    alignment shot size (few-shot sweep)."""
    rows = []
    task = full.get("task", "?")
    for space, readouts in full.get("spaces", {}).items():
        for readout, score in readouts.items():
            if not isinstance(score, dict):
                continue
            rows.append({
                "defense_spec": defense_str, "defense_tag": defense_tag_str,
                "N": N, "task": task, "space": space, "readout": readout,
                "acc": score.get("acc", score.get("mean_acc")),
                "bal_acc": score.get("mean_bal_acc"),
                "mean_auc": score.get("mean_auc"),
                "micro_f1": score.get("micro_f1"), "macro_f1": score.get("macro_f1"),
                "map": score.get("map"),
                "micro_precision": score.get("micro_precision"),
                "micro_recall": score.get("micro_recall"),
                "n_val": full.get("n_val"), "n_labeled": score.get("n_labeled"),
                "n_concepts": score.get("n_concepts"),
                "W_path": full.get("W_path"),
            })
    if not rows:
        return
    write_header = not os.path.exists(csv_path)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_CLASS_SUMMARY_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Appended {len(rows)} classification row(s) → {csv_path}")


# ============================================================================
# CLI
# ============================================================================
TASK_TYPES = ("caption_retrieval", "modality_classification", "attribute_classification")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task_types", type=str, default="",
                   help=f"Comma-separated subset of {TASK_TYPES}. Multiple are "
                        f"computed on the same defended cache. Required unless "
                        f"--skip_utility is set.")
    p.add_argument("--skip_utility", action="store_true",
                   help="Skip the utility stage. Use this for commercial "
                        "victims (cohere/gemini2/nvidia) whose text encoder "
                        "isn't loadable via load_hf_clip_modules — only "
                        "privacy rows get emitted to summary.csv.")
    p.add_argument("--reuse_existing_utility", action="store_true",
                   help="Reuse a previously-written utility_<task>.json instead "
                        "of recomputing it. Use when re-running ONLY the attack "
                        "stage (e.g. after an attack-side fix) to keep the "
                        "summary's util_* columns without recomputing utility.")
    p.add_argument("--source_cache", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--new_image_model", type=str, required=True)
    p.add_argument("--base_image_model", type=str, required=True)
    p.add_argument("--base_embeds_dir", type=str, default=None)
    p.add_argument("--defense_specs", type=str, required=True)
    p.add_argument("--output_root", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--ks", type=str, default="1,5,10")

    # Attack-side knobs (only used when not --skip_attack).
    p.add_argument("--skip_attack", action="store_true",
                   help="Skip apply_defense + refit_W + attack stages. Utility "
                        "is still computed (on the clean source_cache for the "
                        "'none' defense, on a fresh defended cache otherwise).")
    p.add_argument("--base_checkpoint", type=str, default=None,
                   help="Trained A2 base I2T checkpoint. Required unless --skip_attack.")
    p.add_argument("--clean_alignment_dir", type=str, default=None,
                   help="Pre-fit W on the CLEAN cache, used by the 'none' "
                        "baseline. Optional; if unset, the 'none' row reports "
                        "utility only.")
    p.add_argument("--no_refit", action="store_true",
                   help="Asymmetric threat model: apply the defense to the "
                        "served cache but attack with the CLEAN pre-fit W "
                        "(from --clean_alignment_dir) instead of refitting per "
                        "defense. For cross-domain eval with no train split "
                        "(e.g. NoCaps test). Requires --clean_alignment_dir.")
    p.add_argument("--shot_sizes", type=str, default="1,10,100,1000,10000")
    p.add_argument("--num_val_samples", type=int, default=500)
    p.add_argument("--alignment_batch", type=int, default=128)
    p.add_argument("--lambda_reg", type=float, default=1e-3)
    p.add_argument("--eval_batch_size", type=int, default=16)

    # Attack pipeline selector.
    p.add_argument("--attack_pipeline", type=str, default="clip_rerank",
                   choices=["clip_rerank", "beam", "zeroclip_refine"],
                   help="Inversion-attack decoding pipeline. clip_rerank (default) "
                        "= beam search to N candidates then CLIP-text rerank in "
                        "attack space (via eval_aligned). beam = vanilla beam, no "
                        "rerank. zeroclip_refine = PPLM-style iterative refine "
                        "(via eval_zeroclip_a2).")
    # zeroclip_refine-only knobs.
    p.add_argument("--num_iterations", type=str, default="5")
    p.add_argument("--num_candidates", type=str, default="5")
    p.add_argument("--num_beams_initial", type=str, default="5")
    p.add_argument("--num_beams_final", type=str, default="5")
    p.add_argument("--stepsize", type=str, default="0.3")
    # clip_rerank / beam knobs (eval_aligned).
    p.add_argument("--text_model", type=str, default="google/flan-t5-small")
    p.add_argument("--decoder_arch", type=str, default="v1")
    p.add_argument("--gen_num_beams", type=int, default=5)
    p.add_argument("--gen_repetition_penalty", type=float, default=1.2)
    p.add_argument("--gen_length_penalty", type=float, default=1.0)
    p.add_argument("--gen_no_repeat_ngram_size", type=int, default=3)
    p.add_argument("--rerank_num_candidates", type=int, default=5)
    p.add_argument("--rerank_clip_weight", type=float, default=1.0)
    p.add_argument("--rerank_lm_weight", type=float, default=0.05)

    # Per-task knobs.
    p.add_argument("--captions_per_image", type=int, default=1,
                   help="caption_retrieval: how many caption references per "
                        "image to include in the retrieval pool. Use 5 for "
                        "Flickr30K/COCO, 1 for ROCOv2.")
    p.add_argument("--attribute_meta_path", type=str, default=None,
                   help="attribute_classification: JSON with 'names' and "
                        "optional 'templates'. Defaults to "
                        "{dataset}/attributes_meta.json.")
    p.add_argument("--attack_classification_tasks", type=str, default="",
                   help="Comma-separated CapRecover-style classification ATTACKS "
                        "on the aligned embedding (V@W in attack space): "
                        "modality_attack (ROCOv2 6-class) | cui_attack (ROCOv2 "
                        "UMLS concept detection, multi-label) | attribute_attack "
                        "(CelebA 40-attr). Emits priv_* columns. Needs the same "
                        "alignment W as the caption attack.")
    p.add_argument("--cui_names_path", type=str, default=None,
                   help="cui_attack: JSON {CUI: preferred-name} for the zero-shot "
                        "readout's concept prompts. Without it, only the probe "
                        "readout runs (it needs CUI codes, not names). Default: "
                        "{dataset}/cui_names.json if present.")
    p.add_argument("--cui_top_k", type=int, default=100,
                   help="cui_attack: score the K most frequent CUIs in the vocab "
                        "split (<=0 = all). Default 100.")
    p.add_argument("--cui_vocab_split", type=str, default="val",
                   choices=["val", "train", "union"],
                   help="cui_attack: which split defines the concept vocabulary. "
                        "'val' (default) = score the eval split's concepts (every "
                        "AP defined); 'train' = legacy top-K-frequent-in-train; "
                        "'union' = both. The probe always trains on the train split.")
    p.add_argument("--cui_min_pos", type=int, default=1,
                   help="cui_attack: drop concepts with fewer than this many "
                        "positives in the vocab split. Default 1.")
    p.add_argument("--classification_shot_sizes", type=str, default="",
                   help="Few-shot sweep for the classification attack: comma-sep "
                        "Ns (e.g. 1,10,100,1000,10000), each using its own refit "
                        "W_N{n}.pt. Default '' = use --shot_sizes. Only Ns with a "
                        "fitted W are run. summary.csv's legacy column reflects "
                        "the largest N; the full sweep is in "
                        "summary_classification_attack.csv (N column).")
    p.add_argument("--classification_readouts", type=str, default="zeroshot,probe",
                   help="Readouts for --attack_classification_tasks: any of "
                        "zeroshot,probe,probe_mlp. zeroshot = cosine to class-prompt "
                        "text embeddings; probe = linear probe trained on the train "
                        "split of the SAME embedding space (needs a train cache); "
                        "probe_mlp = same data/protocol with a 1-hidden-layer ReLU "
                        "MLP head (reviewer C1 non-linear probe).")
    p.add_argument("--probe_mlp_hidden", type=int, default=512,
                   help="Hidden width of the probe_mlp readout head (default 512).")
    p.add_argument("--probe_mlp_dropout", type=float, default=0.3,
                   help="Dropout for the probe_mlp head; with early stopping keeps the "
                        "MLP from overfitting small few-shot probe-train sets (default 0.3).")
    p.add_argument("--probe_train_cap", type=int, default=0,
                   help="Cap probe-train rows to this many (seeded subsample). "
                        "0 = use all. Smaller = faster + smaller-shot attacker.")
    p.add_argument("--attack_embeds_dir", type=str, default=None,
                   help="Cache of TRUE attack-space image embeddings "
                        "(attack_embeddings/<attack>) with train/ and val/. When "
                        "given, the classification attack also reports the "
                        "'baseline' (oracle) space: classifying the real "
                        "attack-space embedding instead of the aligned V@W.")
    p.add_argument("--skip_caption_attack", action="store_true",
                   help="Run apply_defense + refit_W + classification attacks but "
                        "SKIP the caption-decoding inversion (step_run_attack). "
                        "Use for datasets with no caption inverter (CelebA) so the "
                        "embedding-space classification attack still gets a refit W.")
    p.add_argument("--train_split", type=str, default="train",
                   help="Split used for W few-shot calibration (default 'train').")
    p.add_argument("--probe_train_split", type=str, default="",
                   help="Split whose ATTACK-SPACE (clip-base) embeddings train the "
                        "classification probe. Defaults to --train_split. Set to a "
                        "larger split (e.g. 'trainfull') to train the probe on the "
                        "whole train set while W stays calibrated on a small few-shot "
                        "set; requires --attack_embeds_dir to have that split + a "
                        "{split}_dict.json with labels.")
    p.add_argument("--probe_seed", type=int, default=42)
    p.add_argument("--eval_split", type=str, default="val",
                   help="Split name used for image cache, canonical IDs, and "
                        "caption dict. Default 'val'; use 'test' for NoCaps "
                        "(which only has a test split).")
    p.add_argument("--val_image_dir", type=str, default=None,
                   help="Image directory forwarded to eval_aligned (clip_rerank/"
                        "beam). In cache mode images aren't actually used, but "
                        "pointing this at the real folder (e.g. NoCaps "
                        "data/nocaps/images_test) avoids per-image 'not found' "
                        "warnings. Default: eval_aligned uses {dataset}/images.")
    p.add_argument("--text_cache_dir", type=str, default=None,
                   help="Directory of cached commercial-victim TEXT embeddings "
                        "(produced by src.data_prep.extract_text_embeds). "
                        "Required when --new_image_model is a commercial victim "
                        "(cohere / gemini2 / nvidia) and --task_types includes "
                        "caption_retrieval. Expected layout: "
                        "<dir>/<split>/{<split>.npy, <split>_caption_map.json}.")

    args = p.parse_args()
    args.task_types = [t.strip() for t in args.task_types.split(",") if t.strip()]
    for t in args.task_types:
        if t not in TASK_TYPES:
            raise SystemExit(f"Unknown --task_types {t!r}; pick from {TASK_TYPES}.")
    args.attack_classification_tasks = [
        t.strip() for t in args.attack_classification_tasks.split(",") if t.strip()
    ]
    _valid_ca = ("modality_attack", "attribute_attack", "cui_attack")
    for t in args.attack_classification_tasks:
        if t not in _valid_ca:
            raise SystemExit(f"Unknown --attack_classification_tasks {t!r}; pick from {_valid_ca}.")
    args.classification_readouts = [
        r.strip() for r in args.classification_readouts.split(",") if r.strip()
    ]
    for r in args.classification_readouts:
        if r not in CLASS_READOUTS:
            raise SystemExit(f"Unknown --classification_readouts {r!r}; pick from {CLASS_READOUTS}.")
    if ("attribute_attack" in args.attack_classification_tasks
            and args.attribute_meta_path is None):
        args.attribute_meta_path = os.path.join(args.dataset, "attributes_meta.json")
    if ("cui_attack" in args.attack_classification_tasks
            and args.cui_names_path is None):
        _cands = os.path.join(args.dataset, "cui_names.json")
        if os.path.exists(_cands):
            args.cui_names_path = _cands
    if not args.skip_utility and not args.task_types:
        raise SystemExit("--task_types is required unless --skip_utility is set.")
    if args.skip_attack and args.skip_utility:
        raise SystemExit("--skip_attack and --skip_utility together leave nothing to run.")
    if not args.skip_attack and not args.skip_caption_attack and not args.base_checkpoint:
        raise SystemExit(
            "--base_checkpoint is required unless --skip_attack or "
            "--skip_caption_attack is set.")
    if args.no_refit and not args.clean_alignment_dir:
        raise SystemExit("--no_refit requires --clean_alignment_dir (the W to attack with).")
    if "attribute_classification" in args.task_types and args.attribute_meta_path is None:
        args.attribute_meta_path = os.path.join(args.dataset, "attributes_meta.json")
    if (_is_commercial_victim(args.new_image_model)
            and "caption_retrieval" in args.task_types
            and args.text_cache_dir is None):
        raise SystemExit(
            f"--text_cache_dir is required when --new_image_model={args.new_image_model!r} "
            f"and caption_retrieval is in --task_types. Produce the text cache via "
            f"scripts_local/extract_commercial_text_embeds.sh."
        )
    return args


# ============================================================================
# Main
# ============================================================================
def run_one_task(task: str, *, defended_cache: str, val_dict_path: str,
                 canonical_ids: List[str], victim_image_model: str,
                 device: torch.device, ks: List[int], captions_per_image: int,
                 attribute_meta_path: Optional[str],
                 text_cache_dir: Optional[str] = None,
                 eval_split: str = "val") -> dict:
    """Dispatch utility tasks. All three score in VICTIM CLIP joint space
    using the victim text tower — no W is applied. W is the attacker's tool
    and only enters the privacy (inversion-attack) stage."""
    if task == "caption_retrieval":
        return eval_caption_retrieval(
            defended_cache=defended_cache, val_dict_path=val_dict_path,
            canonical_ids=canonical_ids, victim_image_model=victim_image_model,
            device=device, ks=ks, captions_per_image=captions_per_image,
            text_cache_dir=text_cache_dir, eval_split=eval_split,
        )
    if task == "modality_classification":
        return eval_modality_classification(
            defended_cache=defended_cache, val_dict_path=val_dict_path,
            canonical_ids=canonical_ids, victim_image_model=victim_image_model,
            device=device, eval_split=eval_split,
        )
    if task == "attribute_classification":
        return eval_attribute_classification(
            defended_cache=defended_cache, val_dict_path=val_dict_path,
            canonical_ids=canonical_ids,
            attribute_meta_path=attribute_meta_path or "",
            victim_image_model=victim_image_model, device=device,
            eval_split=eval_split,
        )
    raise ValueError(task)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ks = sorted({int(x) for x in args.ks.split(",") if x.strip()})

    val_dict_path = os.path.join(args.dataset, f"{args.eval_split}_dict.json")
    canonical_ids, canon_path = _load_canonical_ids(
        args.dataset, args.source_cache, eval_split=args.eval_split,
    )

    # Train-split canonical ids + dict — needed by the classification probe (it
    # trains on the train split of the chosen space) and by cui_attack (its CUI
    # vocabulary is the top-K most frequent CUIs in the TRAIN dict).
    train_dict_path: Optional[str] = None
    canonical_ids_train: Optional[List[str]] = None
    _need_train = bool(args.attack_classification_tasks) and (
        any(r.startswith("probe") for r in args.classification_readouts)
        or "cui_attack" in args.attack_classification_tasks)
    # Probe trains on the attack-space embeddings of this split (defaults to the
    # W-calibration train split, but can be a larger split like `trainfull` so
    # the classifier sees the whole train set while W stays on a few-shot set).
    probe_train_split = args.probe_train_split or args.train_split
    if _need_train:
        cand = os.path.join(args.dataset, f"{probe_train_split}_dict.json")
        train_dict_path = cand if os.path.exists(cand) else None
        try:
            canonical_ids_train, _ = _load_canonical_ids(
                args.dataset, args.source_cache, eval_split=probe_train_split,
            )
        except SystemExit as exc:
            print(f"[warn] no '{probe_train_split}' canonical ids ({exc}); probe readout will be skipped.")

    os.makedirs(args.output_root, exist_ok=True)
    csv_path = os.path.join(args.output_root, "summary.csv")
    print(f">>> defense pipeline → {args.output_root}")
    print(f"    utility tasks : {args.task_types}")
    print(f"    class. attack : {args.attack_classification_tasks or '(none — pass --attack_classification_tasks)'}"
          f"  readouts={args.classification_readouts}")
    print(f"    attack_embeds : {args.attack_embeds_dir or '(none — baseline/oracle space disabled)'}")
    print(f"    source cache  : {args.source_cache}")
    print(f"    canonical IDs : {canon_path} ({len(canonical_ids)} val)")
    print(f"    encoder pair  : {args.new_image_model}  →  {args.base_image_model}")
    print(f"    defenses      : {args.defense_specs}")
    print(f"    skip_attack   : {args.skip_attack}    skip_caption_attack : {args.skip_caption_attack}")
    print(f"    device        : {device}")
    if not args.attack_classification_tasks:
        print("    [note] no classification attack requested — only the caption "
              "attack + utility will run. Add e.g. "
              "--attack_classification_tasks modality_attack,cui_attack")

    # Splits that need to be defended per spec. Always include the W-refit
    # split (train_split) and the eval split (so V_val @ W is readable from
    # the defended cache). Missing splits in the source are silently skipped
    # inside apply_defense_to_embeddings.
    defense_splits = ",".join(dict.fromkeys(
        s for s in (args.train_split, args.eval_split, "train", "val") if s))

    specs = [s.strip() for s in args.defense_specs.split(",") if s.strip()]
    for raw_spec in specs:
        spec = parse_defense_spec(raw_spec)
        spec_str = defense_spec_str(spec)
        tag = defense_tag(spec)
        per_def_dir = os.path.join(args.output_root, tag)
        log_dir = os.path.join(per_def_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        print(f"\n========== Defense: {spec_str}  (tag={tag}) ==========")
        t0 = time.time()

        # ---- Defense + refit + attack ----------------------------------------
        defended_cache: str
        alignment_dir: Optional[str]
        attack_root: Optional[str] = None

        if spec["type"] == "none":
            defended_cache = args.source_cache
            alignment_dir = args.clean_alignment_dir
            # The 'none' row's W is just W fit on UNDEFENDED embeddings. Ensure every
            # N the attacks will ask for is present: fit the MISSING ones (step_refit
            # fits only missing + merges the summary). If a clean dir is given but
            # lacks some N's (e.g. only W_N1000 but the run sweeps 1,10,100,...), we
            # augment it; if no clean dir (e.g. CelebA), we fit into a per-defense
            # dir. Without this the 'none' row fails/skips for the missing N's.
            need_W = bool(args.attack_classification_tasks) or not (
                args.skip_attack or args.skip_caption_attack)
            # all N's requested by the caption attack (shot_sizes) + classification
            # (classification_shot_sizes or shot_sizes)
            _req = ",".join(dict.fromkeys(
                [s.strip() for s in args.shot_sizes.split(",") if s.strip()]
                + [s.strip() for s in (args.classification_shot_sizes or "").split(",") if s.strip()]))
            if need_W and args.base_embeds_dir:
                if alignment_dir is None or not os.path.isdir(alignment_dir):
                    alignment_dir = os.path.join(per_def_dir, "alignment")
                try:
                    step_refit_alignment(   # fits only the MISSING N's into alignment_dir
                        dataset=args.dataset, new_image_model=args.new_image_model,
                        base_image_model=args.base_image_model,
                        defended_cache=args.source_cache,
                        base_embeds_dir=args.base_embeds_dir,
                        shot_sizes=_req, lambda_reg=args.lambda_reg,
                        batch_size=args.alignment_batch,
                        num_val_samples=args.num_val_samples,
                        output_dir=alignment_dir, log_dir=log_dir,
                    )
                except SystemExit as exc:
                    print(f"[warn] 'none' W refit failed ({exc}); "
                          f"aligned attack for 'none' may be limited to existing N's.")
                    if not (alignment_dir and os.path.isdir(alignment_dir)):
                        alignment_dir = None
        elif args.no_refit:
            # Asymmetric threat model: apply the defense to the served cache,
            # but attack with the CLEAN pre-fit W (no refit). Used for
            # cross-domain eval (e.g. NoCaps test) where there's no train
            # split to refit on. Requires --clean_alignment_dir.
            defended_cache = os.path.join(per_def_dir, "cache")
            alignment_dir = args.clean_alignment_dir
            try:
                step_apply_defense(
                    source_cache=args.source_cache, defense_spec=spec_str,
                    output_cache=defended_cache, seed=args.seed, log_dir=log_dir,
                    splits=defense_splits,
                )
            except SystemExit as exc:
                print(f"[fail] defense {spec_str} aborted at apply_defense: {exc}")
                continue
        elif args.skip_attack:
            # Still produce the defended cache for utility purposes. When a
            # classification ATTACK is requested (e.g. CelebA attribute_attack,
            # which has no caption inverter), reuse the CLEAN W so the attack
            # can align the defended embeddings (asymmetric — no refit).
            defended_cache = os.path.join(per_def_dir, "cache")
            alignment_dir = args.clean_alignment_dir if args.attack_classification_tasks else None
            try:
                step_apply_defense(
                    source_cache=args.source_cache, defense_spec=spec_str,
                    output_cache=defended_cache, seed=args.seed, log_dir=log_dir,
                    splits=defense_splits,
                )
            except SystemExit as exc:
                print(f"[fail] defense {spec_str} aborted at apply_defense: {exc}")
                continue
        else:
            defended_cache = os.path.join(per_def_dir, "cache")
            alignment_dir = os.path.join(per_def_dir, "alignment")
            try:
                step_apply_defense(
                    source_cache=args.source_cache, defense_spec=spec_str,
                    output_cache=defended_cache, seed=args.seed, log_dir=log_dir,
                    splits=defense_splits,
                )
                step_refit_alignment(
                    dataset=args.dataset,
                    new_image_model=args.new_image_model,
                    base_image_model=args.base_image_model,
                    defended_cache=defended_cache,
                    base_embeds_dir=args.base_embeds_dir,
                    shot_sizes=args.shot_sizes, lambda_reg=args.lambda_reg,
                    batch_size=args.alignment_batch,
                    num_val_samples=args.num_val_samples,
                    output_dir=alignment_dir, log_dir=log_dir,
                )
            except SystemExit as exc:
                print(f"[fail] defense {spec_str} aborted at refit: {exc}")
                continue

        if (not args.skip_attack and not args.skip_caption_attack
                and alignment_dir is not None and os.path.isdir(alignment_dir)):
            # Param-tagged so different decoding configs don't overwrite or get
            # skipped over each other under the same defense cell.
            attack_root = os.path.join(per_def_dir, "attack", _attack_param_tag(args))
            try:
                step_run_attack(
                    dataset=args.dataset, base_checkpoint=args.base_checkpoint,
                    defended_cache=defended_cache, alignment_dir=alignment_dir,
                    val_token_path=val_dict_path, output_root=attack_root,
                    num_iterations=args.num_iterations,
                    num_candidates=args.num_candidates,
                    num_beams_initial=args.num_beams_initial,
                    num_beams_final=args.num_beams_final,
                    stepsize=args.stepsize, num_val_samples=args.num_val_samples,
                    batch_size=args.eval_batch_size, log_dir=log_dir,
                    eval_split=args.eval_split,
                    shot_sizes=args.shot_sizes,
                    attack_pipeline=args.attack_pipeline,
                    new_image_model=args.new_image_model,
                    base_image_model=args.base_image_model,
                    text_model=args.text_model,
                    decoder_arch=args.decoder_arch,
                    gen_num_beams=args.gen_num_beams,
                    gen_repetition_penalty=args.gen_repetition_penalty,
                    gen_length_penalty=args.gen_length_penalty,
                    gen_no_repeat_ngram_size=args.gen_no_repeat_ngram_size,
                    rerank_num_candidates=args.rerank_num_candidates,
                    rerank_clip_weight=args.rerank_clip_weight,
                    rerank_lm_weight=args.rerank_lm_weight,
                    val_image_dir=args.val_image_dir,
                )
            except SystemExit as exc:
                print(f"[fail] attack failed for {spec_str}: {exc}")

        # ---- Attack B: embedding-space classification ------------------------
        # Classify {aligned (V@W, the inversion), baseline (true attack embed,
        # the oracle)} × {zeroshot, probe}. Results live under their OWN subtree,
        # param-tagged by readout space + W shot so different configs don't
        # overwrite:  {per_def_dir}/attack_classification/<ca_tag>/<task>.json
        class_attack_priv: dict = {}
        if args.attack_classification_tasks and (alignment_dir is None
                                                 or not os.path.isdir(alignment_dir)):
            print(f"[skip] classification attack {args.attack_classification_tasks}: "
                  f"no alignment dir (alignment_dir={alignment_dir!r}). "
                  f"Pass --clean_alignment_dir (for 'none'/--skip_attack) or let the "
                  f"refit branch produce one.")
        if (args.attack_classification_tasks and alignment_dir is not None
                and os.path.isdir(alignment_dir)):
            _base_safe = args.base_image_model.replace("/", "_")
            # Few-shot sweep: run the classification attack once per shot size N,
            # each using its own refit W (W_N{n}.pt). Restrict to the Ns that
            # actually have a W file in alignment_dir.
            _avail = {p[len("W_N"):-len(".pt")] for p in os.listdir(alignment_dir)
                      if p.startswith("W_N") and p.endswith(".pt")}
            _want = (args.classification_shot_sizes or args.shot_sizes)
            _shots = [s.strip() for s in _want.split(",") if s.strip() in _avail]
            _max_shot = max((int(s) for s in _shots), default=-1)
            if not _shots:
                print(f"[skip] classification attack: no W files for N={_want} in "
                      f"{alignment_dir} (have {sorted(_avail)})")
            for n in _shots:
                ca_tag = f"{_base_safe}_N{n}"
                ca_dir = os.path.join(per_def_dir, "attack_classification", ca_tag)
                os.makedirs(ca_dir, exist_ok=True)
                for ca_task in args.attack_classification_tasks:
                    try:
                        ca, ca_priv = eval_classification_attack_full(
                            task=ca_task, readouts=args.classification_readouts,
                            defended_cache=defended_cache,
                            attack_embeds_dir=args.attack_embeds_dir,
                            alignment_dir=alignment_dir, shot_sizes=n,
                            base_image_model=args.base_image_model,
                            val_dict_path=val_dict_path,
                            canonical_ids_val=canonical_ids,
                            train_dict_path=train_dict_path,
                            canonical_ids_train=canonical_ids_train,
                            device=device, eval_split=args.eval_split,
                            train_split=args.train_split,
                            probe_train_split=probe_train_split,
                            attribute_meta_path=args.attribute_meta_path,
                            cui_names_path=args.cui_names_path,
                            cui_top_k=args.cui_top_k,
                            cui_vocab_split=args.cui_vocab_split,
                            cui_min_pos=args.cui_min_pos,
                            probe_seed=args.probe_seed,
                            probe_mlp_hidden=args.probe_mlp_hidden,
                            probe_mlp_dropout=args.probe_mlp_dropout,
                            probe_train_cap=args.probe_train_cap,
                        )
                    except (Exception, SystemExit) as exc:  # noqa: BLE001
                        # SystemExit (e.g. cui_attack with no `cui` field, or a
                        # W/dim mismatch) is NOT an Exception — catch it too so one
                        # bad cell degrades to a logged error, not an abort.
                        print(f"[fail] classification-attack {ca_task} N={n} for {spec_str}: {exc}")
                        ca, ca_priv = {"task": ca_task, "error": str(exc)}, {}
                    ca_path = os.path.join(ca_dir, f"{ca_task}.json")
                    with open(ca_path, "w") as f:
                        json.dump({"defense_spec": spec_str, "defense_tag": tag,
                                   "readout_tag": ca_tag, "N": int(n),
                                   "classification_attack": ca}, f, indent=2)
                    print(f"Classification attack ({ca_task}, N={n}) → {ca_path}")
                    append_classification_summary(
                        os.path.join(args.output_root, "summary_classification_attack.csv"),
                        spec_str, tag, ca, N=int(n))
                    # Only the largest-N cell feeds summary.csv's legacy column.
                    if int(n) == _max_shot:
                        class_attack_priv.update(ca_priv)

        # ---- Utility (one per task) -----------------------------------------
        utilities: List[dict] = []
        if args.skip_utility:
            print("Utility stage skipped (--skip_utility).")
        for task in [] if args.skip_utility else args.task_types:
            utility_path = os.path.join(per_def_dir, f"utility_{task}.json")
            # Reuse a previously-computed utility result instead of recomputing
            # (e.g. when re-running ONLY the attack stage). Keeps the summary's
            # util_* columns without reloading the HF text tower / re-scoring.
            if args.reuse_existing_utility and os.path.exists(utility_path):
                try:
                    util = json.load(open(utility_path)).get("utility", {})
                    print(f"[reuse] utility {task} from {utility_path}")
                    utilities.append(util)
                    continue
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] could not reuse {utility_path} ({exc}); recomputing")
            try:
                util = run_one_task(
                    task,
                    defended_cache=defended_cache, val_dict_path=val_dict_path,
                    canonical_ids=canonical_ids,
                    victim_image_model=args.new_image_model,
                    device=device, ks=ks,
                    captions_per_image=args.captions_per_image,
                    attribute_meta_path=args.attribute_meta_path,
                    text_cache_dir=args.text_cache_dir,
                    eval_split=args.eval_split,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[fail] utility {task} for {spec_str}: {exc}")
                util = {"task": task, "error": str(exc)}
            with open(utility_path, "w") as f:
                json.dump({"defense_spec": spec_str, "defense_tag": tag,
                           "utility": util}, f, indent=2)
            print(f"Utility ({task}) → {utility_path}")
            utilities.append(util)

        append_summary_rows(
            csv_path=csv_path, defense_str=spec_str, defense_tag_str=tag,
            utilities=utilities, attack_root=attack_root,
            class_attack_priv=class_attack_priv,
        )
        print(f"Defense {spec_str} done in {time.time() - t0:.1f}s")

    print(f"\n========== All defenses done. summary → {csv_path} ==========")


if __name__ == "__main__":
    main()