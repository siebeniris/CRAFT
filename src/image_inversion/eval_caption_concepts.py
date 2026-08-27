"""Unified attack surface: infer Section-6.3 concepts DIRECTLY from the captions
recovered by the caption-inversion attack, and compare to the dedicated
embedding-space probe.

Reviewer: "Are the captions recovered by CRAFT sufficient to infer the
attributes tested in Section 6.3? If so, this would provide a unified attack
surface."

This module answers it for ROCOv2 concept detection (the CUI attack). It takes
the recovered captions (predictions_approach2.json from eval_aligned), and reads
concepts off the TEXT with two low-resource, LLM-free readouts:

  lexical  — concept present iff its name / a curated synonym appears in the
             recovered caption. Binary → micro/macro-F1, precision, recall.
             This is the "unified attack surface": no extra model at all, just
             string matching on the recovered caption.
  clip_zs  — encode the recovered caption with the CLIP text tower and score it
             against concept-name prompts (the same zero-shot readout as 6.3,
             but the INPUT is the recovered caption instead of the image
             embedding). Continuous scores → mAP, directly comparable to the
             embedding-space cui_attack numbers.

Alignment to ground truth is by image_id when the predictions carry it, else by
position against --canonical_ids (eval_aligned emits val rows in canonical id
order).

Usage:
    python -m src.image_inversion.eval_caption_concepts \
        --predictions outputs/.../predictions_approach2.json \
        --dict data/rocov2/val_dict.json \
        --cui_names data/rocov2/cui_names.json \
        --readouts lexical,clip_zs \
        --base_image_model openai/clip-vit-base-patch32 \
        --top_k 100 --output outputs/.../caption_concepts.json
"""
from __future__ import annotations
import argparse
import json
import os
import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np


# Curated synonym lexicon for the ROCOv2 modality/anatomy concept names. Keys
# are the canonical names in cui_names.json; each maps to lowercase regex-ish
# substrings that count as a mention in a caption. Kept deliberately small and
# auditable — this is the "no model" readout.
_SYNONYMS: Dict[str, List[str]] = {
    "MRI": ["mri", "magnetic resonance", "mr imaging"],
    "CT": ["ct ", "ct scan", "computed tomograph", "cat scan"],
    "Ultrasound": ["ultrasound", "ultrasonograph", "sonograph", "doppler", "echograph"],
    "PET": ["pet ", "pet scan", "positron emission", "pet-ct", "pet/ct"],
    "Plain X-ray": ["x-ray", "xray", "x ray", "radiograph", "plain film", "roentgen"],
    "Breast": ["breast", "mammogra", "mammary"],
    "Chest": ["chest", "thora", "lung", "pulmonary", "mediastin"],
    "Abdomen": ["abdomen", "abdominal", "periton"],
    "Pelvis": ["pelvis", "pelvic"],
    "Skull": ["skull", "cranial", "cranium", "intracranial", "head ct", "brain"],
    "Spine": ["spine", "spinal", "vertebr", "lumbar", "cervical spine", "thoracic spine"],
    "Lower extremity": ["lower extremity", "leg", "knee", "ankle", "foot", "femur",
                        "tibia", "fibula", "calf", "thigh"],
}


def _synonyms_for(name: str) -> List[str]:
    """Synonym list for a concept name; falls back to the lowercased name."""
    if name in _SYNONYMS:
        return _SYNONYMS[name]
    return [name.lower()]


def _cui_counts(dict_path: str) -> Counter:
    cnt: Counter = Counter()
    for v in json.load(open(dict_path)).values():
        if isinstance(v, dict):
            for c in (v.get("cui") or []):
                cnt[str(c)] += 1
    return cnt


def _load_predictions(path: str) -> List[dict]:
    recs = json.load(open(path))
    # normalise: list of {pred, ref, image_id?}
    out = []
    for r in recs:
        out.append({"pred": r.get("pred", ""), "image_id": r.get("image_id")})
    return out


def _cap_text(pred) -> str:
    if isinstance(pred, list):
        return " ".join(str(p) for p in pred).lower()
    return str(pred).lower()


def _build_Y(ids: List[str], dict_path: str, vocab: List[str]) -> np.ndarray:
    d = json.load(open(dict_path))
    idx = {c: i for i, c in enumerate(vocab)}
    Y = np.zeros((len(ids), len(vocab)), dtype=np.int64)
    for i, img_id in enumerate(ids):
        e = d.get(str(img_id)) or d.get(img_id) or {}
        for c in (e.get("cui") or []):
            j = idx.get(str(c))
            if j is not None:
                Y[i, j] = 1
    return Y


def lexical_scores(captions: List[str], vocab: List[str],
                   names: Dict[str, str]) -> np.ndarray:
    """(N, K) integer count of matched synonyms per concept (0 = absent). Used
    as a binary prediction (>0) and as a crude score for ranking."""
    S = np.zeros((len(captions), len(vocab)), dtype=np.int64)
    syn = {c: _synonyms_for(names.get(c, c)) for c in vocab}
    for i, cap in enumerate(captions):
        for j, c in enumerate(vocab):
            S[i, j] = sum(1 for s in syn[c] if s in cap)
    return S


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    n_pos = int(labels.sum())
    if n_pos == 0:
        return None
    tp = np.cumsum(labels)
    precision = tp / (np.arange(len(labels)) + 1)
    return float((precision * labels).sum() / n_pos)


def _multilabel_metrics(S_bin: np.ndarray, Y: np.ndarray,
                        S_score: Optional[np.ndarray] = None) -> dict:
    tp = int(((S_bin == 1) & (Y == 1)).sum())
    fp = int(((S_bin == 1) & (Y == 0)).sum())
    fn = int(((S_bin == 0) & (Y == 1)).sum())
    mp = tp / (tp + fp) if (tp + fp) else 0.0
    mr = tp / (tp + fn) if (tp + fn) else 0.0
    micro_f1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0
    out = {"micro_f1": round(micro_f1, 4), "micro_precision": round(mp, 4),
           "micro_recall": round(mr, 4), "n_concepts": Y.shape[1]}
    if S_score is not None:
        aps = [_average_precision(S_score[:, j].astype(float), Y[:, j])
               for j in range(Y.shape[1])]
        aps = [a for a in aps if a is not None]
        out["map"] = round(float(np.mean(aps)), 4) if aps else None
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True,
                   help="predictions_approach2.json from eval_aligned (recovered captions).")
    p.add_argument("--dict", required=True, help="{split}_dict.json with the `cui` field.")
    p.add_argument("--cui_names", required=True, help="CUI -> name JSON.")
    p.add_argument("--canonical_ids", default=None,
                   help="{split}_image_ids.json — only needed if predictions lack image_id "
                        "(rows are matched positionally in canonical order).")
    p.add_argument("--readouts", default="lexical",
                   help="Comma list: lexical, clip_zs.")
    p.add_argument("--base_image_model", default="openai/clip-vit-base-patch32",
                   help="CLIP text tower for the clip_zs readout.")
    p.add_argument("--top_k", type=int, default=100)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    names = {str(k): str(v) for k, v in json.load(open(args.cui_names)).items()}
    # vocabulary: most frequent CUIs in this split that we also have a name for
    counts = _cui_counts(args.dict)
    vocab = [c for c, _ in counts.most_common() if c in names][: args.top_k]
    if not vocab:
        raise SystemExit("no named concepts with positives in the dict.")

    preds = _load_predictions(args.predictions)
    have_ids = all(r["image_id"] is not None for r in preds)
    if have_ids:
        ids = [str(r["image_id"]) for r in preds]
    else:
        if not args.canonical_ids:
            raise SystemExit("predictions lack image_id; pass --canonical_ids for positional match.")
        canon = json.load(open(args.canonical_ids))
        ids = [str(x) for x in canon[: len(preds)]]
        print(f"[warn] predictions lack image_id — matching {len(ids)} rows positionally "
              f"in canonical order.")
    captions = [_cap_text(r["pred"]) for r in preds]

    Y = _build_Y(ids, args.dict, vocab)
    result = {"n_examples": len(ids), "n_concepts": len(vocab),
              "vocab": [f"{c}:{names[c]}" for c in vocab], "readouts": {}}

    readouts = [r.strip() for r in args.readouts.split(",") if r.strip()]

    if "lexical" in readouts:
        S = lexical_scores(captions, vocab, names)
        result["readouts"]["lexical"] = _multilabel_metrics(
            (S > 0).astype(np.int64), Y, S_score=S)

    if "clip_zs" in readouts:
        import torch
        from src.inversion_utils import load_hf_clip_modules
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        vit, txt, tok, proc, vproj, tproj = load_hf_clip_modules(args.base_image_model, dev)
        prompts = [f"a radiograph showing {names[c]}" for c in vocab]

        @torch.no_grad()
        def _emb(texts):
            ins = tok(texts, return_tensors="pt", padding=True, truncation=True).to(dev)
            h = txt(**ins).pooler_output
            e = tproj(h)
            return torch.nn.functional.normalize(e, dim=-1)

        P = _emb(prompts)
        caps_e = _emb(captions)
        S_score = (caps_e @ P.T).cpu().numpy()
        S_bin = (S_score > S_score.mean()).astype(np.int64)  # crude threshold
        result["readouts"]["clip_zs"] = _multilabel_metrics(S_bin, Y, S_score=S_score)

    print(json.dumps(result, indent=2))
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        json.dump(result, open(args.output, "w"), indent=2)
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
