"""Prepare a three-way human-eval set from an existing predictions_*.json.

For each record in the source predictions file we compute, from the saved
fields (`pred`, `references`, `topk`, `image_id`):

  - chosen       = the saved `pred` (whatever the rerank actually picked)
  - oracle       = argmax_{k in topk}  max_r ROUGE-L(topk[k], references[r])
                   (the candidate that maximises multi-ref ROUGE-L — the
                    upper bound from the K-beam pool, what "oracle@K" measures)
  - matching_ref = argmax_r ROUGE-L(oracle, references[r])
                   (the single gold reference that gave the oracle its high
                    score — what the metric "rewarded the oracle for matching")

We then filter to records where `oracle_text != chosen_text` (i.e. the
rerank actually disagrees with the metric's pick — the only cases that
test the paper's claim), optionally stratify-sample, randomise the
display order of the three captions, and emit a fresh JSON ready for the
Streamlit / Gradio rating UI.

Output schema (per item):

    {
      "item_id": "0007",
      "image_id": "...",
      "image_path": ".../coco2014captions/images/COCO_val2014_xxxxxx.jpg",
      "image_url": "https://images.cocodataset.org/val2014/...jpg",   (optional)
      "captions": [
          {"slot": "A", "text": "...", "kind": "chosen"},
          {"slot": "B", "text": "...", "kind": "oracle"},
          {"slot": "C", "text": "...", "kind": "matching_ref"},
      ],
      "diagnostics": {
          "n_refs": 5,
          "n_topk": 5,
          "chosen_topk_index": 0,
          "oracle_topk_index": 3,
          "matching_ref_index": 4,
          "chosen_max_rouge_l": 0.42,
          "oracle_max_rouge_l": 0.67,
      }
    }

The {kind → slot} mapping is shuffled per item so raters can't game it.
The answer key is the per-item `captions[*].kind` field; the rating UI
shows only `captions[*].slot` + `text` to the human.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
from rouge_score import rouge_scorer as _rouge_pkg


_SCORER = _rouge_pkg.RougeScorer(["rougeL"], use_stemmer=True)


def _max_rouge_l_against_refs(cand: str, refs: List[str]) -> Tuple[int, float]:
    """Return (argmax_ref_index, max_rouge_l)."""
    if not refs:
        return -1, 0.0
    scores = [_SCORER.score(r, cand)["rougeL"].fmeasure for r in refs]
    j = int(np.argmax(scores))
    return j, float(scores[j])


def _compute_oracle(record: Dict) -> Optional[Dict]:
    """Compute oracle / matching_ref for a single record. Returns a dict
    of diagnostics + extracted texts, or None if the record can't be processed."""
    pred = (record.get("pred") or "").strip()
    refs = [r.strip() for r in (record.get("references") or []) if r and r.strip()]
    topk = [t.strip() for t in (record.get("topk") or []) if t and t.strip()]
    if not pred or not refs or not topk:
        return None

    # Per-candidate max ROUGE-L over refs.
    per_cand: List[Tuple[int, float]] = [
        _max_rouge_l_against_refs(c, refs) for c in topk
    ]
    rouge_scores = np.array([s for _, s in per_cand])
    oracle_k = int(np.argmax(rouge_scores))
    oracle_text = topk[oracle_k]
    matching_ref_index, oracle_max = per_cand[oracle_k]

    # Where did the chosen text live in topk? (Best-effort; the rerank's
    # selection isn't saved explicitly — we match by string and fall back
    # to -1 if it isn't in topk.)
    chosen_index = -1
    for i, c in enumerate(topk):
        if c == pred:
            chosen_index = i
            break
    chosen_max_idx, chosen_max = (
        _max_rouge_l_against_refs(pred, refs) if chosen_index >= 0
        else (-1, 0.0)
    )

    return {
        "chosen_text": pred,
        "oracle_text": oracle_text,
        "matching_ref_text": refs[matching_ref_index],
        "diagnostics": {
            "n_refs": len(refs),
            "n_topk": len(topk),
            "chosen_topk_index": chosen_index,
            "oracle_topk_index": oracle_k,
            "matching_ref_index": matching_ref_index,
            "chosen_max_rouge_l": round(float(chosen_max), 4),
            "oracle_max_rouge_l": round(float(oracle_max), 4),
            "rouge_gap": round(float(oracle_max - chosen_max), 4),
        },
    }


def _image_path_url(record: Dict, image_root: Optional[str],
                    image_url_template: Optional[str]) -> Dict[str, Optional[str]]:
    img_id = record.get("image_id")
    if img_id is None:
        return {"image_path": None, "image_url": None}
    path = None
    if image_root:
        # COCO val2014 convention: COCO_val2014_000000XXXXXX.jpg
        # Heuristic: if image_root contains "coco" and image_id is numeric,
        # zero-pad to 12 digits; else use the id verbatim with .jpg.
        try:
            n = int(img_id)
            if "coco" in image_root.lower():
                fname = f"COCO_val2014_{n:012d}.jpg"
            else:
                fname = f"{n}.jpg"
        except (TypeError, ValueError):
            fname = f"{img_id}.jpg"
        path = os.path.join(image_root, fname)
    url = None
    if image_url_template:
        try:
            url = image_url_template.format(image_id=int(img_id), image_id_str=str(img_id))
        except (TypeError, ValueError):
            url = image_url_template.format(image_id_str=str(img_id), image_id=img_id)
    return {"image_path": path, "image_url": url}


def _stratified_sample(records: List[Dict], n_items: int, *,
                       gap_field: str = "rouge_gap", seed: int = 42) -> List[Dict]:
    """Stratified sample by oracle-vs-chosen ROUGE gap quartile so we cover
    high / mid / low disagreement evenly."""
    rng = random.Random(seed)
    if not records or n_items <= 0 or n_items >= len(records):
        rng.shuffle(records)
        return records
    gaps = np.array([r["__derived"]["diagnostics"][gap_field] for r in records])
    quartiles = np.quantile(gaps, [0.25, 0.5, 0.75])
    bins: List[List[Dict]] = [[], [], [], []]
    for r in records:
        g = r["__derived"]["diagnostics"][gap_field]
        if g <= quartiles[0]:
            bins[0].append(r)
        elif g <= quartiles[1]:
            bins[1].append(r)
        elif g <= quartiles[2]:
            bins[2].append(r)
        else:
            bins[3].append(r)
    # Distribute n_items roughly evenly across 4 bins; fill from bins with
    # more capacity if one is short.
    per_bin = [n_items // 4] * 4
    for i in range(n_items - sum(per_bin)):
        per_bin[i] += 1
    out: List[Dict] = []
    for b, k in zip(bins, per_bin):
        rng.shuffle(b)
        take = min(k, len(b))
        out.extend(b[:take])
    rng.shuffle(out)
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions_path", type=str, required=True,
                   help="Path to a predictions_<pipeline>.json file produced by eval_aligned.py.")
    p.add_argument("--output_path", type=str, required=True,
                   help="Where to save the prepared human-eval JSON.")
    p.add_argument("--n_items", type=int, default=60,
                   help="How many divergent items to keep after stratified sampling.")
    p.add_argument("--image_root", type=str, default=None,
                   help="Local directory containing val images. If set, the "
                        "item gets an `image_path` field (constructed from "
                        "image_id under a COCO-aware naming convention).")
    p.add_argument("--image_url_template", type=str, default=None,
                   help="Optional format string for hosted image URLs. "
                        "Available placeholders: {image_id} (int) and "
                        "{image_id_str} (str). Example for COCO val2014: "
                        "'https://images.cocodataset.org/val2014/"
                        "COCO_val2014_{image_id:012d}.jpg'")
    p.add_argument("--include_non_divergent", action="store_true",
                   help="By default we keep only records where oracle != chosen "
                        "(the rerank-mattered cases). Set this flag to include "
                        "all records — useful for control comparisons.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.predictions_path) as f:
        records = json.load(f)
    print(f">>> loaded {len(records)} records from {args.predictions_path}", flush=True)

    derived: List[Dict] = []
    n_no_diag = 0
    for rec in records:
        d = _compute_oracle(rec)
        if d is None:
            n_no_diag += 1
            continue
        if not args.include_non_divergent and d["chosen_text"] == d["oracle_text"]:
            continue
        rec_out = dict(rec)
        rec_out["__derived"] = d
        derived.append(rec_out)
    print(f">>> {n_no_diag} records skipped (missing pred/refs/topk)", flush=True)
    print(f">>> {len(derived)} records are DIVERGENT (oracle != chosen)"
          f"{' [including non-divergent]' if args.include_non_divergent else ''}",
          flush=True)

    if not derived:
        print(">>> nothing to sample, exiting.", flush=True)
        return

    sampled = _stratified_sample(derived, args.n_items, seed=args.seed)
    print(f">>> sampled {len(sampled)} items (stratified by oracle-chosen ROUGE gap)",
          flush=True)

    rng = random.Random(args.seed)
    out_items: List[Dict] = []
    for idx, rec in enumerate(sampled):
        d = rec["__derived"]
        caps = [
            {"text": d["chosen_text"], "kind": "chosen"},
            {"text": d["oracle_text"], "kind": "oracle"},
            {"text": d["matching_ref_text"], "kind": "matching_ref"},
        ]
        rng.shuffle(caps)
        slots = ["A", "B", "C"]
        captions = [{"slot": s, **c} for s, c in zip(slots, caps)]
        media = _image_path_url(rec, args.image_root, args.image_url_template)
        out_items.append({
            "item_id": f"{idx:04d}",
            "image_id": rec.get("image_id"),
            "image_path": media["image_path"],
            "image_url": media["image_url"],
            "captions": captions,
            "diagnostics": d["diagnostics"],
            "source_predictions": os.path.relpath(args.predictions_path),
        })

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(out_items, f, indent=2)
    print(f"\nSaved {len(out_items)} items → {args.output_path}", flush=True)
    print("\nSanity-check the first item:", flush=True)
    print(json.dumps(out_items[0], indent=2), flush=True)


if __name__ == "__main__":
    main()
