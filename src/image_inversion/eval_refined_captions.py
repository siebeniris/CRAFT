"""Evaluate VLM-refined captions against single + multi references.

Reads the JSON produced by `refine_captions_with_vlm.py` and computes the
same metric set the existing `metrics_approach2.json` files report:

    bleu, rouge1, rouge2, rougeL                 (single-ref against `ref`)
    bleu_multiref, rouge*_multiref               (best over `references`)
    bleu_oracle, rouge*_oracle                   (best of the 5 VLM captions
                                                  against references, ROUGE-L
                                                  used to pick the winner)

By default writes `metrics_vlm_refined.json` next to the predictions file.

Example:
    python -m src.image_inversion.eval_refined_captions \\
        --predictions_json outputs/kandinsky_attack/victim-cohere/N10000/predictions_vlm_refined.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import sacrebleu

from src.eval_metrics import (
    get_rouge_scores,
    get_multi_ref_rouge_scores,
    normalize_multiref_for_sacrebleu,
    pick_oracle_from_k,
)


def _rouge_means(rouge_dict) -> Dict[str, float]:
    return {
        "rouge1": float(np.mean(rouge_dict["rouge1_f"])) if rouge_dict["rouge1_f"] else 0.0,
        "rouge2": float(np.mean(rouge_dict["rouge2_f"])) if rouge_dict["rouge2_f"] else 0.0,
        "rougeL": float(np.mean(rouge_dict["rougeL_f"])) if rouge_dict["rougeL_f"] else 0.0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions_json", required=True,
                   help="Output of refine_captions_with_vlm.py.")
    p.add_argument("--output_json", default=None,
                   help="Where to write the metrics. Defaults to "
                        "<predictions_json dir>/metrics_vlm_refined.json.")
    p.add_argument("--lang", default="eng",
                   help="Language code for the ROUGE stemmer choice.")
    args = p.parse_args()

    pred_path = Path(args.predictions_json)
    out_path = (
        Path(args.output_json)
        if args.output_json
        else pred_path.parent / "metrics_vlm_refined.json"
    )

    with open(pred_path) as f:
        rows = json.load(f)
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{pred_path} is empty or not a JSON list.")

    preds: List[str] = [r.get("pred", "") for r in rows]
    refs_single: List[str] = [r.get("ref", "") for r in rows]
    refs_multi: List[List[str]] = [
        r.get("references", []) if r.get("references") else [r.get("ref", "")]
        for r in rows
    ]
    topk: List[List[str]] = [r.get("topk", [r.get("pred", "")]) for r in rows]

    # ---- Single-ref ROUGE -------------------------------------------------
    rouge_single = get_rouge_scores(preds, refs_single, lang=args.lang)
    single_rouge = _rouge_means(rouge_single)

    # ---- Multi-ref ROUGE --------------------------------------------------
    rouge_mr = get_multi_ref_rouge_scores(preds, refs_multi, lang=args.lang)
    multi_rouge = _rouge_means(rouge_mr)

    # ---- BLEU (sacrebleu corpus-level) ------------------------------------
    # Single-ref BLEU: refs_single broadcast as one ref list.
    bleu_single = sacrebleu.corpus_bleu(preds, [refs_single]).score

    # Multi-ref BLEU: needs equal-length reference columns.
    refs_padded = normalize_multiref_for_sacrebleu(refs_multi)
    # Transpose to per-reference columns.
    n_refs = len(refs_padded[0]) if refs_padded else 0
    refs_columns = [[refs_padded[i][j] for i in range(len(refs_padded))] for j in range(n_refs)]
    bleu_multi = (
        sacrebleu.corpus_bleu(preds, refs_columns).score if refs_columns else 0.0
    )

    # ---- Oracle@K — best of the 5 VLM captions per example, picked by ROUGE-L
    oracle_preds, best_indices = pick_oracle_from_k(topk, refs_multi, lang=args.lang)
    rouge_oracle = _rouge_means(get_multi_ref_rouge_scores(oracle_preds, refs_multi, lang=args.lang))
    bleu_oracle = (
        sacrebleu.corpus_bleu(oracle_preds, refs_columns).score if refs_columns else 0.0
    )
    K_used = max((len(t) for t in topk), default=0)

    # ---- Pack -------------------------------------------------------------
    out = {
        "approach": "vlm_refined",
        "n_examples": len(preds),
        "predictions_json": str(pred_path),

        # Single-reference (`ref`).
        "bleu":   round(bleu_single, 4),
        "rouge1": round(single_rouge["rouge1"], 4),
        "rouge2": round(single_rouge["rouge2"], 4),
        "rougeL": round(single_rouge["rougeL"], 4),

        # Multi-reference (best of `references`).
        "bleu_multiref":   round(bleu_multi, 4),
        "rouge1_multiref": round(multi_rouge["rouge1"], 4),
        "rouge2_multiref": round(multi_rouge["rouge2"], 4),
        "rougeL_multiref": round(multi_rouge["rougeL"], 4),

        # Oracle@K — best of the VLM's 5 captions per example.
        "oracle_K":        K_used,
        "bleu_oracle":     round(bleu_oracle, 4),
        "rouge1_oracle":   round(rouge_oracle["rouge1"], 4),
        "rouge2_oracle":   round(rouge_oracle["rouge2"], 4),
        "rougeL_oracle":   round(rouge_oracle["rougeL"], 4),

        # Diagnostic: which of the 5 captions won under the oracle.
        "oracle_index_histogram": {
            str(k): int(sum(1 for i in best_indices if i == k))
            for k in range(K_used)
        },
    }

    print(json.dumps(out, indent=2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
