"""Evaluate ZeroCLIP-aligned decoding — Approach 3.

This is a *new* decoding method, not an A2 variant. It reuses A2's W matrix
as input but the decoder is independent: frozen GPT-2 with PPLM-style
iterative context-shift driven by CLIP-similarity loss, no trained I2T head.

Pipeline per image i:
    V_i = new_image_encoder(image_i)        # L2-normalized in X space
    V_aligned_i = V_i @ W                   # in base CLIP joint space (Y)
    caption_i = AlignedZeroCLIPGenerator.run(V_aligned_i, cond_text, beam_size)[0]

W is loaded from a `W_N{n}.pt` file produced by `compute_image_alignment.py`
(same files A2 consumes). The new/base CLIP names are read from W's metadata,
so the only required CLI arg is the alignment path.

Metrics: single-ref BLEU + ROUGE-{1,2,L}, multi-ref BLEU + ROUGE-{1,2,L},
oracle-of-K if beam_size > 1. Output JSON shape matches `eval_aligned.py`
so `collect_multicaption_csv.py` picks up these rows under approach=3.

Note: ZeroCLIP is slow (PPLM-style grad iterations per token), so default
--num_val_samples is small. Bump it explicitly for a full run.

Example:
    python -m src.image_inversion.eval_zeroclip \
        --alignment_path outputs/multicaption/approach2/alignment/W_N100.pt \
        --dataset data/coco2014captions \
        --output_dir outputs/multicaption/ablations/approach3/pipeline-zeroclip/W_N100 \
        --num_val_samples 50 --beam_size 5 --num_iterations 5
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import evaluate
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.image_inversion.dataset import ImageTextDataset, collate_fn
from src.image_inversion.zeroclip_aligned import AlignedZeroCLIPGenerator
from src.eval_metrics import (
    get_rouge_scores,
    get_multi_ref_rouge_scores,
    normalize_multiref_for_sacrebleu,
    pick_oracle_from_k,
)
from src.inversion_utils import (
    load_hf_clip_modules,
    seeded_dataloader_kwargs,
    set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="ZeroCLIP-aligned evaluation. Reads ONLY validation data "
                    "(val_dict.json + images) and the alignment matrix W. "
                    "Training data is NOT touched."
    )
    p.add_argument("--alignment_path", type=str, required=True,
                   help="Path to W_N{n}.pt from compute_image_alignment.py.")
    p.add_argument("--dataset", type=str, default="data/coco2014captions",
                   help="Convenience root used only to derive --val_token_path "
                        "and --image_dir defaults. Override either of those "
                        "directly if you only have val data extracted.")
    p.add_argument("--val_token_path", type=str, default=None,
                   help="Path to val_dict.json. If unset, derived from --dataset.")
    p.add_argument("--image_dir", type=str, default=None,
                   help="Directory containing val images. If unset, derived from --dataset.")
    p.add_argument("--num_val_samples", type=int, default=50,
                   help="ZeroCLIP is slow — keep this small unless you have GPU time.")
    p.add_argument("--batch_size", type=int, default=16,
                   help="Used only for the V-encoding pass; ZeroCLIP runs 1 image at a time.")

    # ZeroCLIP knobs
    p.add_argument("--lm_model", type=str, default="gpt2-medium")
    p.add_argument("--beam_size", type=int, default=5)
    p.add_argument("--num_iterations", type=int, default=5)
    p.add_argument("--target_seq_length", type=int, default=15)
    p.add_argument("--cond_text", type=str, default="Image of a")
    p.add_argument("--clip_loss_temperature", type=float, default=0.01)
    p.add_argument("--clip_scale", type=float, default=1.0)
    p.add_argument("--ce_scale", type=float, default=0.2)
    p.add_argument("--stepsize", type=float, default=0.3)
    p.add_argument("--top_size", type=int, default=512,
                   help="CLIP candidate-set size per step (dominates wall time). "
                        "ZeroCLIP paper used 512; 128 typically loses <1 BLEU "
                        "and is ~4x faster.")
    p.add_argument("--end_factor", type=float, default=1.01,
                   help="Logit boost applied to the end-of-caption token (.) "
                        "from step ef_idx onward. >1 encourages early stopping; "
                        "raise to 1.5-2.0 if the LM keeps drifting into prose.")
    p.add_argument("--repetition_penalty", type=float, default=1.0,
                   help="Per-beam penalty on repeated tokens within the last 4. "
                        ">1 discourages repetition.")
    p.add_argument("--forbidden_tokens_file_path", type=str, default=None,
                   help="Optional path to forbidden_tokens.npy (zerocap default).")

    # Multi-ref + oracle metrics are always computed; no flag.

    p.add_argument("--output_dir", type=str, required=True,
                   help="Per-cell directory; files written here are "
                        "metrics_approach3.json and predictions_approach3.json "
                        "(approach=3 = ZeroCLIP-aligned, distinct from A0/A1/A2).")
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip if metrics file already exists in --output_dir.")
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    if args.val_token_path is None:
        args.val_token_path = f"{args.dataset}/val_dict.json"
    if args.image_dir is None:
        args.image_dir = f"{args.dataset}/images"
    return args


def _encode_image_features(images, processor, vit, projection, device):
    pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        feats = projection(vit(pixel_values=pixel_values).pooler_output)
    return F.normalize(feats, p=2, dim=1)


def main():
    # Force unbuffered stdout/stderr so progress is visible inside SLURM logs
    # even when redirected to a file (default Python switches to block-buffered).
    import sys as _sys
    try:
        _sys.stdout.reconfigure(line_buffering=True)
        _sys.stderr.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    args = parse_args()
    print(">>> eval_zeroclip starting", flush=True)
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    metrics_path = os.path.join(args.output_dir, "metrics_approach3.json")
    preds_path = os.path.join(args.output_dir, "predictions_approach3.json")
    if args.skip_existing and os.path.exists(metrics_path):
        print(f"SKIP — metrics already exist at {metrics_path}", flush=True)
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f">>> device={device}, torch.cuda.is_available()={torch.cuda.is_available()}", flush=True)
    if device == "cpu":
        print(">>> WARNING: running on CPU — ZeroCLIP will be ~100x slower than on GPU.", flush=True)

    # ---- 1. Load W + metadata ------------------------------------------------
    print(f"Loading alignment from {args.alignment_path}", flush=True)
    bundle = torch.load(args.alignment_path, map_location="cpu", weights_only=False)
    W = bundle["W"].to(device).float()
    new_image_model = bundle["new_image_model"]
    base_image_model = bundle["base_image_model"]
    print(f"  new_image_model = {new_image_model}", flush=True)
    print(f"  base_image_model = {base_image_model}", flush=True)
    print(f"  W shape = {tuple(W.shape)}, fitted on N={bundle.get('num_train_samples', '?')}", flush=True)

    # ---- 2. New (X) image encoder, used to produce V ------------------------
    print(f">>> Loading new image encoder ({new_image_model}) ...", flush=True)
    new_vit, _, _, new_proc, new_proj, _ = load_hf_clip_modules(new_image_model, device)
    for m in [new_vit, new_proj]:
        for p in m.parameters():
            p.requires_grad = False

    # ---- 3. Aligned ZeroCLIP generator (text encoder = base CLIP, GPT-2 LM) -
    print(f">>> Building ZeroCLIP generator (LM={args.lm_model}, base CLIP={base_image_model}) ...", flush=True)
    gen = AlignedZeroCLIPGenerator(
        base_clip_name=base_image_model,
        lm_model=args.lm_model,
        forbidden_tokens_file_path=args.forbidden_tokens_file_path,
        target_seq_length=args.target_seq_length,
        num_iterations=args.num_iterations,
        clip_loss_temperature=args.clip_loss_temperature,
        clip_scale=args.clip_scale,
        ce_scale=args.ce_scale,
        stepsize=args.stepsize,
        top_size=args.top_size,
        end_factor=args.end_factor,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        device=device,
    )

    # ---- 4. Val dataset ------------------------------------------------------
    val_ds = ImageTextDataset(
        token_data_path=args.val_token_path,
        image_dir=args.image_dir,
        text_type="caption",
        split="val",
        return_all_references=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=2, collate_fn=collate_fn,
        **seeded_dataloader_kwargs(args.seed),
    )
    print(f">>> Val dataset ready: {len(val_ds)} items, will decode {args.num_val_samples}", flush=True)

    # ---- 5. Loop: encode → align → ZeroCLIP decode --------------------------
    all_preds, all_refs = [], []
    all_topk = []                    # list of List[str], len K each
    all_references_list = []         # multi-ref refs per image
    all_image_ids = []
    n_done = 0

    pbar = tqdm(total=args.num_val_samples, desc="ZeroCLIP eval")
    for batch in val_loader:
        if n_done >= args.num_val_samples:
            break
        # V (B, D_new), normalized
        V = _encode_image_features(batch["images"], new_proc, new_vit, new_proj, device)
        # V_aligned = V @ W, then re-normalize (W is least-squares, not norm-preserving)
        V_aligned = F.normalize(V @ W, p=2, dim=-1)

        for i in range(V_aligned.shape[0]):
            if n_done >= args.num_val_samples:
                break
            x_aligned = V_aligned[i:i + 1]           # (1, D_base)
            captions = gen.run(x_aligned, cond_text=args.cond_text, beam_size=args.beam_size)
            top1 = captions[0].strip()
            all_preds.append(top1)
            all_topk.append([c.strip() for c in captions])
            ref = batch["texts"][i]
            all_refs.append(ref)
            img_id = batch["image_ids"][i]
            all_image_ids.append(img_id)
            all_references_list.append(batch["references"][i])
            n_done += 1

            # Per-example trace so the run is observable in the SLURM log.
            # tqdm.write avoids tearing the progress bar.
            tqdm.write(
                f"[{n_done:>4}/{args.num_val_samples}] id={img_id}\n"
                f"      pred : {top1!r}\n"
                f"      ref  : {ref!r}"
            )
            pbar.update(1)
    pbar.close()

    # ---- 6. Metrics ---------------------------------------------------------
    bleu_metric = evaluate.load("sacrebleu")
    rouge = get_rouge_scores(all_preds, all_refs)
    bleu = bleu_metric.compute(predictions=all_preds, references=[[r] for r in all_refs])

    metrics = {
        "approach": 3,
        "decoding_pipeline": "zeroclip",
        "n_examples": len(all_preds),
        "alignment_path": args.alignment_path,
        "new_image_model": new_image_model,
        "base_image_model": base_image_model,
        "lm_model": args.lm_model,
        "beam_size": args.beam_size,
        "num_iterations": args.num_iterations,
        "target_seq_length": args.target_seq_length,
        "cond_text": args.cond_text,
        "bleu": round(bleu["score"], 2),
        "rougeL": round(float(np.mean(rouge["rougeL_f"])), 4),
        "rouge1": round(float(np.mean(rouge["rouge1_f"])), 4),
        "rouge2": round(float(np.mean(rouge["rouge2_f"])), 4),
    }

    # Multi-ref metrics are always emitted (dataset always returns all
    # references). For datasets with a single caption per image (e.g. ROCOv2
    # eval_subset) these will degenerate to single-ref values.
    sacrebleu_refs = normalize_multiref_for_sacrebleu(all_references_list)
    bleu_mr = bleu_metric.compute(predictions=all_preds, references=sacrebleu_refs)
    rouge_mr = get_multi_ref_rouge_scores(all_preds, all_references_list)
    metrics.update({
        "bleu_multiref": round(bleu_mr["score"], 2),
        "rougeL_multiref": round(float(np.mean(rouge_mr["rougeL_f"])), 4),
        "rouge1_multiref": round(float(np.mean(rouge_mr["rouge1_f"])), 4),
        "rouge2_multiref": round(float(np.mean(rouge_mr["rouge2_f"])), 4),
    })
    if args.beam_size > 1:
        best_preds, _oracle_indices = pick_oracle_from_k(all_topk, all_references_list)
        bleu_or = bleu_metric.compute(predictions=best_preds, references=sacrebleu_refs)
        rouge_or = get_multi_ref_rouge_scores(best_preds, all_references_list)
        metrics.update({
            "oracle_K": args.beam_size,
            "bleu_oracle": round(bleu_or["score"], 2),
            "rougeL_oracle": round(float(np.mean(rouge_or["rougeL_f"])), 4),
            "rouge1_oracle": round(float(np.mean(rouge_or["rouge1_f"])), 4),
            "rouge2_oracle": round(float(np.mean(rouge_or["rouge2_f"])), 4),
        })

    # ---- 7. Save ------------------------------------------------------------
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(preds_path, "w") as f:
        json.dump({
            "image_ids": all_image_ids,
            "predictions": all_preds,
            "topk_predictions": all_topk if args.beam_size > 1 else None,
            "references": all_refs,
            "all_references": all_references_list,
        }, f, indent=2)

    print(f"\nMetrics → {metrics_path}")
    print(f"Predictions → {preds_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()