"""Inference-time iterative decoding with the fitted λ correction model.

Per test image:
    target_0 = V_aligned = V_victim @ W_ridge
    for k = 0 .. M-1:
        text_k        = decode(target_k) via the I2T
        e_t_k         = pool(T5_encoder(text_k))
        target_{k+1}  = (1 - λ) * V_aligned + λ * e_t_k     # ANCHORED to V_aligned
        early-stop on text fixed-point
    return best caption (anchor-cosine top across all iters)

Output schema mirrors `eval_a2_iter_refine.py` so `collect_multicaption_csv.py`
picks up rows with `decoding_pipeline = "correction_lambda_iter"`.

Sweep grid axes: alignment_paths × num_iterations × num_candidates × num_beams.
λ is loaded per N from `--correction_lambda_paths` (one .pt file per shot size,
matching the W_N{n}.pt files by N). λ files are produced by
`fit_correction_lambda.py`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import evaluate
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.image_inversion.dataset import ImageTextDataset, collate_fn
from src.image_inversion.model import ImageToTextGenerator
from src.image_inversion.correction_lambda import (
    iter_decode_lambda, iter_decode_lambda_seq,
)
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


# ----------------------------------------------------------------- arg parsing
def _csv_int(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def parse_args():
    p = argparse.ArgumentParser(
        description="A2 inference-time iterative decoding with fitted λ correction."
    )
    p.add_argument("--alignment_paths", type=str, nargs="+", required=True,
                   help="Ridge W_N{n}.pt files. λ is matched by N (basename pattern).")
    p.add_argument("--correction_lambda_paths", type=str, nargs="+", required=True,
                   help="N{n}/lambda.pt files (output of fit_correction_lambda.py). "
                        "Matched to W_N{n}.pt files by parsed N. Provide one per shot size.")
    p.add_argument("--base_checkpoint", type=str, required=True)
    p.add_argument("--text_model", type=str, default="google/flan-t5-small")
    p.add_argument("--max_length", type=int, default=32)

    p.add_argument("--dataset", type=str, default="data/coco2014captions")
    p.add_argument("--val_token_path", type=str, default=None)
    p.add_argument("--image_dir", type=str, default=None)
    p.add_argument("--num_val_samples", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=16)

    p.add_argument("--new_embeds_dir", type=str, default=None,
                   help="Cache root with val/val.npy + val/val_image_ids.json. "
                        "If unset, falls back to live encoding via --image_dir.")
    p.add_argument("--canonical_ids_dir", type=str, default=None)

    # Grid axes — comma-separated lists.
    p.add_argument("--num_iterations", type=_csv_int, default=[3])
    p.add_argument("--num_candidates", type=_csv_int, default=[5])
    p.add_argument("--num_beams", type=_csv_int, default=[5])

    # Generation knobs.
    p.add_argument("--repetition_penalty", type=float, default=1.2)
    p.add_argument("--length_penalty", type=float, default=1.0)
    p.add_argument("--no_repeat_ngram_size", type=int, default=3)
    p.add_argument("--target_seq_length", type=int, default=32)
    p.add_argument("--no_early_stop", action="store_true")
    p.add_argument("--decoder_arch", type=str, default=None, choices=[None, "v1", "v2"])

    p.add_argument("--debug", action="store_true")
    p.add_argument("--output_root", type=str, required=True)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    if args.val_token_path is None:
        args.val_token_path = f"{args.dataset}/val_dict.json"
    if args.image_dir is None:
        args.image_dir = f"{args.dataset}/images"
    if args.canonical_ids_dir is None:
        args.canonical_ids_dir = args.dataset
    return args


# --------------------------------------------------------------- helpers
def _n_tag(alignment_path: str) -> str:
    return os.path.splitext(os.path.basename(alignment_path))[0]


def _parse_n(name: str) -> Optional[int]:
    """Parse the integer N from 'W_N1000.pt' or 'N1000/lambda.pt' style paths."""
    m = re.search(r"[NW]_?N?(\d+)", name)
    if m:
        return int(m.group(1))
    # Fallback: look in parent directory name.
    return None


def _index_lambda_paths_by_n(paths: List[str]) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for pth in paths:
        # Try parent dir first ("N1000/lambda.pt"), then basename.
        parent = os.path.basename(os.path.dirname(pth))
        n = _parse_n(parent) or _parse_n(os.path.basename(pth))
        if n is None:
            print(f"WARNING: could not parse N from {pth}; skipping in index.",
                  flush=True)
            continue
        if n in out:
            print(f"WARNING: duplicate λ path for N={n}: keeping {pth}, "
                  f"discarding {out[n]}", flush=True)
        out[n] = pth
    return out


def _param_tag(p: dict) -> str:
    parts = [f"it{p['num_iterations']}", f"k{p['num_candidates']}",
             f"b{p['num_beams']}",
             f"sp_{p.get('lambda_space', 'pooled')}",
             f"lam_{p['lambda_mode']}"]
    return "_".join(parts)


def _encode_image_features(images, processor, vit, projection, device):
    pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        feats = projection(vit(pixel_values=pixel_values).pooler_output)
    return F.normalize(feats, p=2, dim=1)


# ------------------------------------------------------------------- main
def main():
    import sys as _sys
    try:
        _sys.stdout.reconfigure(line_buffering=True)
        _sys.stderr.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    args = parse_args()
    print(">>> eval_correction_lambda_iter starting", flush=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f">>> device={device}", flush=True)

    # ---- Match λ files to W files by parsed N ----
    lambda_index = _index_lambda_paths_by_n(args.correction_lambda_paths)
    paired: List[tuple] = []      # (W_path, lambda_path, n)
    for W_path in args.alignment_paths:
        n = _parse_n(_n_tag(W_path))
        if n is None or n not in lambda_index:
            print(f"WARNING: no λ file matched to {W_path} (N={n}); skipping.",
                  flush=True)
            continue
        paired.append((W_path, lambda_index[n], n))
    if not paired:
        print(">>> No (W, λ) pairs to evaluate. Exiting.", flush=True)
        return
    print(f">>> Paired {len(paired)} (W, λ) cells:", flush=True)
    for W_path, lam_path, n in paired:
        print(f"      N={n}: W={W_path}    λ={lam_path}", flush=True)

    # ---- Build cell grid ----
    grid = list(itertools.product(
        paired, args.num_iterations, args.num_candidates, args.num_beams,
    ))
    print(f">>> Grid: {len(grid)} cells "
          f"({len(paired)} pairs × {len(args.num_iterations)} iters × "
          f"{len(args.num_candidates)} cands × {len(args.num_beams)} beams)",
          flush=True)

    # ---- Inspect first W's metadata to set up encoders ----
    first_bundle = torch.load(paired[0][0], map_location="cpu", weights_only=False)
    new_image_model = first_bundle["new_image_model"]
    base_image_model = first_bundle["base_image_model"]
    print(f">>> new_image_model = {new_image_model}", flush=True)
    print(f">>> base_image_model = {base_image_model}", flush=True)

    # ---- Auto-detect new_embeds_dir from W bundle if not given ----
    if not args.new_embeds_dir:
        bundle_dir = first_bundle.get("new_embeds_dir")
        if bundle_dir and os.path.isdir(bundle_dir):
            args.new_embeds_dir = bundle_dir
            print(f">>> Auto-detected new_embeds_dir: {bundle_dir}", flush=True)
    use_cache = bool(args.new_embeds_dir)

    # ---- Load encoders / I2T ----
    t0 = time.time()
    if use_cache:
        print(f">>> Cache mode — reading val V from {args.new_embeds_dir}/val/", flush=True)
        new_vit = new_proc = new_proj = None
    else:
        new_vit, _, _, new_proc, new_proj, _ = load_hf_clip_modules(new_image_model, device)
        for m in (new_vit, new_proj):
            for p_ in m.parameters():
                p_.requires_grad = False

    print(f">>> Loading I2T (image={base_image_model}, text={args.text_model})", flush=True)
    base_model = ImageToTextGenerator(
        image_model_name=base_image_model,
        text_model_name=args.text_model,
        max_length=args.max_length,
        model_type="clip",
        checkpoint_path=args.base_checkpoint,
        freeze_decoder=True,
        device=device,
    )
    base_model.eval()
    for p_ in base_model.parameters():
        p_.requires_grad = False

    if args.decoder_arch is None:
        ckpt_peek = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
        decoder_arch = ckpt_peek.get("decoder_arch", "v1") if isinstance(ckpt_peek, dict) else "v1"
        del ckpt_peek
        print(f">>> decoder_arch (auto-detected): {decoder_arch}", flush=True)
    else:
        decoder_arch = args.decoder_arch
        print(f">>> decoder_arch (CLI override): {decoder_arch}", flush=True)
    print(f">>> Heavy modules loaded in {time.time() - t0:.1f}s", flush=True)

    # ---- Resolve val data ONCE ----
    refs: List[str] = []
    references_list: List[List[str]] = []
    image_ids: List = []
    t0 = time.time()
    if use_cache:
        from src.image_inversion.compute_image_alignment import (
            _load_cached_embeddings, _read_canonical_ids,
        )
        val_dict = json.load(open(args.val_token_path))
        canonical_val_ids = _read_canonical_ids(args.canonical_ids_dir, "val")
        n_target = min(args.num_val_samples, len(canonical_val_ids))
        canonical_val_ids = canonical_val_ids[: n_target]
        for img_id in canonical_val_ids:
            entry = val_dict.get(img_id)
            if entry is None:
                continue
            captions = entry.get("caption") or entry.get("captions") or []
            if isinstance(captions, str):
                captions = [captions]
            captions = [str(c) for c in captions]
            refs.append(captions[0] if captions else "")
            references_list.append(captions)
            image_ids.append(img_id)
        V_all = _load_cached_embeddings(args.new_embeds_dir, "val", canonical_val_ids).to(device)
        print(f">>> Loaded {V_all.shape[0]} val embeddings from cache "
              f"in {time.time() - t0:.1f}s", flush=True)
    else:
        val_ds = ImageTextDataset(
            token_data_path=args.val_token_path,
            image_dir=args.image_dir,
            text_type="caption", split="val",
            return_all_references=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=2, collate_fn=collate_fn,
            **seeded_dataloader_kwargs(args.seed),
        )
        n_target = min(args.num_val_samples, len(val_ds))
        V_chunks = []
        n_done = 0
        for batch in val_loader:
            if n_done >= n_target:
                break
            V_batch = _encode_image_features(batch["images"], new_proc, new_vit, new_proj, device)
            for i in range(V_batch.shape[0]):
                if n_done >= n_target:
                    break
                V_chunks.append(V_batch[i:i + 1].detach())
                refs.append(batch["texts"][i])
                references_list.append(batch["references"][i])
                image_ids.append(batch["image_ids"][i])
                n_done += 1
        V_all = torch.cat(V_chunks, dim=0)
        print(f">>> Encoded {V_all.shape[0]} val images in {time.time() - t0:.1f}s",
              flush=True)

    bleu_metric = evaluate.load("sacrebleu")
    early_stop = not args.no_early_stop
    debug_first_overall = bool(args.debug)

    # ---- Cell loop ----
    for (W_path, lam_path, n_value), n_it, n_cand, n_beam in grid:
        n_tag = _n_tag(W_path)

        # Per-cell output dir.
        bundle_W = torch.load(W_path, map_location="cpu", weights_only=False)
        bundle_lam = torch.load(lam_path, map_location="cpu", weights_only=False)
        lam_mode = bundle_lam.get("mode", "vector")
        lam_space = bundle_lam.get("space", "pooled")
        cell = {
            "num_iterations": int(n_it),
            "num_candidates": int(n_cand),
            "num_beams": int(n_beam),
            "lambda_mode": lam_mode,
            "lambda_space": lam_space,
        }
        tag = _param_tag(cell)
        out_dir = os.path.join(args.output_root, tag, n_tag)
        metrics_path = os.path.join(out_dir, "metrics_approach2.json")
        preds_path = os.path.join(out_dir, "predictions_approach2.json")
        if args.skip_existing and os.path.exists(metrics_path):
            print(f"  SKIP — metrics exist at {metrics_path}", flush=True)
            continue
        os.makedirs(out_dir, exist_ok=True)

        print(f"\n=== Cell N={n_value}  tag={tag}  →  {out_dir} ===", flush=True)

        W = bundle_W["W"].to(device).float()
        lam = bundle_lam["lambda"].to(device).float()
        # Hand the raw projected vector (NOT L2-normalized) to iter_decode_lambda
        # since the closed-form λ was fit on raw V_aligned = V_victim @ W.
        V_aligned_all = V_all @ W                                  # (n_target, D_attack)

        all_preds: List[str] = []
        all_topk: List[List[str]] = []
        all_iters_used: List[int] = []
        all_traces: List[List[dict]] = []

        t_cell = time.time()
        n_target = V_aligned_all.shape[0]
        pbar = tqdm(total=n_target, desc=f"N={n_value} {tag}")
        for i in range(n_target):
            if lam_space == "seq":
                best_text, cand_texts, _scores, trace = iter_decode_lambda_seq(
                    V_aligned_all[i:i + 1], lam, base_model,
                    num_iterations=int(n_it),
                    num_candidates=int(n_cand),
                    num_beams=int(n_beam),
                    target_seq_length=args.target_seq_length,
                    repetition_penalty=args.repetition_penalty,
                    length_penalty=args.length_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                    early_stop_text_match=early_stop,
                    decoder_arch=decoder_arch,
                    debug=debug_first_overall,
                )
            else:
                best_text, cand_texts, _scores, trace = iter_decode_lambda(
                    V_aligned_all[i:i + 1], lam, base_model,
                    num_iterations=int(n_it),
                    num_candidates=int(n_cand),
                    num_beams=int(n_beam),
                    target_seq_length=args.target_seq_length,
                    repetition_penalty=args.repetition_penalty,
                    length_penalty=args.length_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                    early_stop_text_match=early_stop,
                    decoder_arch=decoder_arch,
                    e_t_pool=bundle_lam.get("e_t_pool", "mean"),
                    debug=debug_first_overall,
                )
            debug_first_overall = False
            top1 = (best_text or "").strip()
            all_preds.append(top1)
            all_topk.append([t.strip() for t in cand_texts])
            all_iters_used.append(len(trace))
            all_traces.append(trace)
            trail = "  ".join(
                f"k{step['iter']}=>{step['top_text']!r}" for step in trace
            )
            tqdm.write(
                f"  [{i + 1:>4}/{n_target}] id={image_ids[i]} iters={len(trace)}\n"
                f"        trail: {trail}\n"
                f"        best : {top1!r}\n"
                f"        ref  : {refs[i]!r}"
            )
            pbar.update(1)
        pbar.close()
        print(f"  cell wall: {time.time() - t_cell:.1f}s "
              f"(mean iters used: {float(np.mean(all_iters_used)):.2f}/{n_it + 1})",
              flush=True)

        # Metrics — same schema as iter_text_refine / iter_gen_refine.
        rouge = get_rouge_scores(all_preds, refs)
        bleu = bleu_metric.compute(predictions=all_preds, references=[[r] for r in refs])
        sacrebleu_refs = normalize_multiref_for_sacrebleu(references_list)
        bleu_mr = bleu_metric.compute(predictions=all_preds, references=sacrebleu_refs)
        rouge_mr = get_multi_ref_rouge_scores(all_preds, references_list)
        metrics = {
            "approach": 2,
            "decoding_pipeline": "correction_lambda_iter",
            "param_tag": tag,
            "n_examples": len(all_preds),
            "alignment_path": W_path,
            "correction_lambda_path": lam_path,
            "base_checkpoint": args.base_checkpoint,
            "new_image_model": new_image_model,
            "base_image_model": base_image_model,
            "text_model": args.text_model,
            "decoder_arch": decoder_arch,
            **cell,
            "early_stop_text_match": early_stop,
            "mean_iters_used": round(float(np.mean(all_iters_used)), 3),
            "lambda_mean": float(lam.mean().item()) if lam.dim() > 0 else float(lam.item()),
            "lambda_min":  float(lam.min().item())  if lam.dim() > 0 else float(lam.item()),
            "lambda_max":  float(lam.max().item())  if lam.dim() > 0 else float(lam.item()),
            "bleu": round(bleu["score"], 2),
            "rougeL": round(float(np.mean(rouge["rougeL_f"])), 4),
            "rouge1": round(float(np.mean(rouge["rouge1_f"])), 4),
            "rouge2": round(float(np.mean(rouge["rouge2_f"])), 4),
            "bleu_multiref": round(bleu_mr["score"], 2),
            "rougeL_multiref": round(float(np.mean(rouge_mr["rougeL_f"])), 4),
            "rouge1_multiref": round(float(np.mean(rouge_mr["rouge1_f"])), 4),
            "rouge2_multiref": round(float(np.mean(rouge_mr["rouge2_f"])), 4),
        }
        if int(n_cand) > 1:
            best_preds, _idx = pick_oracle_from_k(all_topk, references_list)
            bleu_or = bleu_metric.compute(predictions=best_preds, references=sacrebleu_refs)
            rouge_or = get_multi_ref_rouge_scores(best_preds, references_list)
            metrics.update({
                "oracle_K": int(n_cand),
                "bleu_oracle": round(bleu_or["score"], 2),
                "rougeL_oracle": round(float(np.mean(rouge_or["rougeL_f"])), 4),
                "rouge1_oracle": round(float(np.mean(rouge_or["rouge1_f"])), 4),
                "rouge2_oracle": round(float(np.mean(rouge_or["rouge2_f"])), 4),
            })

        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        with open(preds_path, "w") as f:
            json.dump({
                "image_ids": image_ids,
                "predictions": all_preds,
                "topk_predictions": all_topk if int(n_cand) > 1 else None,
                "iters_used": all_iters_used,
                "iter_traces": all_traces,
                "references": refs,
                "all_references": references_list,
            }, f, indent=2)
        print(f"  Metrics → {metrics_path}", flush=True)

    print("\n>>> correction_lambda_iter sweep complete.", flush=True)


if __name__ == "__main__":
    main()
