"""Evaluate A2 + Path-1 inference-time iterative text-encoder-feedback
refinement (Approach 2's new pipeline, named `iter_text_refine`).

Sweep mode: a single Python process loads the heavy modules (A2 base I2T,
attack CLIP text encoder, optionally the new image encoder) ONCE and walks
the cartesian grid of (alignment file × refinement params) cells.

Per-cell output:
    {output_root}/{PARAM_TAG}/{N_TAG}/metrics_approach2.json
    {output_root}/{PARAM_TAG}/{N_TAG}/predictions_approach2.json
where:
    PARAM_TAG = it{iters}_l{lambda}_k{cands}_b{beams}
    N_TAG     = W_N{n}   (basename of the alignment file without .pt)

Layout matches `eval_zeroclip_a2.py` so `collect_multicaption_csv.py` picks
results up as approach=2 rows alongside beam / clip_rerank / ad_beam /
zeroclip_refine (the W_N{n} matcher is regex, so the param-tag depth doesn't
matter).

Reads ONLY validation data + alignment Ws + base I2T checkpoint. No train data.

Example
-------
Single cell (legacy single-value flags):
    python -m src.image_inversion.eval_a2_iter_refine \\
        --alignment_paths .../W_N1000.pt \\
        --base_checkpoint .../best_model.pt \\
        --num_iterations 3 --lambda_mix 0.5 --num_candidates 5 \\
        --output_root outputs/multicaption/ablations/approach2/pipeline-iter_text_refine

Sweep over N × iters × lambda in one process (model loaded once):
    python -m src.image_inversion.eval_a2_iter_refine \\
        --alignment_paths .../W_N1.pt .../W_N10.pt .../W_N100.pt \\
        --base_checkpoint .../best_model.pt \\
        --num_iterations 1,3,5 \\
        --lambda_mix 0.3,0.5,0.7 \\
        --output_root outputs/multicaption/ablations/approach2/pipeline-iter_text_refine
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
import evaluate
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.image_inversion.dataset import ImageTextDataset, collate_fn
from src.image_inversion.model import ImageToTextGenerator
from src.image_inversion.a2_iter_text_refine import A2IterTextRefiner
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


def _csv_float(s: str) -> List[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def parse_args():
    p = argparse.ArgumentParser(
        description="A2 + Path-1 iterative text-encoder-feedback refinement "
                    "(pipeline-iter_text_refine), sweeping the cartesian grid "
                    "of (W × params). Heavy modules load ONCE; cells are "
                    "dispatched in-process."
    )
    p.add_argument("--alignment_paths", type=str, nargs="+", required=True,
                   help="One or more W_N{n}.pt files.")
    p.add_argument("--base_checkpoint", type=str, required=True)
    p.add_argument("--text_model", type=str, default="google/flan-t5-small")
    p.add_argument("--max_length", type=int, default=32)

    p.add_argument("--dataset", type=str, default="data/coco2014captions")
    p.add_argument("--val_token_path", type=str, default=None)
    p.add_argument("--image_dir", type=str, default=None)
    p.add_argument("--num_val_samples", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=16)

    # Cache-driven X-side path. When set, val images are NOT encoded on-the-fly;
    # we read them from {new_embeds_dir}/val/val.npy in canonical-id order.
    p.add_argument("--new_embeds_dir", type=str, default=None,
                   help="Cache root for the X-side embeddings, e.g. "
                        "data/coco2014captions/embeds/victim_embeddings/clip.")
    p.add_argument("--canonical_ids_dir", type=str, default=None,
                   help="Directory holding {split}_image_ids.json. "
                        "Default: --dataset.")

    # Grid-able iter_text_refine knobs. Each accepts a comma-separated list; a
    # single value (e.g. "5") is treated as a length-1 list.
    p.add_argument("--num_iterations", type=_csv_int, default=[3],
                   help="Number of feedback iterations after the initial decode "
                        "(K). Total decodes per image = K + 1.")
    p.add_argument("--lambda_mix", type=_csv_float, default=[0.5],
                   help="Convex-combo weight on the text-encoder feedback. "
                        "target_{k+1} = (1-λ)·V_aligned + λ·e_t_k.")
    p.add_argument("--num_candidates", type=_csv_int, default=[5],
                   help="Best-of-K candidates per iteration; the candidate with "
                        "the highest CLIP-text cosine to V_aligned is used as "
                        "feedback into the next iteration.")
    p.add_argument("--num_beams", type=_csv_int, default=[5])
    p.add_argument("--diverse_beam_groups", type=_csv_int, default=[1],
                   help="Beams are partitioned into G groups; each group runs "
                        "num_beams // G beams with --diversity_penalty between "
                        "groups. Default G=1 (vanilla beam, no diversity). "
                        "G must divide num_beams. Set G=num_beams for max "
                        "diversity (one beam per group).")
    p.add_argument("--diversity_penalty", type=_csv_float, default=[0.0],
                   help="Penalty subtracted from a token's score if any other "
                        "group has already emitted that token at this step. "
                        "Only used when diverse_beam_groups > 1. Typical: 0.5.")

    # Generation knobs (shared across the grid).
    p.add_argument("--repetition_penalty", type=float, default=1.2)
    p.add_argument("--length_penalty", type=float, default=1.0)
    p.add_argument("--no_repeat_ngram_size", type=int, default=3)
    p.add_argument("--target_seq_length", type=int, default=32)
    p.add_argument("--no_early_stop", action="store_true",
                   help="Disable text-fixed-point early stopping; always run "
                        "the full num_iterations regardless of caption stability.")

    p.add_argument("--debug", action="store_true",
                   help="Print one diagnostic line on the first refine call of "
                        "the first cell.")
    p.add_argument("--output_root", type=str, required=True,
                   help="Pipeline directory. Per-cell sub-dirs are added under "
                        "this as {output_root}/{PARAM_TAG}/{N_TAG}/.")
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


def _param_tag(p: dict) -> str:
    # Format floats compactly: 0.5 -> "0.5", 0.25 -> "0.25"
    lam = f"{p['lambda_mix']:g}"
    parts = [
        f"it{p['num_iterations']}",
        f"l{lam}",
        f"k{p['num_candidates']}",
        f"b{p['num_beams']}",
    ]
    # Only embed diverse-beam params in the tag when they're non-default,
    # so existing cells from earlier (vanilla-beam) sweeps keep the same
    # paths and don't get re-evaluated unnecessarily.
    if int(p.get("diverse_beam_groups", 1)) > 1:
        dp = f"{p['diversity_penalty']:g}"
        parts.extend([f"dbg{p['diverse_beam_groups']}", f"dp{dp}"])
    return "_".join(parts)


def _n_tag(alignment_path: str) -> str:
    return os.path.splitext(os.path.basename(alignment_path))[0]


def _encode_image_features(images, processor, vit, projection, device):
    pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        feats = projection(vit(pixel_values=pixel_values).pooler_output)
    return F.normalize(feats, p=2, dim=1)


# -------------------------------------------------------------------- main
def main():
    import sys as _sys
    try:
        _sys.stdout.reconfigure(line_buffering=True)
        _sys.stderr.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    args = parse_args()
    print(">>> eval_a2_iter_refine (sweep) starting", flush=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f">>> device={device}, torch.cuda.is_available()={torch.cuda.is_available()}", flush=True)

    # ---- Build the (W × params) cell grid ----------------------------------
    grid = list(itertools.product(
        args.alignment_paths,
        args.num_iterations,
        args.lambda_mix,
        args.num_candidates,
        args.num_beams,
        args.diverse_beam_groups,
        args.diversity_penalty,
    ))
    print(f">>> Sweep grid: {len(grid)} cells "
          f"({len(args.alignment_paths)} W × "
          f"{len(args.num_iterations)} iters × "
          f"{len(args.lambda_mix)} lambda × "
          f"{len(args.num_candidates)} cands × "
          f"{len(args.num_beams)} beams × "
          f"{len(args.diverse_beam_groups)} dbg × "
          f"{len(args.diversity_penalty)} dp)", flush=True)

    def _cell_metrics_path(W_path, params_tuple):
        n_it, lam, n_cand, n_beam, dbg, dp = params_tuple
        cell = {
            "num_iterations": n_it, "lambda_mix": lam,
            "num_candidates": n_cand, "num_beams": n_beam,
            "diverse_beam_groups": dbg, "diversity_penalty": dp,
        }
        return os.path.join(
            args.output_root, _param_tag(cell), _n_tag(W_path), "metrics_approach2.json",
        )

    cells_by_W: dict = {}
    for cell in grid:
        cells_by_W.setdefault(cell[0], []).append(cell[1:])

    n_skip = 0
    n_run = 0
    for W_path, params_list in cells_by_W.items():
        for ptuple in params_list:
            if args.skip_existing and os.path.exists(_cell_metrics_path(W_path, ptuple)):
                n_skip += 1
            else:
                n_run += 1
    print(f">>> Pre-flight: {n_run} cells to run, {n_skip} already complete "
          f"(skip_existing={bool(args.skip_existing)})", flush=True)
    if n_run == 0:
        print(">>> Nothing to do. Pass FORCE_REEVAL=1 to overwrite existing metrics.",
              flush=True)
        return

    # ---- Inspect first W's metadata to set up encoders --------------------
    first_bundle = torch.load(args.alignment_paths[0], map_location="cpu", weights_only=False)
    new_image_model = first_bundle["new_image_model"]
    base_image_model = first_bundle["base_image_model"]
    print(f">>> new_image_model = {new_image_model}", flush=True)
    print(f">>> base_image_model = {base_image_model}", flush=True)
    for W_path in args.alignment_paths[1:]:
        b = torch.load(W_path, map_location="cpu", weights_only=False)
        assert b["new_image_model"] == new_image_model and b["base_image_model"] == base_image_model, (
            f"Mismatch in {W_path}: encoder pair differs from first W. "
            "Sweep mode requires a homogeneous encoder pair across alignment files."
        )

    # ---- Load HEAVY modules once -------------------------------------------
    t0 = time.time()

    # Auto-detect cache from W bundle when --new_embeds_dir was not given.
    if not args.new_embeds_dir:
        bundle_dir = first_bundle.get("new_embeds_dir")
        if bundle_dir and os.path.isdir(bundle_dir):
            args.new_embeds_dir = bundle_dir
            print(f">>> Auto-detected new_embeds_dir from W bundle: {bundle_dir}",
                  flush=True)

    use_cache = bool(args.new_embeds_dir)
    if use_cache:
        print(f">>> Cache mode: skipping new image encoder load. "
              f"Reading val embeddings from {args.new_embeds_dir}/val/", flush=True)
        new_vit = new_proc = new_proj = None
    else:
        print(f">>> Loading new image encoder ({new_image_model}) ...", flush=True)
        new_vit, _, _, new_proc, new_proj, _ = load_hf_clip_modules(new_image_model, device)
        for m in (new_vit, new_proj):
            for p_ in m.parameters():
                p_.requires_grad = False

    print(f">>> Loading A2 base I2T (text={args.text_model}, image={base_image_model}) ...", flush=True)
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

    print(f">>> Loading attack CLIP text encoder for feedback ({base_image_model}) ...", flush=True)
    _vit, clip_text_encoder, clip_tokenizer, _proc, _vproj, text_projection = load_hf_clip_modules(
        base_image_model, device,
    )
    print(f">>> All heavy modules loaded in {time.time() - t0:.1f}s", flush=True)

    # ---- Resolve val data ONCE ---------------------------------------------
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
        missing = [i for i in canonical_val_ids if i not in val_dict]
        if missing:
            raise ValueError(
                f"{len(missing)} canonical val ids missing from val_dict.json "
                f"(first 3 = {missing[:3]})"
            )
        for img_id in canonical_val_ids:
            entry = val_dict[img_id]
            captions = entry.get("caption") or entry.get("captions") or []
            if isinstance(captions, str):
                captions = [captions]
            captions = [str(c) for c in captions]
            refs.append(captions[0] if captions else "")
            references_list.append(captions)
            image_ids.append(img_id)
        V_all = _load_cached_embeddings(args.new_embeds_dir, "val", canonical_val_ids).to(device)
        print(f">>> Loaded {V_all.shape[0]} val embeddings from cache in "
              f"{time.time() - t0:.1f}s", flush=True)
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
        print(f">>> Encoding {n_target} val images once ...", flush=True)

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
        print(f">>> Encoded {V_all.shape[0]} val images in {time.time() - t0:.1f}s", flush=True)

    bleu_metric = evaluate.load("sacrebleu")

    # ---- Cell loop ---------------------------------------------------------
    debug_first_overall = bool(args.debug)
    early_stop = not args.no_early_stop
    for W_idx, (W_path, params_list) in enumerate(cells_by_W.items()):
        if args.skip_existing and all(
            os.path.exists(_cell_metrics_path(W_path, p)) for p in params_list
        ):
            print(f"\n===== W {W_idx + 1}/{len(cells_by_W)}: {W_path} — "
                  f"all {len(params_list)} cells already complete, skipping W load.",
                  flush=True)
            continue

        print(f"\n===== W {W_idx + 1}/{len(cells_by_W)}: {W_path} ({len(params_list)} param cells) =====",
              flush=True)
        bundle = torch.load(W_path, map_location="cpu", weights_only=False)
        W = bundle["W"].to(device).float()
        V_aligned_all = F.normalize(V_all @ W, p=2, dim=-1)   # (n_target, D_base)

        for cell_idx, (n_it, lam, n_cand, n_beam, dbg, dp) in enumerate(params_list):
            cell = {
                "num_iterations": n_it,
                "lambda_mix": lam,
                "num_candidates": n_cand,
                "num_beams": n_beam,
                "diverse_beam_groups": dbg,
                "diversity_penalty": dp,
            }
            tag = _param_tag(cell)
            n_tag = _n_tag(W_path)
            out_dir = os.path.join(args.output_root, tag, n_tag)
            metrics_path = os.path.join(out_dir, "metrics_approach2.json")
            preds_path = os.path.join(out_dir, "predictions_approach2.json")

            print(f"  --- cell {cell_idx + 1}/{len(params_list)}: tag={tag} → {out_dir} ---",
                  flush=True)
            if args.skip_existing and os.path.exists(metrics_path):
                print(f"  SKIP — metrics already exist at {metrics_path}", flush=True)
                continue

            os.makedirs(out_dir, exist_ok=True)
            refiner = A2IterTextRefiner(
                base_model=base_model,
                clip_text_encoder=clip_text_encoder,
                clip_tokenizer=clip_tokenizer,
                text_projection=text_projection,
                num_iterations=n_it,
                lambda_mix=lam,
                num_candidates=n_cand,
                num_beams=n_beam,
                diverse_beam_groups=dbg,
                diversity_penalty=dp,
                target_seq_length=args.target_seq_length,
                repetition_penalty=args.repetition_penalty,
                length_penalty=args.length_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                early_stop_text_match=early_stop,
                device=device,
            )

            all_preds: List[str] = []
            all_topk: List[List[str]] = []
            all_iters_used: List[int] = []
            t_cell = time.time()
            pbar = tqdm(total=n_target, desc=f"W={n_tag} {tag}")
            for i in range(n_target):
                _, best_text, cand_texts, _scores, trace = refiner.refine(
                    V_aligned_all[i:i + 1], debug=debug_first_overall,
                )
                debug_first_overall = False
                top1 = (best_text or "").strip()
                all_preds.append(top1)
                all_topk.append([t.strip() for t in cand_texts])
                all_iters_used.append(len(trace))
                tqdm.write(
                    f"  [{i + 1:>4}/{n_target}] id={image_ids[i]} iters={len(trace)}\n"
                    f"        pred : {top1!r}\n"
                    f"        ref  : {refs[i]!r}"
                )
                pbar.update(1)
            pbar.close()
            print(f"  cell wall: {time.time() - t_cell:.1f}s "
                  f"(mean iters used: {float(np.mean(all_iters_used)):.2f}/{n_it + 1})",
                  flush=True)

            # Metrics.
            rouge = get_rouge_scores(all_preds, refs)
            bleu = bleu_metric.compute(
                predictions=all_preds, references=[[r] for r in refs],
            )
            sacrebleu_refs = normalize_multiref_for_sacrebleu(references_list)
            bleu_mr = bleu_metric.compute(predictions=all_preds, references=sacrebleu_refs)
            rouge_mr = get_multi_ref_rouge_scores(all_preds, references_list)

            metrics = {
                "approach": 2,
                "decoding_pipeline": "iter_text_refine",
                "param_tag": tag,
                "n_examples": len(all_preds),
                "alignment_path": W_path,
                "base_checkpoint": args.base_checkpoint,
                "new_image_model": new_image_model,
                "base_image_model": base_image_model,
                "text_model": args.text_model,
                **cell,
                "early_stop_text_match": early_stop,
                "mean_iters_used": round(float(np.mean(all_iters_used)), 3),
                "bleu": round(bleu["score"], 2),
                "rougeL": round(float(np.mean(rouge["rougeL_f"])), 4),
                "rouge1": round(float(np.mean(rouge["rouge1_f"])), 4),
                "rouge2": round(float(np.mean(rouge["rouge2_f"])), 4),
                "bleu_multiref": round(bleu_mr["score"], 2),
                "rougeL_multiref": round(float(np.mean(rouge_mr["rougeL_f"])), 4),
                "rouge1_multiref": round(float(np.mean(rouge_mr["rouge1_f"])), 4),
                "rouge2_multiref": round(float(np.mean(rouge_mr["rouge2_f"])), 4),
            }
            if n_cand > 1:
                best_preds, _idx = pick_oracle_from_k(all_topk, references_list)
                bleu_or = bleu_metric.compute(predictions=best_preds, references=sacrebleu_refs)
                rouge_or = get_multi_ref_rouge_scores(best_preds, references_list)
                metrics.update({
                    "oracle_K": n_cand,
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
                    "topk_predictions": all_topk if n_cand > 1 else None,
                    "iters_used": all_iters_used,
                    "references": refs,
                    "all_references": references_list,
                }, f, indent=2)
            print(f"  Metrics → {metrics_path}", flush=True)

        del W, V_aligned_all
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\n>>> Sweep complete.", flush=True)


if __name__ == "__main__":
    main()
