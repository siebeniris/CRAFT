"""
Alignment-only ablation: sweep (N × init_lambda × anchor_lambda × tau × ...)
over a SINGLE pre-extracted embedding pool, then report alignment-level
metrics (cosine, MSE, retrieval@K, MRR). No decoder, no captioning.

Why a separate script
---------------------
`compute_sparse_alignment.py` is the production fitter — one final W per N,
saved as `W_sparse_em_N{n}.pt`. This script is the **inner-loop optimizer**
for picking the hyperparameters that fitter should use:

  * Embeddings (V_i, {Y_ij}) are extracted ONCE up to max(shot_sizes) train
    samples and max val samples. The whole CLIP / T5 forward pass cost is
    paid once.
  * Every grid cell is then a few small matrix ops:
        (a) ridge W0 = solve(V_n^T V_n + λ_init·I, V_n^T Y_init)
        (b) for n_iters EM rounds: sparsemax E-step + anchored M-step
        (c) evaluate W against val:
              cos_to_own   — mean cosine to first reference
              mse_to_own
              R@1 / R@5 / R@10 — retrieval over the full val target pool
              MRR             — mean reciprocal rank of best own-ref
        (d) write a single row to alignment_metrics.csv
  * Cell cost: O(D_src^3) for the solve plus O(V × M) cosine matrix for
    retrieval. With D~768 and V~500, M~3000, that's tens of milliseconds
    per cell on GPU.

So a sweep over hundreds of (N, init_lambda, anchor_lambda, tau, n_iters,
confidence_mode, init_target_strategy) configurations finishes in minutes
once the embeddings are loaded.

Output: `${output_dir}/alignment_metrics.csv` (one row per cell), readable
by any downstream plotting helper (not shipped with this repo).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from dataclasses import replace as dataclass_replace
from typing import Iterable

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.image_inversion.alignment_refinement import (
    anchored_weighted_normal_equation,
    init_targets_from_sets,
    sparse_e_step,
)
from src.image_inversion.compute_sparse_alignment import (
    AlignmentSet,
    _build_clip_paths,
    _make_loader,
    extract_a1_sets,
    extract_a2_sets,
)
from src.image_inversion.defenses import (
    apply_defense,
    defense_spec_str,
    defense_tag,
    parse_defense_spec,
)
from src.image_inversion.model import ImageToTextGenerator
from src.inversion_utils import fit_W_ridge, set_seed


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def _parse_floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _parse_ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _parse_strs(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def parse_args():
    p = argparse.ArgumentParser(
        description="Alignment-only ablation: cosine + retrieval metrics over a hyper-grid."
    )
    p.add_argument("--approach", type=int, choices=[1, 2], required=True)

    # Data.
    p.add_argument("--dataset", type=str, default="data/coco2014captions")
    p.add_argument("--train_token_path", type=str, default=None)
    p.add_argument("--val_token_path", type=str, default=None)
    p.add_argument("--image_dir", type=str, default=None)
    p.add_argument("--text_type", type=str, default="caption",
                   choices=["caption", "tokens", "relations"])
    p.add_argument("--max_targets_per_image", type=int, default=0,
                   help="0 = all references; N = first N.")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--num_val_samples", type=int, default=500)

    # Approach 1 models.
    p.add_argument("--image_model", type=str, default="openai/clip-vit-large-patch14")
    p.add_argument("--text_model", type=str, default="google/flan-t5-small")
    p.add_argument("--max_length", type=int, default=32)

    # Approach 2 models.
    p.add_argument("--new_image_model", type=str, default="openai/clip-vit-large-patch14")
    p.add_argument("--base_image_model", type=str, default="openai/clip-vit-base-patch32")
    p.add_argument("--a2_target_modalities", type=str, default="image_text",
                   choices=["image", "text", "image_text"])

    # Hyper-grid (comma-separated lists).
    p.add_argument("--shot_sizes", type=str, default="1,10,100,1000,10000")
    p.add_argument("--init_lambdas", type=str, default="1e-5,1e-4,1e-3,1e-2",
                   help="Ridge λ for the initial W0 fit. Sweep this — bigger "
                        "values = stronger shrinkage, better generalization at "
                        "small N, worse fit at large N.")
    p.add_argument("--anchor_lambdas", type=str, default="1e-3",
                   help="Anchor strength λ‖W − W0‖² in the sparse-EM M-step.")
    p.add_argument("--taus", type=str, default="0.1",
                   help="Sparsemax temperature on cos/τ. Lower → sharper.")
    p.add_argument("--n_iters_list", type=str, default="0,3",
                   help="Refinement iterations. 0 = pure ridge baseline.")
    p.add_argument("--confidence_modes", type=str, default="max_prob",
                   help="One or more of: max_prob, margin, expected_cos.")
    p.add_argument("--init_target_strategies", type=str, default="first",
                   help="One or more of: first (use first caption per image), "
                        "mean (centroid of all captions).")
    p.add_argument("--retrieval_ks", type=str, default="1,5,10",
                   help="K values for R@K retrieval metric.")
    p.add_argument("--defense_specs", type=str, default="none",
                   help="Comma-separated defense specs applied to source "
                        "embeddings BEFORE W is fit (and re-applied to val "
                        "sources before evaluation). Examples: "
                        "'none', 'spherical_dp:sigma=0.05', "
                        "'nonlinear_bottleneck:seed=0:keep_dim=384'. "
                        "Each defense becomes an outer axis of the sweep — "
                        "every (defense × cell) combination produces one row.")

    # Output.
    p.add_argument("--output_dir", type=str, default=None,
                   help="Top-level output dir. Defaults to "
                        "outputs/alignment_ablation/approach{N}/.")
    p.add_argument("--run_tag", type=str, default=None,
                   help="If set, results are written under <output_dir>/<run_tag>/ "
                        "so multiple runs with different hyper-grids never "
                        "clobber each other. Recommended values: SLURM job ID, "
                        "git short SHA, or a free-form name like 'tau_sweep'.")
    p.add_argument("--save_per_cell_json", action="store_true",
                   help="Also dump a tiny per-cell JSON next to the CSV row.")
    p.add_argument("--no_overwrite", action="store_true",
                   help="Refuse to start if alignment_metrics.csv already "
                        "exists in the resolved output dir.")

    args = p.parse_args()
    if args.train_token_path is None:
        args.train_token_path = f"{args.dataset}/train_dict.json"
    if args.val_token_path is None:
        args.val_token_path = f"{args.dataset}/val_dict.json"
    if args.image_dir is None:
        args.image_dir = f"{args.dataset}/images"
    if args.output_dir is None:
        args.output_dir = f"outputs/alignment_ablation/approach{args.approach}"
    # If a run tag is supplied, every artifact goes one directory deeper
    # so re-runs with different grids never collide. Each leaf dir is
    # therefore a self-contained ablation: alignment_metrics.csv +
    # optional cells/ + plots/ later from the plotter.
    if args.run_tag:
        args.output_dir = os.path.join(args.output_dir, args.run_tag)
    return args


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

@torch.no_grad()
def _retrieval_metrics(
    W: torch.Tensor,
    val: AlignmentSet,
    ks: Iterable[int],
    device: torch.device,
) -> dict:
    """R@K and MRR over the full val target pool.

    For each query i with W·V_i, rank ALL valid val targets across all val
    examples by cosine similarity. A hit at rank ≤ K means at least one of
    the image's own references is in the top-K.
    """
    V = val.sources.to(device)
    targets = val.targets.to(device)
    mask = val.target_mask.to(device)

    pred = V @ W
    pred_n = F.normalize(pred.float(), p=2, dim=1, eps=1e-6)

    # Build a flat target pool with back-pointers to the owning val example.
    valid_idx = mask.nonzero(as_tuple=False)              # (M, 2): [example_idx, slot_idx]
    Y_pool = targets[valid_idx[:, 0], valid_idx[:, 1]]    # (M, D_tgt)
    owners = valid_idx[:, 0]                              # (M,) val example each target belongs to
    Y_pool_n = F.normalize(Y_pool.float(), p=2, dim=1, eps=1e-6)

    sim = pred_n @ Y_pool_n.T                              # (V, M)
    sorted_idx = sim.argsort(dim=1, descending=True)       # (V, M)

    # own_mask[i, slot] = True iff the target at flat-slot belongs to query i.
    arange = torch.arange(V.size(0), device=device).unsqueeze(1)
    own_mask = owners.unsqueeze(0) == arange               # (V, M)
    own_in_sorted = own_mask.gather(1, sorted_idx)         # (V, M)

    # Rank of the first own-ref hit (1-indexed). argmax over bool returns the
    # first True position; every row has ≥1 own ref by construction.
    first_own_rank = own_in_sorted.float().argmax(dim=1) + 1

    out = {"MRR": round(float((1.0 / first_own_rank.float()).mean()), 4)}
    for k in ks:
        hit = own_in_sorted[:, :k].any(dim=1).float().mean()
        out[f"R@{int(k)}"] = round(float(hit), 4)
    return out


@torch.no_grad()
def _basic_alignment_metrics(
    W: torch.Tensor,
    val: AlignmentSet,
    device: torch.device,
) -> dict:
    """Cosine and MSE of W·V to the FIRST reference target per example."""
    V = val.sources.to(device)
    Y_first = val.targets[:, 0].to(device)
    pred = V @ W
    mse = F.mse_loss(pred.float(), Y_first.float()).item()
    cos = F.cosine_similarity(
        F.normalize(pred.float(), p=2, dim=1, eps=1e-6),
        F.normalize(Y_first.float(), p=2, dim=1, eps=1e-6),
        dim=1,
    ).mean()
    # Mean cosine across ALL valid references — measures whether W·V is
    # close to *any* of the image's references, not just the first.
    targets_all = val.targets.to(device)
    mask_all = val.target_mask.to(device).float()
    cos_all = F.cosine_similarity(
        F.normalize(pred.float(), p=2, dim=1, eps=1e-6).unsqueeze(1),
        F.normalize(targets_all.float(), p=2, dim=2, eps=1e-6),
        dim=2,
    )                                                      # (V, K)
    cos_max = (cos_all * mask_all - (1 - mask_all) * 1e9).max(dim=1).values
    cos_mean_over_refs = (cos_all * mask_all).sum(dim=1) / mask_all.sum(dim=1).clamp(min=1)
    return {
        "mse_to_first":      round(float(mse), 6),
        "cos_to_first":      round(float(cos), 4),
        "cos_to_best_ref":   round(float(cos_max.mean()), 4),
        "cos_avg_over_refs": round(float(cos_mean_over_refs.mean()), 4),
    }


def evaluate_W(W: torch.Tensor, val: AlignmentSet, ks: list[int], device) -> dict:
    out = _basic_alignment_metrics(W, val, device)
    out.update(_retrieval_metrics(W, val, ks, device))
    return out


# ----------------------------------------------------------------------
# Sparse-EM step (inline, reusing primitives)
# ----------------------------------------------------------------------

def _run_sparse_em(
    W0: torch.Tensor,
    train: AlignmentSet,
    n: int,
    anchor_lambda: float,
    tau: float,
    n_iters: int,
    confidence_mode: str,
    device: torch.device,
) -> torch.Tensor:
    if n_iters <= 0:
        return W0

    V = train.sources[:n].to(device)
    T = train.targets[:n].to(device)
    mask = train.target_mask[:n].to(device)
    W = W0.to(device).clone()

    for _ in range(n_iters):
        e = sparse_e_step(V, T, mask, W, tau=tau, confidence_mode=confidence_mode)
        W = anchored_weighted_normal_equation(
            V, e.targets_tilde, e.confidence,
            lambda_reg=anchor_lambda, W0=W0.to(device),
        )
    return W


# ----------------------------------------------------------------------
# Main sweep
# ----------------------------------------------------------------------

def main():
    args = parse_args()
    set_seed(42)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    csv_path_check = os.path.join(args.output_dir, "alignment_metrics.csv")
    if args.no_overwrite and os.path.isfile(csv_path_check):
        raise SystemExit(
            f"Refusing to overwrite existing CSV at {csv_path_check}. "
            f"Pass a different --run_tag or remove --no_overwrite."
        )
    print(f"Writing alignment ablation outputs into: {args.output_dir}")
    # Persist the resolved config so the leaf dir is self-describing.
    with open(os.path.join(args.output_dir, "run_meta.json"), "w") as f:
        json.dump(vars(args), f, indent=2, default=str)

    shot_sizes = sorted(set(_parse_ints(args.shot_sizes)))
    init_lambdas = _parse_floats(args.init_lambdas)
    anchor_lambdas = _parse_floats(args.anchor_lambdas)
    taus = _parse_floats(args.taus)
    n_iters_list = sorted(set(_parse_ints(args.n_iters_list)))
    confidence_modes = _parse_strs(args.confidence_modes)
    init_strategies = _parse_strs(args.init_target_strategies)
    retrieval_ks = sorted(set(_parse_ints(args.retrieval_ks)))
    defense_strs = _parse_strs(args.defense_specs) or ["none"]
    defense_specs_list = [parse_defense_spec(s) for s in defense_strs]
    max_n = max(shot_sizes)

    # ------------------------------------------------------------------
    # 1. Embeddings — one pass for the whole sweep
    # ------------------------------------------------------------------
    train_loader = _make_loader(args, args.train_token_path, shuffle=True)
    val_loader = _make_loader(args, args.val_token_path, shuffle=False)

    if args.approach == 1:
        model = ImageToTextGenerator(
            image_model_name=args.image_model,
            text_model_name=args.text_model,
            max_length=args.max_length,
            model_type="clip",
            device=device,
        )
        model.eval()

        def extract(loader, n):
            return extract_a1_sets(args, loader, n, device, model=model)
    else:
        new_clip = _build_clip_paths(args.new_image_model, device)
        base_clip = _build_clip_paths(args.base_image_model, device)

        def extract(loader, n):
            return extract_a2_sets(
                args, loader, n, device, new_clip=new_clip, base_clip=base_clip,
            )

    print(f"Extracting train embeddings (max_n={max_n})")
    train = extract(train_loader, max_n)
    print(f"Train: V={tuple(train.sources.shape)}, T={tuple(train.targets.shape)}")
    print(f"Extracting val embeddings (val={args.num_val_samples})")
    val = extract(val_loader, args.num_val_samples)
    print(f"Val:   V={tuple(val.sources.shape)}, T={tuple(val.targets.shape)}")

    # ------------------------------------------------------------------
    # 2. Sweep grid
    # ------------------------------------------------------------------
    csv_path = os.path.join(args.output_dir, "alignment_metrics.csv")
    cells = list(itertools.product(
        shot_sizes, init_lambdas, init_strategies,
        anchor_lambdas, taus, n_iters_list, confidence_modes,
    ))
    print(f"Sweeping {len(defense_specs_list)} defense(s) × {len(cells)} cells "
          f"= {len(defense_specs_list) * len(cells)} rows → {csv_path}")

    rows: list[dict] = []
    fieldnames = [
        "approach", "defense", "method", "N", "actual_n",
        "init_lambda", "init_strategy",
        "anchor_lambda", "tau", "n_iters", "confidence_mode",
        "a2_target_modalities",
        "mse_to_first", "cos_to_first",
        "cos_to_best_ref", "cos_avg_over_refs",
        "MRR",
    ] + [f"R@{k}" for k in retrieval_ks]

    # Outer axis: defense. Defended sources change → W0 cache is per-defense.
    # Independent noise seeds for train vs. val so stochastic defenses don't
    # give the attacker a deterministic shift that ridge can absorb.
    for d_idx, defense_spec in enumerate(defense_specs_list):
        spec_str = defense_spec_str(defense_spec)
        print(f"\n===== Defense {d_idx + 1}/{len(defense_specs_list)}: "
              f"{spec_str} =====")
        def_train_V = apply_defense(
            train.sources, defense_spec, noise_seed=1000 + 2 * d_idx,
        )
        def_val_V = apply_defense(
            val.sources, defense_spec, noise_seed=1000 + 2 * d_idx + 1,
        )
        def_train = dataclass_replace(train, sources=def_train_V)
        def_val = dataclass_replace(val, sources=def_val_V)

        # Cache W0 across (anchor_lambda, tau, n_iters, conf_mode) within a
        # single defense — they only depend on (N, init_lambda, init_strategy).
        W0_cache: dict[tuple, torch.Tensor] = {}

        for (n, init_lambda, init_strategy,
             anchor_lambda, tau, n_iters, conf_mode) in tqdm(
                cells, desc=f"cells [{spec_str}]"):
            actual_n = min(n, def_train.sources.shape[0])
            if actual_n <= 0:
                continue

            cache_key = (actual_n, init_lambda, init_strategy)
            if cache_key not in W0_cache:
                sub_V = def_train.sources[:actual_n].to(device)
                sub_T = def_train.targets[:actual_n].to(device)
                sub_mask = def_train.target_mask[:actual_n].to(device)
                init_targets = init_targets_from_sets(
                    sub_T, sub_mask, strategy=init_strategy,
                )
                W0_cache[cache_key] = fit_W_ridge(
                    sub_V, init_targets, init_lambda,
                ).float()
            W0 = W0_cache[cache_key]

            method = "ridge" if n_iters == 0 else "sparse_em"
            try:
                W = _run_sparse_em(
                    W0=W0, train=def_train, n=actual_n,
                    anchor_lambda=anchor_lambda, tau=tau,
                    n_iters=n_iters, confidence_mode=conf_mode,
                    device=device,
                )
            except Exception as exc:                            # noqa: BLE001
                print(f"[skip cell] def={spec_str} {cache_key} | "
                      f"n_iters={n_iters} τ={tau} "
                      f"λ_anchor={anchor_lambda} mode={conf_mode}: {exc}")
                continue

            metrics = evaluate_W(W, def_val, retrieval_ks, device)
            row = {
                "approach": args.approach,
                "defense": spec_str,
                "method": method,
                "N": n,
                "actual_n": actual_n,
                "init_lambda": init_lambda,
                "init_strategy": init_strategy,
                "anchor_lambda": anchor_lambda if method != "ridge" else "",
                "tau": tau if method != "ridge" else "",
                "n_iters": n_iters,
                "confidence_mode": conf_mode if method != "ridge" else "",
                "a2_target_modalities":
                    args.a2_target_modalities if args.approach == 2 else "",
                **metrics,
            }
            rows.append(row)
            if args.save_per_cell_json:
                sub = os.path.join(args.output_dir, "cells")
                os.makedirs(sub, exist_ok=True)
                tag = (f"{defense_tag(defense_spec)}_N{actual_n}_il{init_lambda}_"
                       f"is{init_strategy}_al{anchor_lambda}_t{tau}_"
                       f"ni{n_iters}_{conf_mode}")
                with open(os.path.join(sub, f"{tag}.json"), "w") as f:
                    json.dump(row, f, indent=2, default=str)

    # ------------------------------------------------------------------
    # 3. Save CSV
    # ------------------------------------------------------------------
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Saved {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    main()
