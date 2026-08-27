"""Align victim embeddings to Kandinsky attack space, then generate images.

Two stages, both per (victim, N):

    1. Fit W ∈ R^{D_victim × 1280} by ridge regression on N (V_victim, V_kandinsky)
       pairs from the train split. L2-normalize both sides first.
    2. Apply W to victim val/test embeddings → V_aligned in Kandinsky bigG space.
       Feed V_aligned directly into the Kandinsky 2.2 decoder pipeline
       (KandinskyV22Pipeline) to render images.

Attack embeddings come from `extract_kandinsky_attack_embeds.py`. Victim
embeddings come from FSII's existing victim cache layout. Image IDs in the
two caches must line up positionally — that's enforced by both extractors
following the same canonical ID ordering.

Output layout per (victim, N) configuration:
    <output_dir>/victim-<v>/N<n>/
        W.pt
        alignment_metrics.json
        images/<image_id>.png
        generation_metadata.json

Example:
    python -m src.image_inversion.align_and_generate_kandinsky \\
        --victim cohere \\
        --victim_embeds_dir data/coco2014captions/embeds/victim_embeddings/cohere \\
        --attack_embeds_dir data/coco2014captions/embeds/attack_embeddings/kandinsky \\
        --eval_split val \\
        --N_list 1 10 100 1000 10000 \\
        --num_images 500 \\
        --output_dir outputs/kandinsky_attack \\
        --reg_lambda 1e-3
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Embedding I/O — handles both flat and nested FSII layouts.
# ---------------------------------------------------------------------------

def _resolve_embed_files(root: Path, split: str) -> Tuple[Path, Path]:
    """Returns (npy_path, ids_path) for a given split under `root`.

    Supports both flat (root/<split>.npy) and nested (root/<split>/<split>.npy)
    layouts. Also handles the `random/dim1280` nesting if `root` ends in random.
    """
    if root.name == "random" and (root / "dim1280").is_dir():
        root = root / "dim1280"

    flat_npy = root / f"{split}.npy"
    flat_ids = root / f"{split}_image_ids.json"
    nested_npy = root / split / f"{split}.npy"
    nested_ids = root / split / f"{split}_image_ids.json"

    if flat_npy.exists() and flat_ids.exists():
        return flat_npy, flat_ids
    if nested_npy.exists() and nested_ids.exists():
        return nested_npy, nested_ids
    raise FileNotFoundError(
        f"Could not find {split} npy/ids under {root}. "
        f"Looked for {flat_npy}, {nested_npy}."
    )


def load_split(root: Path, split: str) -> Tuple[torch.Tensor, List[str]]:
    npy_path, ids_path = _resolve_embed_files(root, split)
    feats = torch.from_numpy(np.load(npy_path)).float()
    with open(ids_path) as f:
        ids = [str(i) for i in json.load(f)]
    return feats, ids


# ---------------------------------------------------------------------------
# Alignment — closed-form regularized least squares.
# ---------------------------------------------------------------------------

def fit_W(V_victim: torch.Tensor, V_attack: torch.Tensor,
          reg_lambda: float | None) -> torch.Tensor:
    """Ridge regression: W = (X^T X + λI)^{-1} X^T Y.

    Both inputs are L2-normalized first so the residual is comparable
    across (victim, N) cells. Returns W shape [D_victim, D_attack].
    """
    X = F.normalize(V_victim.float(), p=2, dim=1)
    Y = F.normalize(V_attack.float(), p=2, dim=1)
    D_in = X.shape[1]
    XtX = X.T @ X
    if reg_lambda and reg_lambda > 0:
        XtX = XtX + reg_lambda * torch.eye(D_in)
    XtY = X.T @ Y
    W = torch.linalg.solve(XtX, XtY)
    return W


def eval_alignment(V_aligned: torch.Tensor, V_attack: torch.Tensor) -> dict:
    """Cosine and MSE between aligned victim and the attack target."""
    a = F.normalize(V_aligned.float(), p=2, dim=1)
    b = F.normalize(V_attack.float(), p=2, dim=1)
    cosine = (a * b).sum(dim=1).mean().item()
    mse = ((a - b) ** 2).sum(dim=1).mean().item()
    return {"cosine": float(cosine), "mse": float(mse)}


# ---------------------------------------------------------------------------
# Kandinsky generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_images(V_aligned: torch.Tensor,
                    image_ids: List[str],
                    decoder, neg_image_embeds,
                    output_dir: Path,
                    height: int, width: int,
                    num_inference_steps: int,
                    device: torch.device,
                    dtype: torch.dtype) -> None:
    """One image per row of V_aligned. Saves to <output_dir>/<image_id>.png."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for i in tqdm(range(V_aligned.shape[0]), desc="kandinsky decode"):
        emb = V_aligned[i: i + 1].to(device, dtype)
        # Negative embedding is reused; ensure batch dim matches.
        neg = neg_image_embeds.to(device, dtype)
        if neg.shape[0] != emb.shape[0]:
            neg = neg[: emb.shape[0]]
        out = decoder(
            image_embeds=emb,
            negative_image_embeds=neg,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
        )
        out.images[0].save(output_dir / f"{image_ids[i]}.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--victim", required=True,
                   help="Victim name (folder under --victim_embeds_dir / its parent).")
    p.add_argument("--victim_embeds_dir", required=True,
                   help="Path to the victim's embedding folder (e.g. "
                        "data/coco2014captions/embeds/victim_embeddings/cohere)")
    p.add_argument("--attack_embeds_dir", required=True,
                   help="Path to Kandinsky attack embedding root produced by "
                        "extract_kandinsky_attack_embeds.py.")
    p.add_argument("--eval_split", default="val", choices=["val", "test"])
    p.add_argument("--N_list", nargs="+", type=int, default=[1, 10, 100, 1000, 10000],
                   help="Few-shot sample sizes to sweep.")
    p.add_argument("--num_images", type=int, default=500,
                   help="Cap on number of images to generate per (victim, N).")
    p.add_argument("--reg_lambda", type=float, default=1e-3,
                   help="Ridge regularization for W fit (None to disable).")
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--negative_prompt", default="4k image",
                   help="Text fed to prior to produce the negative-image embedding "
                        "Kandinsky's decoder uses for classifier-free guidance.")
    p.add_argument("--output_dir", required=True,
                   help="Root output. Per-cell results go to "
                        "<output_dir>/victim-<v>/N<n>/")
    p.add_argument("--decoder_model", default="kandinsky-community/kandinsky-2-2-decoder")
    p.add_argument("--prior_model", default="kandinsky-community/kandinsky-2-2-prior")
    p.add_argument("--dtype", default="float16",
                   choices=["float16", "float32", "bfloat16"])
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = {"float16": torch.float16, "float32": torch.float32,
             "bfloat16": torch.bfloat16}[args.dtype]

    victim_root = Path(args.victim_embeds_dir)
    attack_root = Path(args.attack_embeds_dir)

    # ---- Load all the embeddings up front ---------------------------------
    V_victim_train, victim_train_ids = load_split(victim_root, "train")
    V_attack_train, attack_train_ids = load_split(attack_root, "train")
    V_victim_eval, victim_eval_ids = load_split(victim_root, args.eval_split)
    V_attack_eval, attack_eval_ids = load_split(attack_root, args.eval_split)

    # Sanity: the train-side caches must agree positionally up to the smaller length.
    common_len = min(len(victim_train_ids), len(attack_train_ids))
    if victim_train_ids[:common_len] != attack_train_ids[:common_len]:
        raise ValueError(
            "Train IDs differ between victim and attack caches. "
            "Re-run extract_kandinsky_attack_embeds.py with --canonical_ids_dir "
            "pointed at the victim embed folder."
        )
    if victim_eval_ids != attack_eval_ids:
        raise ValueError(
            f"{args.eval_split} IDs differ between victim and attack caches. "
            "Re-run the extractor with matching --canonical_ids_dir."
        )
    print(f"victim train {tuple(V_victim_train.shape)}, "
          f"attack train {tuple(V_attack_train.shape)}, "
          f"{args.eval_split} {tuple(V_victim_eval.shape)} / {tuple(V_attack_eval.shape)}")

    # ---- Load Kandinsky decoder + a fixed negative embedding --------------
    print(f"Loading decoder {args.decoder_model} on {device} (dtype={args.dtype})...")
    from diffusers import KandinskyV22Pipeline, KandinskyV22PriorPipeline
    decoder = KandinskyV22Pipeline.from_pretrained(
        args.decoder_model, torch_dtype=dtype
    ).to(device)
    decoder.set_progress_bar_config(disable=True)

    print(f"Loading prior {args.prior_model} (for negative embedding only)...")
    pipe_prior = KandinskyV22PriorPipeline.from_pretrained(
        args.prior_model, torch_dtype=dtype
    ).to(device)
    pipe_prior.set_progress_bar_config(disable=True)
    with torch.no_grad():
        _, neg_image_embeds = pipe_prior(args.negative_prompt).to_tuple()
    # We only needed the prior for the negative embedding; free it.
    del pipe_prior
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    num_to_gen = min(args.num_images, V_victim_eval.shape[0])

    # ---- Sweep over N -----------------------------------------------------
    for N in args.N_list:
        cell_dir = Path(args.output_dir) / f"victim-{args.victim}" / f"N{N}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        images_dir = cell_dir / "images"

        N_actual = min(N, V_victim_train.shape[0], V_attack_train.shape[0])
        print(f"\n=== victim={args.victim} N={N_actual} -> {cell_dir} ===")

        Xtr = V_victim_train[:N_actual]
        Ytr = V_attack_train[:N_actual]

        # Fit W and report alignment quality.
        W = fit_W(Xtr, Ytr, reg_lambda=args.reg_lambda)
        train_aligned = F.normalize(Xtr.float() @ W, p=2, dim=1)
        train_metrics = eval_alignment(train_aligned, Ytr)
        eval_aligned = F.normalize(V_victim_eval.float() @ W, p=2, dim=1)
        eval_metrics = eval_alignment(eval_aligned, V_attack_eval)
        print(f"  train cos={train_metrics['cosine']:.4f}  mse={train_metrics['mse']:.4f}")
        print(f"  {args.eval_split:5s} cos={eval_metrics['cosine']:.4f}  mse={eval_metrics['mse']:.4f}")

        # Persist W + metrics.
        torch.save({
            "W": W,
            "reg_lambda": args.reg_lambda,
            "N": N_actual,
            "victim": args.victim,
            "D_victim": int(W.shape[0]),
            "D_attack": int(W.shape[1]),
        }, cell_dir / "W.pt")
        with open(cell_dir / "alignment_metrics.json", "w") as f:
            json.dump({
                "victim": args.victim,
                "N": N_actual,
                "reg_lambda": args.reg_lambda,
                "train": train_metrics,
                args.eval_split: eval_metrics,
            }, f, indent=2)

        # Generate images from eval V_aligned.
        V_eval_for_gen = eval_aligned[:num_to_gen]
        ids_for_gen = victim_eval_ids[:num_to_gen]
        with open(cell_dir / "generation_metadata.json", "w") as f:
            json.dump({
                "victim": args.victim,
                "N": N_actual,
                "eval_split": args.eval_split,
                "num_images": int(num_to_gen),
                "height": args.height,
                "width": args.width,
                "num_inference_steps": args.num_inference_steps,
                "decoder_model": args.decoder_model,
                "image_ids": ids_for_gen,
            }, f, indent=2)

        generate_images(
            V_eval_for_gen, ids_for_gen,
            decoder=decoder, neg_image_embeds=neg_image_embeds,
            output_dir=images_dir,
            height=args.height, width=args.width,
            num_inference_steps=args.num_inference_steps,
            device=device, dtype=dtype,
        )
        print(f"  wrote {num_to_gen} images to {images_dir}")

    print("\nDone.")


if __name__ == "__main__":
    main()
