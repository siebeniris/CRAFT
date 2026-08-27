"""
EM-style refinement of the Approach-1 alignment matrix W.

The default fit (`compute_alignment.py`) solves the regularized normal
equation on N real (CLIP-image, T5-text-pooled) pairs:

    W = argmin_W ||XW - Y||^2 + lambda ||W||^2

With small N this W is weak. This script bootstraps it via EM on the
unlabeled validation pool:

    Loop e = 1..n_em_iters:
        E-step: inverter.set_alignment(W_{e-1}); decode each unlabeled x_t,
                T5-encode the decoded caption -> y_t (pseudo-target),
                CLIP-score the caption -> confidence c_t.
        Filter:  keep only the top-K fraction of pseudo pairs by c_t
                 (defends against the Matthew effect — high-confidence
                 examples are exactly the ones we *least* need W for, so
                 we trim the long tail rather than weighting it).
        M-step: re-solve the weighted normal equation:
                    A = X_real^T X_real + sum_t w_t x_t x_t^T + lambda I
                    B = X_real^T Y_real + sum_t w_t x_t y_t^T
                    W_e = solve(A, B)
        Sanity check: compute val_loss on the *real* held-out pairs.
                      If it goes UP vs the previous iter, roll back W_e
                      and stop (fixed-point optimizing the wrong objective).

For each shot size in --shot_sizes, the script loads the matching
``W_N{n}.pt`` from --init_alignment_dir as W_0 and writes the refined
matrix to ``W_em_N{n}.pt`` under --output_dir.

A1 only — A2's image-to-image alignment has no clean text re-encode loop.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.image_inversion.aligned_eval import AlignedDecoderInverter
from src.image_inversion.dataset import ImageTextDataset, collate_fn
from src.inversion_utils import mean_pool, seeded_dataloader_kwargs, set_seed


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="EM refinement of the A1 alignment matrix.")
    # Models
    p.add_argument("--image_model", type=str, default="openai/clip-vit-base-patch32")
    p.add_argument("--text_model", type=str, default="google/flan-t5-small")
    p.add_argument("--decoder_checkpoint", type=str, required=True)
    p.add_argument("--max_length", type=int, default=32)

    # Data
    p.add_argument("--dataset", type=str, default="data/coco2014captions")
    p.add_argument("--train_token_path", type=str, default=None)
    p.add_argument("--val_token_path", type=str, default=None)
    p.add_argument("--image_dir", type=str, default=None)
    p.add_argument("--text_type", type=str, default="caption",
                   choices=["caption", "tokens", "relations"])

    # EM control
    p.add_argument("--shot_sizes", type=str, default="1,10,100,1000",
                   help="Comma-separated N values; one EM run per N.")
    p.add_argument("--init_alignment_dir", type=str, required=True,
                   help="Directory holding W_N<n>.pt files used as W_0.")
    p.add_argument("--num_unlabeled", type=int, default=2000,
                   help="Max unlabeled images per E-step.")
    p.add_argument("--num_real_holdout", type=int, default=500,
                   help="Real (image, caption) pairs used as the held-out "
                        "sanity-check set.")
    p.add_argument("--n_em_iters", type=int, default=3)
    p.add_argument("--top_k_frac", type=float, default=0.5,
                   help="Keep only the top-frac pseudo pairs by CLIP score "
                        "(0..1]. Defends against confidence collapse.")
    p.add_argument("--lambda_reg", type=float, default=1e-2)
    p.add_argument("--em_pseudo_weight", type=float, default=1.0,
                   help="Scalar weight applied to *every kept* pseudo pair "
                        "(real pairs always weight 1.0).")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_beams", type=int, default=5)
    p.add_argument("--decoding_pipeline", type=str, default="beam",
                   choices=["beam", "t5_rerank", "clip_rerank", "hybrid_rerank", "ad_beam"],
                   help="Pipeline to use during the E-step decode.")

    # Output
    p.add_argument("--output_dir", type=str, required=True,
                   help="Where to write W_em_N<n>.pt and em_summary.json.")

    args = p.parse_args()
    if args.train_token_path is None:
        args.train_token_path = f"{args.dataset}/train_dict.json"
    if args.val_token_path is None:
        args.val_token_path = f"{args.dataset}/val_dict.json"
    if args.image_dir is None:
        args.image_dir = f"{args.dataset}/images"
    return args


# ----------------------------------------------------------------------
# Embedding extractors
# ----------------------------------------------------------------------

@torch.no_grad()
def _t5_pool_text(inverter: AlignedDecoderInverter, texts: List[str], max_length: int) -> torch.Tensor:
    enc = inverter.tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    ).to(inverter.device)
    out = inverter.decoder_model.encoder_decoder.encoder(
        **enc, return_dict=True,
    )
    pooled = mean_pool(out.last_hidden_state, enc.attention_mask)
    return F.normalize(pooled, p=2, dim=-1)


@torch.no_grad()
def extract_real_pairs(inverter: AlignedDecoderInverter, loader, n: int, max_length: int):
    """Pull n (CLIP-image, T5-text-pooled) pairs from a dataloader."""
    Xs, Ys, refs = [], [], []
    for batch in tqdm(loader, desc=f"real pairs (<={n})"):
        if sum(x.shape[0] for x in Xs) >= n:
            break
        pixel_values = inverter.clip_vit_processor(
            images=batch["images"], return_tensors="pt"
        ).pixel_values.to(inverter.device)
        Xs.append(inverter.get_image_embeddings(pixel_values).cpu())
        Ys.append(_t5_pool_text(inverter, batch["texts"], max_length).cpu())
        refs.extend(batch["texts"])
    X = torch.cat(Xs)[:n]
    Y = torch.cat(Ys)[:n]
    return X, Y, refs[:n]


@torch.no_grad()
def extract_unlabeled_X(inverter: AlignedDecoderInverter, loader, n: int):
    """Pull n unlabeled CLIP-image embeddings (we discard captions)."""
    Xs, batches = [], []
    for batch in tqdm(loader, desc=f"unlabeled X (<={n})"):
        if sum(x.shape[0] for x in Xs) >= n:
            break
        pixel_values = inverter.clip_vit_processor(
            images=batch["images"], return_tensors="pt"
        ).pixel_values.to(inverter.device)
        Xs.append(inverter.get_image_embeddings(pixel_values).cpu())
        batches.append(pixel_values.cpu())
    X = torch.cat(Xs)[:n]
    return X, batches  # batches kept for E-step decoding


# ----------------------------------------------------------------------
# E-step / M-step
# ----------------------------------------------------------------------

@torch.no_grad()
def e_step(
    inverter: AlignedDecoderInverter,
    pixel_value_chunks: List[torch.Tensor],
    decoding_pipeline: str,
    num_beams: int,
    max_length: int,
) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
    """Decode pseudo-captions for unlabeled images and return
    (captions, T5-pooled targets, CLIP-image embeds, CLIP confidence)."""
    captions: List[str] = []
    Ys: List[torch.Tensor] = []
    Cs: List[torch.Tensor] = []
    Xs: List[torch.Tensor] = []
    for pv_cpu in tqdm(pixel_value_chunks, desc="E-step decode"):
        pv = pv_cpu.to(inverter.device)
        seqs = inverter.generate(
            pv, pipeline=decoding_pipeline, num_beams=num_beams,
        )
        texts = inverter.tokenizer.batch_decode(seqs, skip_special_tokens=True)
        captions.extend(t.strip() for t in texts)
        Ys.append(_t5_pool_text(inverter, texts, max_length).cpu())
        # CLIP score per example
        clip_image = inverter.get_image_embeddings(pv)
        c = torch.stack([
            inverter._clip_score_texts([texts[i]], clip_image[i]).squeeze(0)
            for i in range(len(texts))
        ])
        Cs.append(c.cpu())
        Xs.append(clip_image.cpu())
    return captions, torch.cat(Ys), torch.cat(Xs), torch.cat(Cs)


def m_step_solve(
    X_real: torch.Tensor, Y_real: torch.Tensor,
    X_pseudo: torch.Tensor, Y_pseudo: torch.Tensor, w_pseudo: torch.Tensor,
    lambda_reg: float,
) -> torch.Tensor:
    """Closed-form weighted ridge regression. Returns W of shape (D_x, D_y)."""
    Dx = X_real.shape[1]
    
    # Combine real (weight=1) and pseudo (weight=w_pseudo) pairs
    X_all = torch.cat([X_real, X_pseudo], dim=0)
    Y_all = torch.cat([Y_real, Y_pseudo], dim=0)
    d = torch.cat([
        torch.ones(X_real.shape[0], dtype=X_real.dtype, device=X_real.device),
        w_pseudo.to(dtype=X_pseudo.dtype, device=X_pseudo.device)
    ], dim=0)
    
    # XtD logic mirroring m_step_ne
    XtD = X_all.T * d.unsqueeze(0)
    lhs = XtD @ X_all
    rhs = XtD @ Y_all
    
    if lambda_reg:
        ridge = lambda_reg * torch.eye(Dx, dtype=lhs.dtype, device=lhs.device)
        W = torch.linalg.solve(lhs + ridge, rhs)
    else:
        # Unregularized + weighted normal equation. lhs may be singular
        # (rank ≤ N_real + N_pseudo); fall back to pinv only here.
        W = torch.linalg.pinv(lhs) @ rhs
    return W


def val_loss_on_real(W: torch.Tensor, X: torch.Tensor, Y: torch.Tensor) -> float:
    """Mean squared distance between W·X and Y on the held-out real set."""
    pred = X @ W
    return float(((pred - Y) ** 2).sum(dim=-1).mean())


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    args = parse_args()
    set_seed(42)
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading inverter (image={args.image_model}, decoder={args.decoder_checkpoint})")
    inverter = AlignedDecoderInverter(
        image_model_name=args.image_model,
        text_model_name=args.text_model,
        # Use any W_N file as the initial alignment; we'll swap per-N below.
        alignment_path=os.path.join(
            args.init_alignment_dir,
            sorted(f for f in os.listdir(args.init_alignment_dir)
                   if f.startswith("W_N") and f.endswith(".pt"))[0],
        ),
        decoder_checkpoint_path=args.decoder_checkpoint,
        max_length=args.max_length,
    )
    inverter.eval()

    train_ds = ImageTextDataset(
        token_data_path=args.train_token_path, image_dir=args.image_dir,
        text_type=args.text_type, split="train",
    )
    val_ds = ImageTextDataset(
        token_data_path=args.val_token_path, image_dir=args.image_dir,
        text_type=args.text_type, split="val",
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=4, collate_fn=collate_fn,
                              **seeded_dataloader_kwargs(42))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, collate_fn=collate_fn,
                            **seeded_dataloader_kwargs(42))

    # ---- Pre-extract embeddings (shared across N) ------------------------
    holdout_X, holdout_Y, _ = extract_real_pairs(
        inverter, val_loader, args.num_real_holdout, args.max_length,
    )
    unl_X, unl_pv = extract_unlabeled_X(inverter, val_loader, args.num_unlabeled)
    print(f"Real holdout: {holdout_X.shape}, unlabeled: {unl_X.shape}")

    summary: Dict[str, Dict] = {}
    for n_str in args.shot_sizes.split(","):
        n = int(n_str.strip())
        w_init = os.path.join(args.init_alignment_dir, f"W_N{n}.pt")
        if not os.path.isfile(w_init):
            print(f"[skip N={n}] no init at {w_init}")
            continue

        # Real (X_real, Y_real) for this N — first N from train.
        real_X, real_Y, _ = extract_real_pairs(
            inverter, train_loader, n, args.max_length,
        )

        inverter.set_alignment(w_init)
        # W_0 already lives in self.alignment; expose as a tensor for the solve.
        W_e = inverter.alignment.weight.detach().cpu().T.clone()  # (D_x, D_y)
        prev_val = val_loss_on_real(W_e, holdout_X, holdout_Y)
        history = [{"iter": 0, "val_loss": prev_val, "n_pseudo_kept": 0}]

        for it in range(1, args.n_em_iters + 1):
            inverter.alignment.weight.copy_(W_e.T.to(inverter.device))
            _, ps_Y, ps_X, ps_C = e_step(
                inverter=inverter, pixel_value_chunks=unl_pv,
                decoding_pipeline=args.decoding_pipeline,
                num_beams=args.num_beams, max_length=args.max_length,
            )
            # Top-k filtering by CLIP score (descending).
            keep = max(1, int(round(args.top_k_frac * ps_C.shape[0])))
            order = torch.argsort(ps_C, descending=True)[:keep]
            X_kept = ps_X[order]
            Y_kept = ps_Y[order]
            w_kept = torch.full((keep,), float(args.em_pseudo_weight))

            W_new = m_step_solve(
                real_X, real_Y, X_kept, Y_kept, w_kept, args.lambda_reg,
            )
            new_val = val_loss_on_real(W_new, holdout_X, holdout_Y)
            history.append({
                "iter": it, "val_loss": new_val, "n_pseudo_kept": int(keep),
                "pseudo_score_mean": float(ps_C[order].mean()),
            })
            if new_val > prev_val:
                print(f"[N={n} iter {it}] val_loss {prev_val:.4f} -> {new_val:.4f} "
                      "(rolling back, stopping EM)")
                break
            print(f"[N={n} iter {it}] val_loss {prev_val:.4f} -> {new_val:.4f}")
            W_e = W_new
            prev_val = new_val

        out_path = os.path.join(args.output_dir, f"W_em_N{n}.pt")
        torch.save(
            {
                "W": W_e,
                "init_W_path": w_init,
                "lambda_reg": args.lambda_reg,
                "n_real": int(n),
                "n_unlabeled": int(unl_X.shape[0]),
                "history": history,
            },
            out_path,
        )
        summary[f"N{n}"] = {"out_path": out_path, "history": history}
        print(f"[N={n}] saved {out_path}")

    with open(os.path.join(args.output_dir, "em_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
