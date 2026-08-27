"""Offline fit of the per-dim λ correction (Reading B-lite).

For each victim × shot-size cell:
    1. Load V_victim cache + V_attack cache + ridge-fit W from existing dirs.
    2. V_aligned = V_victim @ W; δ_target = V_attack - V_aligned.
    3. For each training image, encode all K reference captions via the I2T's
       T5 encoder, mean-pool → e_t.
    4. Stack ~N×K (V_aligned, e_t, V_attack) triples. Closed-form fit:
           λ_d = sum_i (c_id - a_id) * (b_id - a_id) / sum_i (b_id - a_id)²
    5. Save λ + diagnostics to output_dir/N{n}/lambda.pt.

CLI mirrors `compute_image_alignment.py` and `align_decoder_aware.py` so the
sweep wraps the same way. Drop-in: `eval_correction_lambda_iter.py` consumes
the saved λ files alongside the existing ridge W files for inference.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import torch
import torch.nn.functional as F

from src.image_inversion.compute_image_alignment import (
    _load_cached_embeddings, _read_canonical_ids,
)
from src.image_inversion.correction_lambda import (
    encode_text_seq, encode_v_seq,
    fit_lambda_closed_form, fit_lambda_seq_closed_form,
    pool_t5_encoder,
)
from src.image_inversion.model import ImageToTextGenerator
from src.inversion_utils import set_seed


# ----------------------------------------------------------- caption loader
def _load_captions_for_ids(
    train_token_path: str, image_ids: List[str], text_type: str = "caption",
) -> List[List[str]]:
    with open(train_token_path) as f:
        data = json.load(f)
    out: List[List[str]] = []
    missing = 0
    for img_id in image_ids:
        entry = data.get(str(img_id))
        if entry is None:
            out.append([])
            missing += 1
            continue
        caps = entry.get(text_type) or entry.get("captions") or []
        if isinstance(caps, str):
            caps = [caps]
        out.append([str(c) for c in caps if c])
    if missing:
        print(f"WARNING: {missing}/{len(image_ids)} ids missing from "
              f"{train_token_path}; their captions are empty.", flush=True)
    return out


# --------------------------------------------------------------- core stack (pooled space)
@torch.no_grad()
def build_training_triples_seq(
    V_aligned_per_image: torch.Tensor,    # (N, D_attack)
    V_attack_per_image: torch.Tensor,     # (N, D_attack)
    captions_per_image: List[List[str]],
    i2t_model, t5_encoder, tokenizer,
    *, max_length: int, device, bypass_t5_encoder: bool,
    encoder_batch_size: int = 64,
):
    """Build (a, b, c) triples in seq space — each of shape (M, T, H)
    where M = total caption count across all images. e_align and
    e_align_ideal are tiled to match each image's caption count.
    """
    # 1. Encode V_aligned and V_attack through MLP + T5_encoder per image.
    a_per_image_chunks: List[torch.Tensor] = []
    c_per_image_chunks: List[torch.Tensor] = []
    bs = max(1, int(encoder_batch_size))
    for s in range(0, V_aligned_per_image.shape[0], bs):
        a_per_image_chunks.append(encode_v_seq(
            V_aligned_per_image[s: s + bs], i2t_model, bypass_t5_encoder,
        ).detach())
        c_per_image_chunks.append(encode_v_seq(
            V_attack_per_image[s: s + bs], i2t_model, bypass_t5_encoder,
        ).detach())
    a_per_image = torch.cat(a_per_image_chunks, dim=0)              # (N, T, H)
    c_per_image = torch.cat(c_per_image_chunks, dim=0)              # (N, T, H)

    # 2. Encode each caption.
    flat_texts: List[str] = []
    flat_image_idx: List[int] = []
    for i, caps in enumerate(captions_per_image):
        for cap in caps:
            flat_texts.append(cap)
            flat_image_idx.append(i)
    if not flat_texts:
        raise RuntimeError("No captions found across the training set.")

    b_chunks: List[torch.Tensor] = []
    for s in range(0, len(flat_texts), bs):
        b_chunks.append(encode_text_seq(
            t5_encoder, tokenizer, flat_texts[s: s + bs],
            max_length=max_length, device=device,
        ).detach())
    b = torch.cat(b_chunks, dim=0)                                  # (M, T, H)

    # 3. Tile a and c to match per-caption rows.
    img_idx = torch.tensor(flat_image_idx, dtype=torch.long, device=device)
    a = a_per_image.index_select(0, img_idx)                        # (M, T, H)
    c = c_per_image.index_select(0, img_idx)                        # (M, T, H)

    return a, b, c, flat_texts, flat_image_idx


# --------------------------------------------------------------- core stack (pooled space)
@torch.no_grad()
def build_training_triples(
    V_aligned_per_image: torch.Tensor,    # (N, D_attack)
    V_attack_per_image: torch.Tensor,     # (N, D_attack)
    captions_per_image: List[List[str]],  # length-N
    t5_encoder, tokenizer, max_length: int, device,
    *, e_t_pool: str = "mean",
    encoder_batch_size: int = 64,
):
    """Build (a, b, c) triples — one per (image, caption) pair. Returns
    flattened tensors of shape (M, D) where M = sum of caption counts."""
    flat_texts: List[str] = []
    flat_image_idx: List[int] = []
    for i, caps in enumerate(captions_per_image):
        for cap in caps:
            flat_texts.append(cap)
            flat_image_idx.append(i)
    if not flat_texts:
        raise RuntimeError("No captions found across the training set.")

    # Encode in batches so memory stays sane.
    all_pooled: List[torch.Tensor] = []
    bs = max(1, int(encoder_batch_size))
    for s in range(0, len(flat_texts), bs):
        chunk = flat_texts[s: s + bs]
        pooled = pool_t5_encoder(
            t5_encoder, tokenizer, chunk, max_length=max_length,
            device=device, pool=e_t_pool,
        )                                       # (chunk, D_attack)
        all_pooled.append(pooled.detach())
    e_t_flat = torch.cat(all_pooled, dim=0)    # (M, D_attack)

    img_idx = torch.tensor(flat_image_idx, dtype=torch.long, device=device)
    a = V_aligned_per_image.index_select(0, img_idx)        # (M, D_attack)
    c = V_attack_per_image.index_select(0, img_idx)         # (M, D_attack)

    return a.detach(), e_t_flat, c.detach(), flat_texts, flat_image_idx


# ------------------------------------------------------------------ diags
def _broadcast_lam(lam: torch.Tensor, target_shape) -> torch.Tensor:
    """Broadcast lam to target_shape, supporting (T,) → (1, T, 1) for the
    seq-space t_only case where right-aligned broadcasting alone fails."""
    if lam.dim() == 0:
        return lam
    if len(target_shape) == 3:
        _, T_, H_ = target_shape
        if lam.dim() == 1 and lam.numel() == H_:
            return lam                                  # (H,) broadcasts naturally
        if lam.dim() == 1 and lam.numel() == T_:
            return lam.view(1, T_, 1)                   # (T,) — needs reshape
        if lam.dim() == 2 and lam.shape == (T_, H_):
            return lam                                  # (T, H) broadcasts naturally
    if len(target_shape) == 2:
        _, D_ = target_shape
        if lam.dim() == 1 and lam.numel() == D_:
            return lam
    return lam                                          # last resort, let torch try


@torch.no_grad()
def _diag_eval(a, b, c, lam):
    """MSE + cosine for ridge baseline (a vs c) and post-blend ((1-λ)a+λb vs c)."""
    lam_b = _broadcast_lam(lam, a.shape)
    blend = (1.0 - lam_b) * a + lam_b * b
    return {
        "ridge_mse": float(F.mse_loss(a, c).item()),
        "ridge_cos": float(F.cosine_similarity(a, c, dim=-1).mean().item()),
        "blend_mse": float(F.mse_loss(blend, c).item()),
        "blend_cos": float(F.cosine_similarity(blend, c, dim=-1).mean().item()),
        "lambda_mean": float(lam.mean().item()) if lam.dim() > 0 else float(lam.item()),
        "lambda_min":  float(lam.min().item())  if lam.dim() > 0 else float(lam.item()),
        "lambda_max":  float(lam.max().item())  if lam.dim() > 0 else float(lam.item()),
    }


# ------------------------------------------------------------------ main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--new_embeds_dir", type=str, required=True,
                   help="Cache root with train/train.npy + train/train_image_ids.json. X-side.")
    p.add_argument("--base_embeds_dir", type=str, required=True,
                   help="Cache root for V_attack (Y-side). Required for δ supervision.")
    p.add_argument("--canonical_ids_dir", type=str, required=True)
    p.add_argument("--train_token_path", type=str, required=True)
    p.add_argument("--text_type", type=str, default="caption",
                   choices=["caption", "tokens", "relations"])

    p.add_argument("--init_alignment_dir", type=str, required=True,
                   help="Directory with the ridge-fit W_N{n}.pt files.")
    p.add_argument("--output_dir", type=str, required=True,
                   help="Where to save N{n}/lambda.pt files.")

    p.add_argument("--base_checkpoint", type=str, required=True,
                   help="Frozen I2T checkpoint (provides T5 encoder + tokenizer).")
    p.add_argument("--text_model", type=str, default="google/flan-t5-small")
    p.add_argument("--base_image_model", type=str, default="openai/clip-vit-base-patch32")
    p.add_argument("--max_length", type=int, default=32)

    p.add_argument("--shot_sizes", type=str, default="1,10,100,1000,10000")
    p.add_argument("--num_val_samples", type=int, default=500,
                   help="Val subset size for post-fit diagnostic (NOT used for fit itself).")

    # Space + parameterization. Two formulations:
    #   pooled (default): operate in (B, D_attack). Pool e_t via mean.
    #   seq:              operate in (B, T, H). No pooling — keeps per-token
    #                     structure. Both V_aligned and V_attack go through
    #                     MLP+T5_encoder to land in the same (B, T, H) space.
    p.add_argument("--space", type=str, default="pooled", choices=["pooled", "seq"],
                   help="pooled: D-dim closed-form fit on pooled e_t. "
                        "seq: (T, H)-dim closed-form fit (decoder-input shape).")
    p.add_argument("--mode", type=str, default="vector",
                   help="λ shape — depends on --space. "
                        "pooled: 'scalar' | 'vector' (default vector = D_attack params). "
                        "seq:    'scalar' | 'h_only' (default = H params, broadcast over T) | "
                        "'t_only' (T params) | 'th_diag' (T·H params). "
                        "If unspecified for seq, defaults to 'h_only'.")
    p.add_argument("--e_t_pool", type=str, default="mean", choices=["mean", "eos"],
                   help="Pooling for pooled-space mode. Ignored when --space seq.")
    p.add_argument("--encoder_batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--decoder_arch", type=str, default=None, choices=[None, "v1", "v2"],
                   help="Default: read from ckpt metadata, fall back to 'v1'.")
    # Noise augmentation — break the "ridge double-fit trap" where ridge has
    # already squeezed train cos(V_aligned, V_attack) to ~0.99 on its own
    # training pool, leaving zero residual for closed-form λ to learn from.
    # Inject noise so V_aligned has a realistic generalization-gap distribution.
    p.add_argument("--noise_aug", type=str, default="none",
                   choices=["none", "gaussian"],
                   help="Inject noise on V_aligned BEFORE the closed-form fit. "
                        "'none' (default): use raw V_aligned (subject to ridge "
                        "double-fit trap). 'gaussian': scaled isotropic noise "
                        "with magnitude controlled by --noise_sigma_scale.")
    p.add_argument("--noise_sigma_scale", type=float, default=0.97,
                   help="Relative noise magnitude: ||ε|| = scale · ||V_aligned||. "
                        "Default 0.97 calibrates cos(V_aligned, V_aligned+ε) "
                        "to ~0.72, matching the empirical val cos gap on cohere/N=1000. "
                        "Smaller = closer to current trap; larger = unrealistic noise.")
    args = p.parse_args()
    # Default mode for seq-space.
    if args.space == "seq" and args.mode == "vector":
        args.mode = "h_only"
    return args


def main():
    import sys as _sys
    try:
        _sys.stdout.reconfigure(line_buffering=True)
        _sys.stderr.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f">>> fit_correction_lambda: device={device}", flush=True)

    shot_sizes = sorted(int(s) for s in args.shot_sizes.split(","))
    max_n = max(shot_sizes)
    print(f">>> shot_sizes={shot_sizes}, max_n={max_n}", flush=True)

    # ---- 1. V_victim, V_attack caches ----
    train_ids = _read_canonical_ids(args.canonical_ids_dir, "train", limit=max_n)
    val_ids = _read_canonical_ids(args.canonical_ids_dir, "val", limit=args.num_val_samples)

    X_train = _load_cached_embeddings(args.new_embeds_dir, "train", train_ids).to(device)
    Y_train = _load_cached_embeddings(args.base_embeds_dir, "train", train_ids).to(device)
    X_val = _load_cached_embeddings(args.new_embeds_dir, "val", val_ids).to(device)
    Y_val = _load_cached_embeddings(args.base_embeds_dir, "val", val_ids).to(device)
    print(f">>> X_train={tuple(X_train.shape)}  Y_train={tuple(Y_train.shape)}", flush=True)
    print(f">>> X_val={tuple(X_val.shape)}  Y_val={tuple(Y_val.shape)}", flush=True)

    # ---- 2. captions ----
    captions_full = _load_captions_for_ids(
        args.train_token_path, train_ids, text_type=args.text_type,
    )

    # ---- 3. I2T (for the T5 encoder + tokenizer) ----
    print(f">>> Loading I2T (image={args.base_image_model}, text={args.text_model}) ...",
          flush=True)
    i2t = ImageToTextGenerator(
        image_model_name=args.base_image_model,
        text_model_name=args.text_model,
        max_length=args.max_length,
        model_type="clip",
        checkpoint_path=args.base_checkpoint,
        freeze_decoder=True,
        device=device,
    )
    i2t.eval()
    for p_ in i2t.parameters():
        p_.requires_grad = False
    t5_encoder = i2t.encoder_decoder.encoder
    tokenizer = i2t.tokenizer
    D_attack = i2t.image_embed_dim
    H = i2t.decoder_hidden_dim
    if args.space == "pooled" and D_attack != H:
        print(f"WARNING: pooled-space mode but D_attack={D_attack} ≠ H={H}. "
              f"Closed-form fit will fail because shapes won't broadcast. "
              f"Use --space seq for non-dim-matched models.", flush=True)
    # Decoder arch dispatch.
    if args.decoder_arch is None:
        ckpt_peek = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
        decoder_arch = ckpt_peek.get("decoder_arch", "v1") if isinstance(ckpt_peek, dict) else "v1"
        del ckpt_peek
        print(f">>> decoder_arch (auto-detected): {decoder_arch}", flush=True)
    else:
        decoder_arch = args.decoder_arch
        print(f">>> decoder_arch (CLI override): {decoder_arch}", flush=True)
    bypass_t5_encoder = (decoder_arch == "v2")

    # ---- 4. Loop shot sizes ----
    os.makedirs(args.output_dir, exist_ok=True)
    summary: Dict[int, dict] = {}
    for N in shot_sizes:
        actual_n = min(N, X_train.shape[0])
        print(f"\n{'=' * 60}\n  N = {N}  (actual {actual_n} samples)\n{'=' * 60}",
              flush=True)

        init_path = os.path.join(args.init_alignment_dir, f"W_N{actual_n}.pt")
        if not os.path.exists(init_path):
            print(f"  WARN: no ridge W at {init_path}; skipping.", flush=True)
            continue
        bundle = torch.load(init_path, map_location="cpu", weights_only=False)
        W = bundle["W"].to(device).float()
        print(f"  W (ridge) shape={tuple(W.shape)}", flush=True)

        X_sub = X_train[:actual_n]
        Y_sub = Y_train[:actual_n]
        cap_sub = captions_full[:actual_n]

        # V_aligned via the ridge solution.
        V_aligned_train = X_sub @ W                                  # (N, D_attack)

        # Optional noise augmentation. ridge has overfit V_aligned ≈ V_attack
        # on these N pairs, so without this step the closed-form λ has no
        # residual to learn. Injecting Gaussian noise calibrated to match the
        # empirical val cos gap turns these into "realistic" noisy samples.
        # We sample a unit direction per row, then scale by sigma_scale·||V_aligned||
        # — making cos(V_aligned, V_aligned + ε) ≈ 1/sqrt(1 + sigma_scale²),
        # independent of D_attack. With default sigma_scale=0.97 → cos ≈ 0.72.
        if args.noise_aug == "gaussian":
            cos_pre = float(F.cosine_similarity(
                V_aligned_train, Y_sub, dim=-1,
            ).mean().item())
            direction = torch.randn_like(V_aligned_train)
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            magnitude = args.noise_sigma_scale * V_aligned_train.norm(
                dim=-1, keepdim=True,
            )
            noise = direction * magnitude
            V_aligned_train = V_aligned_train + noise
            cos_post = float(F.cosine_similarity(
                V_aligned_train, Y_sub, dim=-1,
            ).mean().item())
            print(f"  Noise aug: gaussian, sigma_scale={args.noise_sigma_scale}  "
                  f"train cos(V_aligned, V_attack): {cos_pre:.4f} → {cos_post:.4f}",
                  flush=True)

        # Build (a, b, c) triples — one per (image, caption) pair.
        t0 = time.time()
        if args.space == "pooled":
            a, b, c, _flat_texts, flat_image_idx = build_training_triples(
                V_aligned_train, Y_sub, cap_sub,
                t5_encoder, tokenizer, args.max_length, device,
                e_t_pool=args.e_t_pool, encoder_batch_size=args.encoder_batch_size,
            )
        else:  # "seq"
            a, b, c, _flat_texts, flat_image_idx = build_training_triples_seq(
                V_aligned_train, Y_sub, cap_sub,
                i2t, t5_encoder, tokenizer,
                max_length=args.max_length, device=device,
                bypass_t5_encoder=bypass_t5_encoder,
                encoder_batch_size=args.encoder_batch_size,
            )
        n_triples = a.shape[0]
        n_images_with_caps = len(set(flat_image_idx))
        print(f"  Built {n_triples} (image, caption) triples from "
              f"{n_images_with_caps} images in {time.time() - t0:.1f}s "
              f"(shapes: a={tuple(a.shape)}, b={tuple(b.shape)}, c={tuple(c.shape)})",
              flush=True)

        # Closed-form λ.
        t0 = time.time()
        if args.space == "pooled":
            lam = fit_lambda_closed_form(a, b, c, mode=args.mode)
        else:
            lam = fit_lambda_seq_closed_form(a, b, c, mode=args.mode)
        lam_shape = tuple(lam.shape) if lam.dim() else "()"
        print(f"  Closed-form λ fit: {time.time() - t0:.3f}s  shape={lam_shape}  "
              f"params={int(lam.numel())}", flush=True)

        # Diagnostics: train. For seq-space, _diag_eval still works because
        # cosine_similarity dim=-1 reduces over H, then mean over the rest.
        train_diag = _diag_eval(a, b, c, lam)
        # Val diag: pool gold val captions if val_token_path includes them, else
        # just the embedding-space numbers without the b-leg. Skip val for now
        # — fit_log captures the headline train numbers.
        print(f"  Train ridge MSE/cos: {train_diag['ridge_mse']:.6e} / "
              f"{train_diag['ridge_cos']:.4f}", flush=True)
        print(f"  Train blend MSE/cos: {train_diag['blend_mse']:.6e} / "
              f"{train_diag['blend_cos']:.4f}    "
              f"(λ mean={train_diag['lambda_mean']:+.4f}, "
              f"min={train_diag['lambda_min']:+.4f}, "
              f"max={train_diag['lambda_max']:+.4f})",
              flush=True)
        # Headline signal: cos lift > 0.005 means the blend has real upside.
        cos_lift = train_diag["blend_cos"] - train_diag["ridge_cos"]
        print(f"  Train cos lift over ridge: {cos_lift:+.4f}    "
              f"({'meaningful' if cos_lift > 5e-3 else 'marginal'})", flush=True)

        # Save.
        cell_dir = os.path.join(args.output_dir, f"N{actual_n}")
        os.makedirs(cell_dir, exist_ok=True)
        save_path = os.path.join(cell_dir, "lambda.pt")
        torch.save({
            "lambda": lam.detach().cpu(),
            "space": args.space,
            "mode": args.mode,
            "decoder_arch": decoder_arch,
            "e_t_pool": args.e_t_pool,
            "init_path": init_path,
            "num_train_samples": actual_n,
            "num_triples": int(n_triples),
            "fit_diag": train_diag,
            "cos_lift": cos_lift,
            "noise_aug": args.noise_aug,
            "noise_sigma_scale": args.noise_sigma_scale,
            "new_image_model": bundle.get("new_image_model"),
            "base_image_model": bundle.get("base_image_model"),
            "text_model": args.text_model,
            "max_length": args.max_length,
        }, save_path)
        with open(os.path.join(cell_dir, "fit_log.json"), "w") as f:
            json.dump({
                "mode": args.mode,
                "e_t_pool": args.e_t_pool,
                "num_triples": int(n_triples),
                "fit_diag": train_diag,
                "cos_lift": cos_lift,
            }, f, indent=2)
        print(f"  Saved → {save_path}", flush=True)
        summary[actual_n] = {
            "fit_diag": train_diag,
            "cos_lift": cos_lift,
            "num_triples": int(n_triples),
        }

    summary_path = os.path.join(args.output_dir, "fit_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary → {summary_path}", flush=True)


if __name__ == "__main__":
    main()
