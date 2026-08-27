"""Decoder-aware fine-tune of the linear alignment W (Approach 2).

The default `compute_image_alignment.py` solves the closed-form ridge problem
`min_W ||V_victim @ W - V_attack||² + λ||W||²` — W is purely embedding-space
and never sees the decoder. This module starts from that ridge-fit W and
fine-tunes it with **decoder cross-entropy loss**, so the alignment is nudged
toward W's that actually drive good captions, not just embeddings that match
V_attack in vector-space.

Pipeline per training step:

    V_aligned = V_victim @ W                          # (B, D_attack), W learnable
    mlp_out   = i2t.embedding_transform(V_aligned)    # frozen MLP
    mlp_out   = mlp_out.reshape(B, T, H)
    # v1 ckpt:
    out = i2t.encoder_decoder(inputs_embeds=mlp_out,    attention_mask=ones, labels=cap_ids)
    # v2 ckpt:
    out = i2t.encoder_decoder(encoder_outputs=BaseModelOutput(mlp_out),
                              attention_mask=ones, labels=cap_ids)
    loss = out.loss + ridge_anchor_weight * ||W - W_init||²
    loss.backward()                                   # grad flows to W only

The I2T (MLP, T5 encoder, T5 decoder) is frozen throughout — only W updates.
Optional `--ridge_anchor_weight λ_anchor > 0` adds an L2 pull toward `W_init`
to regularize against decoder-loss overfitting on small N.

W shape convention matches `compute_image_alignment.py`: stored as
`(D_victim, D_attack)`, applied as `V_aligned = V_victim @ W`. The eval-side
`set_alignment` transposes once at load time. Output files have the same
schema as the ridge-fit `W_N{n}.pt`, so they're drop-in for the existing
eval scripts (just point `--alignment_paths` at the new dir).

CLI mirrors `compute_image_alignment.py`'s few-shot loop: pass
`--shot_sizes 1,10,100,1000,10000` and the script loads the matching
`W_N{n}.pt` from `--init_alignment_dir` as the starting point for each N.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput

from src.image_inversion.compute_image_alignment import (
    _load_cached_embeddings,
    _read_canonical_ids,
)
from src.image_inversion.model import ImageToTextGenerator
from src.inversion_utils import set_seed


# ---------------------------------------------------------------- core fit
def fit_W_decoder_aware(
    V_victim: torch.Tensor,           # (N, D_victim) float32, on device
    captions: List[List[str]],        # length-N list of caption-lists
    i2t_model: torch.nn.Module,       # frozen ImageToTextGenerator
    W_init: torch.Tensor,             # (D_victim, D_attack) float32
    *,
    V_attack: Optional[torch.Tensor] = None,  # (N, D_attack) float32, on device
    num_epochs: int = 10,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    ridge_anchor_weight: float = 0.0,
    ce_weight: float = 1.0,
    mse_weight: float = 0.0,
    self_consistency_weight: float = 0.0,
    sc_blend_lambda: float = 1.0,     # λ in target_{k+1} = (1-λ)·anchor + λ·e_t_k
    sc_inner_iterations: int = 1,     # M: how many decode-blend cycles per step
    sc_early_stop_text_match: bool = True,         # break on text fixed point
    sc_early_stop_on_drift: bool = True,           # break when target moves away from e_align_ideal
    sc_num_beams: int = 1,            # decode for self-consistency (1 = greedy)
    batch_size: int = 32,
    decoder_arch: str = "v1",
    max_caption_length: int = 32,
    seed: int = 42,
    noise_aug: str = "none",          # "none" | "gaussian"
    noise_sigma_scale: float = 0.0,   # only used when noise_aug=="gaussian"
    verbose: bool = True,
) -> Tuple[torch.Tensor, List[dict]]:
    """Decoder-aware fine-tune of the linear alignment W.

    `i2t_model` must already be on the same device as `V_victim` and `W_init`,
    with all parameters set to `requires_grad=False`.

    Returns the refined W of shape `(D_victim, D_attack)` on the same device
    and dtype as `W_init`.
    """
    device = V_victim.device
    dtype = V_victim.dtype
    N, D_victim = V_victim.shape
    D_attack = W_init.shape[1]
    if W_init.shape != (D_victim, D_attack):
        raise ValueError(
            f"W_init shape {tuple(W_init.shape)} != ({D_victim}, {D_attack})"
        )
    if len(captions) != N:
        raise ValueError(f"len(captions)={len(captions)} != N={N}")

    # The I2T's MLP expects the attack-side embedding dim. Validate.
    if D_attack != i2t_model.image_embed_dim:
        raise ValueError(
            f"W_init's D_attack={D_attack} doesn't match i2t.image_embed_dim="
            f"{i2t_model.image_embed_dim}; can't feed V_aligned through MLP."
        )

    arch = (decoder_arch or "v1").lower()
    bypass_t5_encoder = (arch == "v2")
    T = i2t_model.num_repeat_tokens
    H = i2t_model.decoder_hidden_dim
    tokenizer = i2t_model.tokenizer

    # Cache the ridge anchor as a constant tensor (don't accidentally update).
    W_init = W_init.detach().to(device=device, dtype=dtype)

    # The trainable W. Start from W_init.
    W = torch.nn.Parameter(W_init.clone())

    optimizer = torch.optim.AdamW(
        [W], lr=lr, weight_decay=weight_decay,
    )

    # Pre-tokenize one caption per image. (Caption sampling: we just take the
    # first caption per image to keep training deterministic; for richer
    # supervision, the caller can pre-shuffle the inner caption lists or
    # call this function multiple epochs with different selections.)
    rng = np.random.RandomState(seed)

    def _sample_caption(i: int, epoch: int) -> str:
        caps = captions[i]
        if not caps:
            return ""
        # Cycle through captions across epochs so every caption gets seen.
        return caps[(epoch + i) % len(caps)]

    def _make_labels(texts: List[str]) -> torch.Tensor:
        toks = tokenizer(
            texts,
            padding="max_length", truncation=True,
            max_length=max_caption_length,
            return_tensors="pt",
        ).to(device)
        labels = toks["input_ids"].clone()
        labels[labels == tokenizer.pad_token_id] = -100
        return labels

    # Effective batch size (don't request more than we have).
    bs = min(int(batch_size), N) if batch_size > 0 else N

    use_mse = mse_weight > 0 and V_attack is not None
    use_sc = self_consistency_weight > 0
    if mse_weight > 0 and V_attack is None:
        if verbose:
            print("  WARN: mse_weight>0 but V_attack=None — disabling MSE term.",
                  flush=True)
    if V_attack is not None:
        V_attack = V_attack.to(device=device, dtype=dtype).detach()

    # Noise-aug regularization: break the ridge double-fit trap by perturbing
    # V_aligned per batch so the SGD sees a residual to learn from. Without
    # this, ridge's train cos ≈ 0.99 leaves zero gradient signal for the
    # decoder-aware CE to lock onto.
    noise_aug = (noise_aug or "none").lower()
    if noise_aug not in {"none", "gaussian"}:
        raise ValueError(f"noise_aug must be 'none' or 'gaussian', got {noise_aug!r}")
    use_noise = noise_aug == "gaussian"
    if use_noise and verbose:
        # cos(v, v+ε)≈1/sqrt(1+scale²)  (scale=0.97→0.72, 0.5→0.89, 0.2→0.98).
        approx_cos = 1.0 / float(np.sqrt(1.0 + noise_sigma_scale ** 2))
        print(
            f"  Noise aug: gaussian, sigma_scale={noise_sigma_scale}  "
            f"(expected per-batch cos(V_aligned, V_aligned+ε) ≈ {approx_cos:.4f})",
            flush=True,
        )

    # Diagnostic: decode a few example V_aligned at the end of every epoch
    # so the log shows the captions evolving as W moves. Picks the first
    # `n_diag` indices (deterministic) and uses greedy decoding for speed.
    n_diag = min(3, N)

    def _log_decode_examples(W_curr: torch.Tensor) -> List[dict]:
        i2t_model.eval()
        with torch.no_grad():
            V_b = V_victim[:n_diag]
            V_aligned_diag = V_b @ W_curr
            mlp_diag = i2t_model.embedding_transform(V_aligned_diag).reshape(n_diag, T, H)
            attn_diag = torch.ones(n_diag, T, device=device, dtype=torch.long)
            gen_kwargs = dict(
                attention_mask=attn_diag,
                max_length=max_caption_length,
                num_beams=1,
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            if bypass_t5_encoder:
                gen_kwargs["encoder_outputs"] = BaseModelOutput(last_hidden_state=mlp_diag)
            else:
                gen_kwargs["inputs_embeds"] = mlp_diag
            out_ids = i2t_model.encoder_decoder.generate(**gen_kwargs)
            decoded = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        rows = []
        for i in range(n_diag):
            gold = captions[i][0] if captions[i] else ""
            rows.append({
                "image_idx": i,
                "gold": gold,
                "decoded": decoded[i].strip(),
            })
        return rows

    history = []

    # Log the ridge-baseline decoding behavior BEFORE any training. Lets you
    # eyeball whether subsequent epochs improve, plateau, or drift away from
    # the initial captions. Compute once and reuse for both the print and
    # the saved history (avoids running the diagnostic decode twice).
    baseline_decoded = _log_decode_examples(W_init)
    if verbose:
        print("  [DA fit epoch 0 (ridge baseline)] (no training yet)", flush=True)
        for row in baseline_decoded:
            print(
                f"      [example {row['image_idx']}]\n"
                f"          decoded: {row['decoded']!r}\n"
                f"          gold:    {row['gold']!r}",
                flush=True,
            )
    history.append({
        "epoch": 0,
        "ce_loss": None, "mse_loss": None, "sc_loss": None,
        "anchor_loss": 0.0, "drift": 0.0,
        "decoded_examples": baseline_decoded,
    })

    for epoch in range(int(num_epochs)):
        perm = rng.permutation(N).tolist()

        epoch_ce = 0.0
        epoch_mse = 0.0
        epoch_sc = 0.0
        epoch_anchor = 0.0
        epoch_n_steps = 0
        # SC inner-loop termination diagnostics (only meaningful when use_sc).
        epoch_inner_iters_used: List[int] = []
        epoch_inner_stop_reasons: List[str] = []   # "text" / "drift" / "full_M"

        for b_start in range(0, N, bs):
            b_idx = perm[b_start: b_start + bs]
            V_b = V_victim[b_idx]                               # (B, D_victim)
            cap_b = [_sample_caption(i, epoch) for i in b_idx]

            # Forward.
            V_aligned = V_b @ W                                 # (B, D_attack)
            # Noise injection (training-only). Fresh per batch so the SGD sees
            # different perturbations each step — equivalent to Gaussian-input
            # regularization on V_aligned. `direction` is a unit-norm random
            # vector per row; magnitude is scale · ||V_aligned||, so the
            # expected cos(V_aligned, V_aligned+ε) is determined by
            # noise_sigma_scale alone (independent of D_attack).
            if use_noise:
                with torch.no_grad():
                    direction = torch.randn_like(V_aligned)
                    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    magnitude = noise_sigma_scale * V_aligned.detach().norm(dim=-1, keepdim=True)
                    noise = direction * magnitude
                V_aligned = V_aligned + noise
            mlp_out = i2t_model.embedding_transform(V_aligned)
            mlp_out = mlp_out.reshape(V_b.shape[0], T, H)
            attn = torch.ones(V_b.shape[0], T, device=device, dtype=torch.long)
            labels_ids = _make_labels(cap_b)

            # Decoder forward + cross-entropy on gold captions.
            if bypass_t5_encoder:
                out = i2t_model.encoder_decoder(
                    encoder_outputs=BaseModelOutput(last_hidden_state=mlp_out),
                    attention_mask=attn, labels=labels_ids,
                )
                # For v2: e_align is mlp_out itself (decoder reads it as encoder out).
                e_align = mlp_out if use_sc else None
            else:
                out = i2t_model.encoder_decoder(
                    inputs_embeds=mlp_out, attention_mask=attn, labels=labels_ids,
                )
                # For v1: e_align is the T5 encoder output (what the decoder
                # read inside `out`). Recompute via the encoder so we have a
                # differentiable handle for the SC loss.
                if use_sc:
                    e_align = i2t_model.encoder_decoder.encoder(
                        inputs_embeds=mlp_out, attention_mask=attn,
                    ).last_hidden_state
                else:
                    e_align = None
            dec_loss = out.loss

            # Optional MSE-to-V_attack (the original ridge supervision, kept
            # active so the decoder loss doesn't pull W arbitrarily far off).
            if use_mse:
                V_attack_b = V_attack[b_idx]
                mse_loss = ((V_aligned - V_attack_b) ** 2).mean()
            else:
                mse_loss = torch.zeros((), device=device)

            # Optional self-consistency. Iteratively refine a feedback target
            # by decoding from the CURRENT target, re-encoding the decoded
            # text, and blending — exactly the iter_gen_refine procedure but
            # applied INSIDE each W-gradient step. The final converged
            # `feedback_target` after M inner iterations is then used as the
            # MSE supervision for `e_align`.
            #
            #   anchor   = e_align.detach()                (frozen for inner loop)
            #   target_0 = anchor
            #   for k = 0 .. M-1:
            #       text_k    = decode(target_k)            # generator forward
            #       e_t_k     = T5_encoder(text_k)          # re-encode
            #       target_{k+1} = (1-λ)·anchor + λ·e_t_k   # ANCHORED blend
            #   feedback_target = target_M
            #   sc_loss = ||e_align - feedback_target||²    # gradient → W
            #
            # All inner ops in no_grad (text is discrete, generate is
            # non-diff). Gradient flows to W only via the differentiable
            # `e_align` on the LHS of the loss.
            if use_sc:
                anchor_target = e_align.detach()
                target = anchor_target.clone()
                lam = float(sc_blend_lambda)
                M = max(1, int(sc_inner_iterations))

                # Pre-compute the IDEAL target — what e_align would be if W's
                # output were exactly V_attack. Used to detect inner-loop drift
                # (target moving AWAY from this ideal) so we break and keep
                # the last good target instead of accepting a worse one.
                # Only available when V_attack is provided (training pairs).
                use_drift_check = sc_early_stop_on_drift and V_attack is not None
                e_align_ideal: Optional[torch.Tensor] = None
                if use_drift_check:
                    with torch.no_grad():
                        V_attack_b = V_attack[b_idx]
                        mlp_ideal = i2t_model.embedding_transform(V_attack_b)
                        mlp_ideal = mlp_ideal.reshape(V_b.shape[0], T, H)
                        if bypass_t5_encoder:
                            e_align_ideal = mlp_ideal
                        else:
                            e_align_ideal = i2t_model.encoder_decoder.encoder(
                                inputs_embeds=mlp_ideal, attention_mask=attn,
                            ).last_hidden_state

                # Early-stop bookkeeping.
                prev_texts: Optional[List[str]] = None
                prev_dist_to_ideal: Optional[float] = None
                stop_reason = "full_M"      # default if loop completes
                inner_iters_run = 0

                with torch.no_grad():
                    for _inner in range(M):
                        inner_iters_run = _inner + 1
                        # 1. Decode from CURRENT target (the iterative piece —
                        #    last iter's target gets fed back into generate).
                        gen_kwargs = dict(
                            encoder_outputs=BaseModelOutput(last_hidden_state=target),
                            attention_mask=attn,
                            max_length=max_caption_length,
                            num_beams=int(sc_num_beams),
                            early_stopping=True,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                        )
                        gen_ids = i2t_model.encoder_decoder.generate(**gen_kwargs)
                        decoded_texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                        decoded_texts = [t if t.strip() else " " for t in decoded_texts]

                        # 2a. Text fixed-point: decoded texts unchanged → break
                        #     BEFORE re-encoding (saves one encoder pass).
                        if (
                            sc_early_stop_text_match
                            and prev_texts is not None
                            and decoded_texts == prev_texts
                        ):
                            stop_reason = "text"
                            break
                        prev_texts = decoded_texts

                        # 3. Re-encode.
                        sc_toks = tokenizer(
                            decoded_texts, padding="max_length", truncation=True,
                            max_length=T, return_tensors="pt",
                        ).to(device)
                        e_t_k = i2t_model.encoder_decoder.encoder(
                            input_ids=sc_toks["input_ids"],
                            attention_mask=sc_toks["attention_mask"],
                        ).last_hidden_state                                # (B, T, H)

                        # 4. Candidate next target (anchored blend).
                        target_new = (1.0 - lam) * anchor_target + lam * e_t_k

                        # 2b. Drift check: distance to e_align_ideal must keep
                        #     decreasing. If the candidate target is no closer
                        #     than the previous one, REJECT it (keep `target`
                        #     unchanged) and break.
                        if use_drift_check:
                            dist_new = float(((target_new - e_align_ideal) ** 2).mean().item())
                            if prev_dist_to_ideal is not None and dist_new >= prev_dist_to_ideal:
                                stop_reason = "drift"
                                break
                            prev_dist_to_ideal = dist_new

                        # 5. Accept candidate.
                        target = target_new

                # Record inner-loop diagnostics for this gradient step.
                epoch_inner_iters_used.append(inner_iters_run)
                epoch_inner_stop_reasons.append(stop_reason)

                # === EXPLICIT FEEDBACK TARGET (after M inner iterations) ===
                feedback_target = target.detach()
                # Gradient flows to W via e_align only.
                sc_loss = ((e_align - feedback_target) ** 2).mean()
            else:
                sc_loss = torch.zeros((), device=device)

            anchor_loss = (
                ridge_anchor_weight * (W - W_init).pow(2).sum()
                if ridge_anchor_weight > 0 else torch.zeros((), device=device)
            )

            loss = (
                ce_weight * dec_loss
                + mse_weight * mse_loss
                + self_consistency_weight * sc_loss
                + anchor_loss
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_ce += float(dec_loss.detach().item())
            epoch_mse += float(mse_loss.detach().item()) if use_mse else 0.0
            epoch_sc += float(sc_loss.detach().item()) if use_sc else 0.0
            epoch_anchor += float(anchor_loss.detach().item())
            epoch_n_steps += 1

        # End-of-epoch logging (losses + a couple of decoded examples).
        decoded_rows = _log_decode_examples(W.detach())

        # SC inner-loop termination breakdown for this epoch.
        sc_diag = None
        if use_sc and epoch_inner_iters_used:
            n_sc = len(epoch_inner_iters_used)
            mean_inner = sum(epoch_inner_iters_used) / n_sc
            n_text = sum(1 for r in epoch_inner_stop_reasons if r == "text")
            n_drift = sum(1 for r in epoch_inner_stop_reasons if r == "drift")
            n_full = sum(1 for r in epoch_inner_stop_reasons if r == "full_M")
            sc_diag = {
                "mean_inner_iters": round(mean_inner, 3),
                "stop_text_pct":  round(100.0 * n_text / n_sc, 1),
                "stop_drift_pct": round(100.0 * n_drift / n_sc, 1),
                "stop_full_M_pct": round(100.0 * n_full / n_sc, 1),
            }

        if verbose:
            n = max(1, epoch_n_steps)
            drift = float((W - W_init).norm().item())
            parts = [f"ce={epoch_ce / n:.4f}"]
            if use_mse:
                parts.append(f"mse={epoch_mse / n:.4f}")
            if use_sc:
                parts.append(f"sc={epoch_sc / n:.4f}")
            parts.append(f"anchor={epoch_anchor / n:.4f}")
            parts.append(f"||W-W_init||={drift:.4f}")
            print(f"  [DA fit epoch {epoch + 1}/{num_epochs}] " + "  ".join(parts),
                  flush=True)
            if sc_diag is not None:
                print(
                    f"      sc_inner: mean={sc_diag['mean_inner_iters']:.2f}  "
                    f"text_stop={sc_diag['stop_text_pct']:.1f}%  "
                    f"drift_stop={sc_diag['stop_drift_pct']:.1f}%  "
                    f"full_M={sc_diag['stop_full_M_pct']:.1f}%",
                    flush=True,
                )
            for row in decoded_rows:
                print(
                    f"      [example {row['image_idx']}]\n"
                    f"          decoded: {row['decoded']!r}\n"
                    f"          gold:    {row['gold']!r}",
                    flush=True,
                )
        history.append({
            "epoch": epoch + 1,
            "ce_loss": epoch_ce / max(1, epoch_n_steps),
            "mse_loss": epoch_mse / max(1, epoch_n_steps) if use_mse else None,
            "sc_loss": epoch_sc / max(1, epoch_n_steps) if use_sc else None,
            "anchor_loss": epoch_anchor / max(1, epoch_n_steps),
            "drift": float((W - W_init).norm().item()),
            "sc_diag": sc_diag,
            "decoded_examples": decoded_rows,
        })

    return W.detach(), history


# -------------------------------------------------------------- alignment metrics
@torch.no_grad()
def _alignment_metrics(X: torch.Tensor, Y: torch.Tensor, W: torch.Tensor):
    """MSE + cosine between projected X and target Y. Same as compute_image_alignment."""
    Y_pred = X @ W
    mse = F.mse_loss(Y_pred, Y).item()
    cos = F.cosine_similarity(Y_pred, Y, dim=1).mean().item()
    return {"mse": float(mse), "cos": float(cos)}


# -------------------------------------------------------------- caption loading
def _load_captions_for_ids(
    train_token_path: str, image_ids: List[str], text_type: str = "caption",
) -> List[List[str]]:
    """Load the caption lists for the given canonical ids."""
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


# ---------------------------------------------------------------- CLI driver
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--new_embeds_dir", type=str, required=True,
                   help="Cache root with train/train.npy + train/train_image_ids.json. "
                        "X-side (victim).")
    p.add_argument("--canonical_ids_dir", type=str, required=True,
                   help="Directory holding {split}_image_ids.json.")
    p.add_argument("--train_token_path", type=str, required=True,
                   help="Path to train_dict.json with image_id -> {caption: [...]} entries.")
    p.add_argument("--text_type", type=str, default="caption",
                   choices=["caption", "tokens", "relations"])

    p.add_argument("--init_alignment_dir", type=str, required=True,
                   help="Directory with the ridge-fit W_N{n}.pt files used as init.")
    p.add_argument("--output_dir", type=str, required=True,
                   help="Where to save the decoder-aware-refined W_N{n}_da.pt files.")

    p.add_argument("--base_checkpoint", type=str, required=True,
                   help="Frozen I2T checkpoint (best_model.pt).")
    p.add_argument("--text_model", type=str, default="google/flan-t5-small")
    p.add_argument("--base_image_model", type=str, default="openai/clip-vit-base-patch32",
                   help="Image model the I2T was trained against (for instantiation).")
    p.add_argument("--max_length", type=int, default=32,
                   help="I2T max_length / num_repeat_tokens. Must match the ckpt.")
    p.add_argument("--decoder_arch", type=str, default=None, choices=[None, "v1", "v2"],
                   help="Default: read from ckpt metadata or 'v1' if absent.")

    p.add_argument("--shot_sizes", type=str, default="1,10,100,1000,10000")
    p.add_argument("--num_val_samples", type=int, default=500,
                   help="Val subset size for the post-fit alignment metrics report.")

    # Optimization knobs.
    p.add_argument("--num_epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--ridge_anchor_weight", type=float, default=0.0,
                   help="L2 anchor toward the ridge-fit W_init. 0 = none. Try "
                        "1e-3 to 1e-1 to stay close to the closed-form solution.")
    p.add_argument("--batch_size", type=int, default=32,
                   help="Training batch size. 0 = full batch (recommended for N<=100).")
    p.add_argument("--max_caption_length", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    # Loss-term weights (toggleable so we can A/B which signal helps).
    p.add_argument("--ce_weight", type=float, default=1.0,
                   help="Decoder cross-entropy on gold captions. Set 0 to ablate.")
    p.add_argument("--mse_weight", type=float, default=0.0,
                   help="MSE between V_aligned and V_attack (the original ridge "
                        "objective, kept active during fine-tune). Requires "
                        "--base_embeds_dir to load V_attack. Set 0 to ablate.")
    p.add_argument("--self_consistency_weight", type=float, default=0.0,
                   help="Self-consistency: pulls e_align = T5_enc(MLP(V_aligned)) "
                        "toward feedback_target = (1-λ)·e_align + λ·e_t, where "
                        "e_t = T5_enc(decode(V_aligned)). Each step decodes "
                        "once (no_grad) and re-encodes. λ is --sc_blend_lambda. "
                        "Set 0 to ablate.")
    p.add_argument("--sc_blend_lambda", type=float, default=1.0,
                   help="λ in the SC target blend (1-λ)·anchor + λ·e_t_k. "
                        "λ=1 → target is purely e_t (full pull toward decoded-text "
                        "encoding). λ=0 → target is anchor itself (no signal).")
    p.add_argument("--sc_inner_iterations", type=int, default=1,
                   help="M = how many decode-blend cycles per gradient step. "
                        "M=1 (default): single decode of e_align, blend, use as "
                        "target. M>1: iterate the blend — each inner iter "
                        "decodes from the previous iter's target and re-blends. "
                        "M=3 mirrors iter_gen_refine but applied per training "
                        "step. Costs M extra generate() calls per step (less "
                        "if early-stop fires).")
    p.add_argument("--sc_no_early_stop", action="store_true",
                   help="Disable text-fixed-point early stopping in the inner "
                        "loop. Default behavior breaks the inner loop when ALL "
                        "B images in the batch produce the same decoded text as "
                        "the previous iter (saves an encoder pass and any "
                        "subsequent iters that would just reproduce the same "
                        "target).")
    p.add_argument("--sc_no_drift_check", action="store_true",
                   help="Disable the drift early-stop. By default, the inner "
                        "loop also breaks when a candidate target is no closer "
                        "to e_align_ideal = T5_enc(MLP(V_attack)) than the "
                        "previous target — i.e., when the inner iteration "
                        "starts moving AWAY from the ground-truth alignment "
                        "rather than toward it. The bad candidate is rejected "
                        "(target stays at the last good value) and the loop "
                        "breaks. Requires V_attack (set --base_embeds_dir).")
    p.add_argument("--sc_num_beams", type=int, default=1,
                   help="Beams for the in-loop generate() call when "
                        "self_consistency_weight > 0. 1 = greedy (cheapest).")

    p.add_argument("--base_embeds_dir", type=str, default=None,
                   help="Optional Y-side (attack) cache for post-fit alignment metric reporting. "
                        "Not used during the fit itself.")

    # Noise augmentation to break the ridge double-fit trap.
    p.add_argument("--noise_aug", type=str, default="none",
                   choices=["none", "gaussian"],
                   help="Per-batch noise injected onto V_aligned during training. "
                        "Forces SGD to see a non-trivial residual (ridge's train "
                        "cos≈0.99 leaves nothing for the decoder-aware CE to learn). "
                        "Fresh sample per batch, training-only (eval/diag uses clean W).")
    p.add_argument("--noise_sigma_scale", type=float, default=0.2,
                   help="Magnitude of noise as a fraction of ||V_aligned|| per row. "
                        "Expected cos(V_aligned, V_aligned+ε) = 1/sqrt(1+s²). "
                        "s=0.2→0.98, s=0.5→0.89, s=0.97→0.72. Sweep this.")

    return p.parse_args()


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
    print(f">>> align_decoder_aware: device={device}", flush=True)

    shot_sizes = sorted(int(s) for s in args.shot_sizes.split(","))
    max_n = max(shot_sizes)
    print(f">>> shot_sizes={shot_sizes}, max_n={max_n}", flush=True)

    # ---- 1. Load V_victim cache (X-side) ----
    train_ids = _read_canonical_ids(args.canonical_ids_dir, "train", limit=max_n)
    val_ids = _read_canonical_ids(args.canonical_ids_dir, "val", limit=args.num_val_samples)
    print(f">>> train_ids={len(train_ids)}, val_ids={len(val_ids)}", flush=True)

    X_train = _load_cached_embeddings(args.new_embeds_dir, "train", train_ids).to(device)
    X_val = _load_cached_embeddings(args.new_embeds_dir, "val", val_ids).to(device)
    print(f">>> X_train={tuple(X_train.shape)}, X_val={tuple(X_val.shape)}", flush=True)

    # Optional Y-side (only for metric reporting, NOT for fitting).
    Y_train = Y_val = None
    if args.base_embeds_dir:
        Y_train = _load_cached_embeddings(args.base_embeds_dir, "train", train_ids).to(device)
        Y_val = _load_cached_embeddings(args.base_embeds_dir, "val", val_ids).to(device)
        print(f">>> Y_train={tuple(Y_train.shape)}, Y_val={tuple(Y_val.shape)}", flush=True)

    # ---- 2. Load captions for the training subset ----
    captions_full = _load_captions_for_ids(
        args.train_token_path, train_ids, text_type=args.text_type,
    )

    # ---- 3. Load frozen I2T ----
    print(f">>> Loading I2T (image={args.base_image_model}, text={args.text_model}) ...", flush=True)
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

    # Detect decoder_arch from the checkpoint.
    if args.decoder_arch is None:
        ckpt_peek = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
        decoder_arch = ckpt_peek.get("decoder_arch", "v1") if isinstance(ckpt_peek, dict) else "v1"
        del ckpt_peek
        print(f">>> decoder_arch (auto-detected from checkpoint): {decoder_arch}", flush=True)
    else:
        decoder_arch = args.decoder_arch
        print(f">>> decoder_arch (CLI override): {decoder_arch}", flush=True)

    # ---- 4. Loop over shot sizes ----
    os.makedirs(args.output_dir, exist_ok=True)
    all_results = {}
    for N in shot_sizes:
        actual_n = min(N, X_train.shape[0])
        print(f"\n{'='*60}\n  N = {N}  (actual {actual_n} samples)\n{'='*60}", flush=True)

        # Load init W from the ridge-fit dir.
        init_path = os.path.join(args.init_alignment_dir, f"W_N{actual_n}.pt")
        if not os.path.exists(init_path):
            print(f"  WARN: no init at {init_path}; skipping.", flush=True)
            continue
        init_bundle = torch.load(init_path, map_location="cpu", weights_only=False)
        W_init = init_bundle["W"].to(device).float()
        print(f"  W_init from {init_path}: shape={tuple(W_init.shape)}", flush=True)

        X_sub = X_train[:actual_n]
        cap_sub = captions_full[:actual_n]

        t0 = time.time()
        V_attack_sub = Y_train[:actual_n] if Y_train is not None else None
        W_da, history = fit_W_decoder_aware(
            V_victim=X_sub, captions=cap_sub,
            i2t_model=i2t, W_init=W_init,
            V_attack=V_attack_sub,
            num_epochs=args.num_epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            ridge_anchor_weight=args.ridge_anchor_weight,
            ce_weight=args.ce_weight,
            mse_weight=args.mse_weight,
            self_consistency_weight=args.self_consistency_weight,
            sc_blend_lambda=args.sc_blend_lambda,
            sc_inner_iterations=args.sc_inner_iterations,
            sc_early_stop_text_match=not args.sc_no_early_stop,
            sc_early_stop_on_drift=not args.sc_no_drift_check,
            sc_num_beams=args.sc_num_beams,
            batch_size=args.batch_size,
            decoder_arch=decoder_arch,
            max_caption_length=args.max_caption_length,
            seed=args.seed + actual_n,            # different seed per N
            noise_aug=args.noise_aug,
            noise_sigma_scale=args.noise_sigma_scale,
            verbose=True,
        )
        print(f"  Fit wall: {time.time() - t0:.1f}s", flush=True)

        # Post-fit alignment metrics (vs ridge target Y, if available).
        if Y_train is not None:
            train_m_init = _alignment_metrics(X_sub, Y_train[:actual_n], W_init)
            train_m_da = _alignment_metrics(X_sub, Y_train[:actual_n], W_da)
            val_m_init = _alignment_metrics(X_val, Y_val, W_init)
            val_m_da = _alignment_metrics(X_val, Y_val, W_da)
            print(f"  Train MSE/cos  init: {train_m_init['mse']:.6f} / {train_m_init['cos']:.4f}  "
                  f"-> da: {train_m_da['mse']:.6f} / {train_m_da['cos']:.4f}", flush=True)
            print(f"  Val   MSE/cos  init: {val_m_init['mse']:.6f} / {val_m_init['cos']:.4f}  "
                  f"-> da: {val_m_da['mse']:.6f} / {val_m_da['cos']:.4f}", flush=True)
        else:
            train_m_init = train_m_da = val_m_init = val_m_da = None

        save_path = os.path.join(args.output_dir, f"W_N{actual_n}_da.pt")
        torch.save({
            "W": W_da.cpu(),
            "new_image_model": init_bundle.get("new_image_model"),
            "base_image_model": init_bundle.get("base_image_model"),
            "num_train_samples": actual_n,
            "num_val_samples": int(X_val.shape[0]),
            "decoder_aware": True,
            "decoder_arch": decoder_arch,
            "init_path": init_path,
            "fit_history": history,
            "fit_config": {
                "num_epochs": args.num_epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "ridge_anchor_weight": args.ridge_anchor_weight,
                "ce_weight": args.ce_weight,
                "mse_weight": args.mse_weight,
                "self_consistency_weight": args.self_consistency_weight,
                "sc_blend_lambda": args.sc_blend_lambda,
                "sc_inner_iterations": args.sc_inner_iterations,
                "sc_early_stop_text_match": not args.sc_no_early_stop,
                "sc_early_stop_on_drift": not args.sc_no_drift_check,
                "sc_num_beams": args.sc_num_beams,
                "batch_size": args.batch_size,
                "max_caption_length": args.max_caption_length,
                "text_type": args.text_type,
                "noise_aug": args.noise_aug,
                "noise_sigma_scale": args.noise_sigma_scale,
            },
            "train_metrics_init": train_m_init,
            "train_metrics_da": train_m_da,
            "val_metrics_init": val_m_init,
            "val_metrics_da": val_m_da,
            "new_embeds_dir": args.new_embeds_dir,
            "base_embeds_dir": args.base_embeds_dir,
            "id_order": "canonical",
        }, save_path)
        print(f"  Saved → {save_path}", flush=True)
        all_results[actual_n] = {
            "fit_history": history,
            "train_init": train_m_init, "train_da": train_m_da,
            "val_init": val_m_init, "val_da": val_m_da,
        }

    summary_path = os.path.join(args.output_dir, "alignment_da_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSummary → {summary_path}", flush=True)


if __name__ == "__main__":
    main()
