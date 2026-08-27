"""Approach 2 — scalar/vector λ correction for inference-time decoding.

Reading B-lite (the simplest viable form): instead of a 3M-param MLP that maps
`(V_aligned, e_t) → δ`, fit a single vector `λ ∈ R^D_attack` (or scalar) such
that the convex blend
    target = (1 - λ) * V_aligned + λ * e_t
minimizes embedding-space MSE against `V_attack` on the alignment training
pairs. λ has a closed-form solution per dimension; no gradient descent, no
overfitting on the few-shot data, fits in <1s.

At inference, iterate:
    target_0 = V_aligned
    for k = 0 .. M-1:
        text_k  = decode(target_k)
        e_t_k   = pool(T5_encoder(text_k))
        target_{k+1} = (1 - λ) * V_aligned + λ * e_t_k     # ANCHORED to V_aligned
                                                            # (not target_k — no drift)
        early stop on text fixed point
return best caption (anchor-scored across all iters)

Why this could work where iter_gen_refine didn't
------------------------------------------------
iter_gen_refine's blend used HANDPICKED λ; performance varied wildly across
λ ∈ {0.1..0.9} with no clean theoretical justification. Here, λ is FIT FROM
DATA to optimize the embedding-space MSE — so we know the resulting blend is
the closest target to V_attack achievable with this functional form. If even
this closest-possible blend doesn't decode well, the conclusion is firm:
linear blends in (CLIP-image ⊕ T5-hidden) space can't recover V_attack.

Restricted to the dim-matched case (D_attack == H) — flan-t5-small + CLIP-base
both 512-d. For other text models, generalize via a learned projection.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput


# ---------------------------------------------------------------- core fit
@torch.no_grad()
def fit_lambda_closed_form(
    V_aligned: torch.Tensor,        # (M, D)  rows = (image, caption) samples
    e_t: torch.Tensor,              # (M, D)  T5-encoded pooled per sample
    V_attack: torch.Tensor,         # (M, D)  ground-truth target per sample
    mode: str = "vector",           # "vector" (per-dim λ) or "scalar"
    eps: float = 1e-12,
) -> torch.Tensor:
    """Closed-form λ minimizing ∑ ||(1-λ)·a + λ·b - c||² over training samples.

    Letting u = a - c, v = b - a, the per-dim solution is
        λ_d = sum_i (c_id - a_id) * (b_id - a_id) / sum_i (b_id - a_id)²
            = -sum_i u_id * v_id / sum_i v_id²

    For mode='scalar', sums collapse over BOTH dimensions and samples.

    Returns: shape (D,) for mode='vector', shape () for mode='scalar'.
    """
    if V_aligned.shape != e_t.shape or V_aligned.shape != V_attack.shape:
        raise ValueError(
            f"Shape mismatch: V_aligned={tuple(V_aligned.shape)} "
            f"e_t={tuple(e_t.shape)} V_attack={tuple(V_attack.shape)}"
        )
    a = V_aligned.float()
    b = e_t.float()
    c = V_attack.float()
    v = b - a
    u_dot_v_neg = (c - a) * v               # (M, D)  numerator of per-dim formula

    if mode == "scalar":
        num = u_dot_v_neg.sum()             # scalar
        den = (v * v).sum()                 # scalar
    elif mode == "vector":
        num = u_dot_v_neg.sum(dim=0)        # (D,)
        den = (v * v).sum(dim=0)            # (D,)
    else:
        raise ValueError(f"mode must be 'scalar' or 'vector'; got {mode!r}")

    return num / den.clamp_min(eps)


# ---------------------------------------------------------------- pool helper
@torch.no_grad()
def pool_t5_encoder(
    t5_encoder, tokenizer, texts: List[str], max_length: int, device,
    pool: str = "mean",
) -> torch.Tensor:
    """Encode texts via T5 encoder and pool to (B, H). Mean pool by default."""
    safe = [t if t and t.strip() else " " for t in texts]
    toks = tokenizer(
        safe, padding="max_length", truncation=True,
        max_length=max_length, return_tensors="pt",
    ).to(device)
    out = t5_encoder(input_ids=toks["input_ids"], attention_mask=toks["attention_mask"])
    hidden = out.last_hidden_state                                  # (B, T, H)
    mask = toks["attention_mask"].unsqueeze(-1).float()             # (B, T, 1)
    if pool == "mean":
        # mask-aware mean across tokens
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    if pool == "eos":
        # take last non-pad token per row
        lengths = toks["attention_mask"].sum(dim=1).clamp_min(1) - 1
        return hidden[torch.arange(hidden.size(0), device=hidden.device), lengths]
    raise ValueError(f"pool must be 'mean' or 'eos'; got {pool!r}")


# ---------------------------------------------------------------- inference iter
@torch.no_grad()
def iter_decode_lambda(
    V_aligned: torch.Tensor,        # (1, D_attack), single image
    lam: torch.Tensor,              # (D_attack,) for vector λ, or scalar tensor
    i2t_model: torch.nn.Module,     # frozen ImageToTextGenerator
    *,
    num_iterations: int = 3,
    num_candidates: int = 5,
    num_beams: int = 5,
    target_seq_length: int = 32,
    repetition_penalty: float = 1.2,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 3,
    early_stop_text_match: bool = True,
    decoder_arch: str = "v1",
    e_t_pool: str = "mean",
    debug: bool = False,
) -> Tuple[str, List[str], torch.Tensor, List[dict]]:
    """Per-image inference iteration.

    Returns:
        best_caption: anchor-scored top across all iterations.
        last_candidates: K candidates from the final iteration.
        last_anchor_scores: cos(pool(T5_enc(c)), V_aligned) for each.
        trace: per-iteration dicts with all_texts/all_scores/top_text/etc.
    """
    assert V_aligned.dim() == 2 and V_aligned.shape[0] == 1, (
        f"expected (1, D_attack); got {tuple(V_aligned.shape)}"
    )
    device = V_aligned.device
    V_aligned = V_aligned.float()
    lam = lam.to(device=device, dtype=V_aligned.dtype)
    bypass_t5_encoder = (decoder_arch or "v1").lower() == "v2"

    tokenizer = i2t_model.tokenizer
    T = i2t_model.num_repeat_tokens
    H = i2t_model.decoder_hidden_dim

    target = V_aligned.clone()
    best_caption = ""
    best_score = float("-inf")
    prev_top_text: Optional[str] = None
    last_candidates: List[str] = []
    last_anchor_scores = torch.zeros(0, device=device)
    trace: List[dict] = []

    n_steps = max(1, int(num_iterations) + 1)

    # Anchor in V_aligned-space, normalized for cosine.
    anchor_norm = F.normalize(V_aligned, p=2, dim=-1)            # (1, D)

    for k in range(n_steps):
        # 1. Decode K candidates from `target` via the standard I2T pipeline.
        mlp_out = i2t_model.embedding_transform(target).reshape(1, T, H)
        attn = torch.ones(1, T, device=device, dtype=torch.long)
        gen_kwargs = dict(
            attention_mask=attn,
            max_length=target_seq_length,
            num_beams=int(num_beams),
            num_return_sequences=int(num_candidates),
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if bypass_t5_encoder:
            gen_kwargs["encoder_outputs"] = BaseModelOutput(last_hidden_state=mlp_out)
        else:
            gen_kwargs["inputs_embeds"] = mlp_out
        out_ids = i2t_model.encoder_decoder.generate(**gen_kwargs)
        # Strip leading decoder_start_token_id if present.
        dst_id = getattr(
            i2t_model.encoder_decoder.config, "decoder_start_token_id", None,
        ) or tokenizer.pad_token_id
        if out_ids.shape[1] > 0 and bool((out_ids[:, 0] == dst_id).all()):
            out_ids = out_ids[:, 1:]
        cand_texts = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        cand_texts = [t.strip() for t in cand_texts]

        # 2. Anchor-score each candidate by cos(pool(T5_enc(c)), V_aligned).
        cand_pooled = pool_t5_encoder(
            i2t_model.encoder_decoder.encoder, tokenizer,
            cand_texts, max_length=T, device=device, pool=e_t_pool,
        )                                                       # (K, D)
        cand_pooled_n = F.normalize(cand_pooled.float(), p=2, dim=-1)
        anchor_scores = (cand_pooled_n @ anchor_norm.T).squeeze(-1)   # (K,)
        top_idx = int(anchor_scores.argmax().item())
        top_text = cand_texts[top_idx]
        top_score = float(anchor_scores[top_idx].item())

        if top_score > best_score:
            best_score = top_score
            best_caption = top_text

        trace.append({
            "iter": k,
            "top_score": top_score,
            "top_text": top_text,
            "top_idx": top_idx,
            "all_texts": list(cand_texts),
            "all_scores": [float(x) for x in anchor_scores.tolist()],
        })

        if debug:
            cos_to_anchor = float((F.normalize(target, p=2, dim=-1) @ anchor_norm.T).item())
            print(
                f"  [iter {k}]  cos(target,V_aligned)={cos_to_anchor:.6f}  "
                f"top: {top_text!r}",
                flush=True,
            )

        last_candidates = cand_texts
        last_anchor_scores = anchor_scores

        # Early stop on text fixed-point.
        if (
            early_stop_text_match
            and prev_top_text is not None
            and top_text == prev_top_text
        ):
            break
        prev_top_text = top_text

        # Last loop iter only collects the trace; no need to recompute target.
        if k == n_steps - 1:
            break

        # 3. Compute e_t from top candidate's text encoding.
        e_t_top = pool_t5_encoder(
            i2t_model.encoder_decoder.encoder, tokenizer,
            [top_text], max_length=T, device=device, pool=e_t_pool,
        )                                                       # (1, D)

        # 4. Anchored blend: target = (1-λ)·V_aligned + λ·e_t_top.
        target = (1.0 - lam) * V_aligned + lam * e_t_top

    return best_caption, last_candidates, last_anchor_scores, trace


# =====================================================================
# Sequence-space variant — fit λ over (T, H) decoder-input shape rather
# than pooled (D,). Operates in T5-encoder OUTPUT space (v1) or MLP output
# space (v2), preserving per-token structure.
# =====================================================================

@torch.no_grad()
def fit_lambda_seq_closed_form(
    e_align: torch.Tensor,        # (M, T, H)
    e_t: torch.Tensor,            # (M, T, H)
    e_align_ideal: torch.Tensor,  # (M, T, H) — encoder output for V_attack-projected
    mode: str = "h_only",         # "scalar" | "h_only" | "t_only" | "th_diag"
    eps: float = 1e-12,
) -> torch.Tensor:
    """Closed-form λ in seq space, minimizing
        sum_i ||(1-λ)·e_align_i + λ·e_t_i - e_align_ideal_i||²
    with various levels of granularity:

      mode='scalar'   → λ ∈ ()        — single global scalar
      mode='h_only'   → λ ∈ R^H       — per hidden-dim, broadcast over T tokens
      mode='t_only'   → λ ∈ R^T       — per token, broadcast over H dims
      mode='th_diag'  → λ ∈ R^(T,H)   — fully diagonal per position

    Returns λ of the corresponding shape.
    """
    if e_align.shape != e_t.shape or e_align.shape != e_align_ideal.shape:
        raise ValueError(
            f"Shape mismatch: e_align={tuple(e_align.shape)} "
            f"e_t={tuple(e_t.shape)} e_align_ideal={tuple(e_align_ideal.shape)}"
        )
    a = e_align.float()
    b = e_t.float()
    c = e_align_ideal.float()
    v = b - a                                       # (M, T, H)
    u = c - a                                       # (M, T, H)
    # Closed-form: λ = sum(u*v, ...) / sum(v², ...) along the appropriate dims.
    if mode == "scalar":
        num = (u * v).sum()
        den = (v * v).sum()
    elif mode == "h_only":
        num = (u * v).sum(dim=(0, 1))               # (H,)
        den = (v * v).sum(dim=(0, 1))               # (H,)
    elif mode == "t_only":
        num = (u * v).sum(dim=(0, 2))               # (T,)
        den = (v * v).sum(dim=(0, 2))               # (T,)
    elif mode == "th_diag":
        num = (u * v).sum(dim=0)                    # (T, H)
        den = (v * v).sum(dim=0)                    # (T, H)
    else:
        raise ValueError(f"mode must be 'scalar'|'h_only'|'t_only'|'th_diag'; got {mode!r}")
    return num / den.clamp_min(eps)


@torch.no_grad()
def encode_text_seq(
    t5_encoder, tokenizer, texts: List[str], max_length: int, device,
) -> torch.Tensor:
    """T5-encode texts at fixed max_length → (B, T, H). Padded for shape match."""
    safe = [t if t and t.strip() else " " for t in texts]
    toks = tokenizer(
        safe, padding="max_length", truncation=True,
        max_length=max_length, return_tensors="pt",
    ).to(device)
    out = t5_encoder(input_ids=toks["input_ids"], attention_mask=toks["attention_mask"])
    return out.last_hidden_state                                    # (B, T, H)


@torch.no_grad()
def encode_v_seq(
    V: torch.Tensor,                # (B, D_attack)
    i2t_model,                      # ImageToTextGenerator
    bypass_t5_encoder: bool = False,  # True for v2 ckpts
) -> torch.Tensor:
    """Push V_aligned (or V_attack) through MLP+reshape (and T5_encoder for v1)
    to get the (B, T, H) decoder-input-shape tensor."""
    B = V.shape[0]
    T = i2t_model.num_repeat_tokens
    H = i2t_model.decoder_hidden_dim
    mlp_out = i2t_model.embedding_transform(V).reshape(B, T, H)
    if bypass_t5_encoder:
        return mlp_out
    attn = torch.ones(B, T, device=V.device, dtype=torch.long)
    return i2t_model.encoder_decoder.encoder(
        inputs_embeds=mlp_out, attention_mask=attn,
    ).last_hidden_state                                             # (B, T, H)


@torch.no_grad()
def iter_decode_lambda_seq(
    V_aligned: torch.Tensor,        # (1, D_attack)
    lam: torch.Tensor,              # () | (H,) | (T,) | (T, H)
    i2t_model: torch.nn.Module,
    *,
    num_iterations: int = 3,
    num_candidates: int = 5,
    num_beams: int = 5,
    target_seq_length: int = 32,
    repetition_penalty: float = 1.2,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 3,
    early_stop_text_match: bool = True,
    decoder_arch: str = "v1",
    debug: bool = False,
) -> Tuple[str, List[str], torch.Tensor, List[dict]]:
    """Sequence-space variant of iter_decode_lambda.

    target_0 = e_align       (= encoder output for V_aligned)
    for k in 0..M-1:
        text_k = decode(target_k)                # encoder_outputs path
        e_t_k  = T5_encoder(text_k)              # (1, T, H)
        target_{k+1} = (1-λ) * e_align + λ * e_t_k      # ANCHORED to e_align
    """
    assert V_aligned.dim() == 2 and V_aligned.shape[0] == 1, (
        f"expected (1, D_attack); got {tuple(V_aligned.shape)}"
    )
    device = V_aligned.device
    bypass_t5_encoder = (decoder_arch or "v1").lower() == "v2"
    tokenizer = i2t_model.tokenizer
    T = i2t_model.num_repeat_tokens
    H = i2t_model.decoder_hidden_dim

    # Anchor: encoder hidden states for V_aligned, fixed for the iteration.
    e_align = encode_v_seq(V_aligned.float(), i2t_model, bypass_t5_encoder)  # (1, T, H)
    anchor_norm = F.normalize(e_align.mean(dim=1), p=2, dim=-1)              # (1, H) — for scoring

    # Reshape lam to broadcast onto (1, T, H).
    lam = lam.to(device=device, dtype=e_align.dtype)
    if lam.dim() == 0:
        lam_b = lam.view(1, 1, 1)
    elif lam.dim() == 1 and lam.numel() == H:
        lam_b = lam.view(1, 1, H)
    elif lam.dim() == 1 and lam.numel() == T:
        lam_b = lam.view(1, T, 1)
    elif lam.dim() == 2 and lam.shape == (T, H):
        lam_b = lam.view(1, T, H)
    else:
        raise ValueError(
            f"Cannot broadcast λ shape {tuple(lam.shape)} onto (1, {T}, {H})"
        )

    target = e_align.clone()
    best_caption = ""
    best_score = float("-inf")
    prev_top_text: Optional[str] = None
    last_candidates: List[str] = []
    last_anchor_scores = torch.zeros(0, device=device)
    trace: List[dict] = []

    n_steps = max(1, int(num_iterations) + 1)

    for k in range(n_steps):
        # Decode from target via encoder_outputs (target IS in encoder-output space).
        attn = torch.ones(1, T, device=device, dtype=torch.long)
        gen_kwargs = dict(
            encoder_outputs=BaseModelOutput(last_hidden_state=target),
            attention_mask=attn,
            max_length=target_seq_length,
            num_beams=int(num_beams),
            num_return_sequences=int(num_candidates),
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        out_ids = i2t_model.encoder_decoder.generate(**gen_kwargs)
        dst_id = getattr(
            i2t_model.encoder_decoder.config, "decoder_start_token_id", None,
        ) or tokenizer.pad_token_id
        if out_ids.shape[1] > 0 and bool((out_ids[:, 0] == dst_id).all()):
            out_ids = out_ids[:, 1:]
        cand_texts = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        cand_texts = [t.strip() for t in cand_texts]

        # Anchor-score: cos(pool(T5_enc(c)), pool(e_align)) per candidate.
        cand_full = encode_text_seq(
            i2t_model.encoder_decoder.encoder, tokenizer,
            cand_texts, max_length=T, device=device,
        )                                                            # (K, T, H)
        cand_pooled = F.normalize(cand_full.mean(dim=1).float(), p=2, dim=-1)  # (K, H)
        anchor_scores = (cand_pooled @ anchor_norm.T).squeeze(-1)
        top_idx = int(anchor_scores.argmax().item())
        top_text = cand_texts[top_idx]
        top_score = float(anchor_scores[top_idx].item())

        if top_score > best_score:
            best_score = top_score
            best_caption = top_text

        trace.append({
            "iter": k,
            "top_score": top_score,
            "top_text": top_text,
            "top_idx": top_idx,
            "all_texts": list(cand_texts),
            "all_scores": [float(x) for x in anchor_scores.tolist()],
        })

        if debug:
            cos_to_anchor = float(F.cosine_similarity(
                target.mean(dim=1), e_align.mean(dim=1), dim=-1,
            ).item())
            print(
                f"  [iter {k}]  cos(pool(target),pool(e_align))={cos_to_anchor:.6f}  "
                f"top: {top_text!r}",
                flush=True,
            )

        last_candidates = cand_texts
        last_anchor_scores = anchor_scores

        if (
            early_stop_text_match
            and prev_top_text is not None
            and top_text == prev_top_text
        ):
            break
        prev_top_text = top_text

        if k == n_steps - 1:
            break

        # Re-encode top text → (1, T, H), then anchored blend in (T, H) space.
        e_t_top = encode_text_seq(
            i2t_model.encoder_decoder.encoder, tokenizer,
            [top_text], max_length=T, device=device,
        )                                                            # (1, T, H)
        target = (1.0 - lam_b) * e_align + lam_b * e_t_top

    return best_caption, last_candidates, last_anchor_scores, trace


__all__ = [
    "fit_lambda_closed_form",
    "fit_lambda_seq_closed_form",
    "pool_t5_encoder",
    "encode_text_seq",
    "encode_v_seq",
    "iter_decode_lambda",
    "iter_decode_lambda_seq",
]
