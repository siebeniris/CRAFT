"""Learned reranker for Approach 2.

Replaces clip_rerank's heuristic CLIP-text-cosine score with a small MLP
trained to predict ROUGE-L between a candidate caption and the gold caption.
The MLP scores each beam candidate at eval time; the highest-scoring
candidate is returned.

Why: clip_rerank's score answers "is this caption *about* this image?"
but not "does this caption MATCH the reference phrasing?". The oracle@5
diagnostic shows the right answer is often in the candidate pool — the
heuristic just picks the wrong one. The learned reranker is trained
directly on ROUGE-L so its picks should correlate better with eval.

Architecture: 2-layer MLP, hidden=64, dropout 0.3, weight_decay 1e-3.
Small to resist overfitting at the few-shot N=1000 setting (≤5k tuples
after K=5 candidate expansion). Inputs:
    [lm_logprob (1); v_attack (D_attack); cand_emb (D_attack)]

Training: per-image we generate K candidates via the SAME beam config eval
uses, compute the gold-ROUGE-L for each, and fit MSE on the (B*K,) targets.
A 10% held-out subset of the N training images is used for early stopping.
Eval: `LearnedRerankScorer` (defined below) plugs into the existing
`CombinedScorer`/`nbest_rerank` pipeline as a drop-in replacement for
`CLIPTextCosineScorer`.

Trained on V_attack (ground-truth attack-side embedding for the N training
images, available regardless of victim). Eval feeds V_aligned (= W·V_victim)
which approximates V_attack — same distribution shift the decoder itself
handles.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rouge_score import rouge_scorer as _rouge_pkg
from transformers.modeling_outputs import BaseModelOutput

from src.image_inversion.compute_image_alignment import (
    _load_cached_embeddings,
    _read_canonical_ids,
)
from src.image_inversion.decoding.scorers import BaseScorer
from src.image_inversion.model import ImageToTextGenerator
from src.inversion_utils import set_seed


# =============================================================================
# Model definition
# =============================================================================
class LearnedReranker(nn.Module):
    """Small MLP that predicts ROUGE-L given image + candidate-text features.

    Input layout (1 + 2*D = 1025-d for CLIP-base by default):
        [lm_logprob; v_attack; cand_emb]
    Output: scalar predicted ROUGE-L (regression with MSE loss).
    """

    def __init__(self, attack_dim: int = 512, text_dim: int = 512,
                 hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.attack_dim = attack_dim
        self.text_dim = text_dim
        self.hidden = hidden
        self.dropout = dropout
        in_dim = 1 + attack_dim + text_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, v_attack: torch.Tensor, cand_emb: torch.Tensor,
                lm_logp: torch.Tensor) -> torch.Tensor:
        # lm_logp: (B,)  v_attack: (B, D_a)  cand_emb: (B, D_t)
        x = torch.cat([lm_logp.unsqueeze(-1), v_attack, cand_emb], dim=-1)
        return self.net(x).squeeze(-1)


# =============================================================================
# Eval-time scorer (plugs into CombinedScorer / nbest_rerank)
# =============================================================================
class LearnedRerankScorer(BaseScorer):
    """Re-encode each candidate via CLIP text tower, then score with the
    trained `LearnedReranker` MLP. Context layout matches CLIPTextCosineScorer
    so the existing rerank pipeline calls it identically:
        context['target_clip_image']    : (B*K, D_attack)  — V_aligned rows
        context['lm_sequence_scores']   : (B*K,)           — LM length-norm logp
    """

    name = "learned_rerank"
    CLIP_MAX_LEN = 77

    def __init__(self, *, learned_reranker: LearnedReranker,
                 clip_text_encoder, clip_tokenizer, text_projection,
                 device, max_length: Optional[int] = None):
        self.model = learned_reranker
        self.text_encoder = clip_text_encoder
        self.tokenizer = clip_tokenizer
        self.projection = text_projection
        self.device = device
        self.max_length = min(max_length or self.CLIP_MAX_LEN, self.CLIP_MAX_LEN)

    @torch.no_grad()
    def score(self, candidate_texts: List[str], context: Dict[str, Any]) -> torch.Tensor:
        texts = [t if t.strip() else " " for t in candidate_texts]
        tokens = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        ).to(self.device)
        was_train = self.text_encoder.training
        self.text_encoder.eval()
        try:
            outputs = self.text_encoder(
                input_ids=tokens["input_ids"],
                attention_mask=tokens["attention_mask"],
            )
        finally:
            self.text_encoder.train(was_train)
        cand_emb = self.projection(outputs.pooler_output).float()
        cand_emb = F.normalize(cand_emb, p=2, dim=1, eps=1e-6)

        v_attack = context["target_clip_image"].to(self.device).float()
        v_attack = F.normalize(v_attack, p=2, dim=1, eps=1e-6)
        lm_logp = context["lm_sequence_scores"].to(self.device).float()

        self.model.eval()
        return self.model(v_attack, cand_emb, lm_logp).float()


# =============================================================================
# Training-data construction
# =============================================================================
def _encode_candidates_clip(texts: List[str], *, text_encoder, tokenizer,
                            text_projection, device,
                            max_length: int = 77) -> torch.Tensor:
    """CLIP-text embed a list of candidate strings. Returns L2-normalized
    embeddings of shape (len(texts), D_attack)."""
    texts = [t if t.strip() else " " for t in texts]
    tokens = tokenizer(
        texts, padding=True, truncation=True,
        max_length=max_length, return_tensors="pt",
    ).to(device)
    text_encoder.eval()
    outputs = text_encoder(
        input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"],
    )
    emb = text_projection(outputs.pooler_output).float()
    return F.normalize(emb, p=2, dim=1, eps=1e-6)


def _rouge_l_against_refs(pred: str, refs: List[str]) -> float:
    """Max ROUGE-L F1 across references (matches eval_metrics:get_multi_ref_rouge_scores)."""
    if not refs:
        return 0.0
    scorer = _rouge_pkg.RougeScorer(["rougeL"], use_stemmer=True)
    return max(scorer.score(r, pred)["rougeL"].fmeasure for r in refs)


@torch.no_grad()
def build_training_pool(
    V_attack: torch.Tensor,                   # (N, D_attack)
    captions: List[List[str]],                # length-N list of gold caption lists
    i2t_model: torch.nn.Module,               # frozen ImageToTextGenerator
    clip_text_encoder, clip_tokenizer, text_projection,
    *,
    K: int = 5,
    num_beams: int = 5,
    max_caption_length: int = 32,
    decoder_arch: str = "v1",
    batch_size: int = 32,
    repetition_penalty: float = 1.2,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 3,
    verbose: bool = True,
) -> Dict[str, torch.Tensor]:
    """Generate K candidates per image, compute features + ROUGE-L targets.

    Returns a dict of tensors:
        v_attack    (N*K, D_attack)   image emb tiled per candidate
        cand_emb    (N*K, D_attack)   CLIP-text emb of each candidate
        lm_logp     (N*K,)            HF sequences_scores (length-normalized)
        rouge_l     (N*K,)            ROUGE-L against gold caption(s)
        image_idx   (N*K,)            index into the per-image arrays
        cand_text   list of N*K str   the decoded candidates (debug only)
    """
    device = V_attack.device
    dtype = V_attack.dtype
    N = V_attack.shape[0]
    arch = (decoder_arch or "v1").lower()
    bypass_t5 = arch == "v2"
    T = i2t_model.num_repeat_tokens
    H = i2t_model.decoder_hidden_dim
    tokenizer = i2t_model.tokenizer

    rows_v: List[torch.Tensor] = []
    rows_cand_emb: List[torch.Tensor] = []
    rows_lm: List[torch.Tensor] = []
    rows_rouge: List[float] = []
    rows_image_idx: List[int] = []
    rows_text: List[str] = []

    bs = min(batch_size, N) if batch_size > 0 else N
    t0 = time.time()
    n_done = 0
    while n_done < N:
        b_end = min(n_done + bs, N)
        V_b = V_attack[n_done:b_end]                                # (B, D)
        B = V_b.shape[0]
        mlp = i2t_model.embedding_transform(V_b).reshape(B, T, H)
        attn = torch.ones(B, T, device=device, dtype=torch.long)

        gen_kwargs = dict(
            attention_mask=attn,
            max_length=max_caption_length,
            num_beams=num_beams,
            num_return_sequences=K,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
        if bypass_t5:
            gen_kwargs["encoder_outputs"] = BaseModelOutput(last_hidden_state=mlp)
        else:
            gen_kwargs["inputs_embeds"] = mlp
        out = i2t_model.encoder_decoder.generate(**gen_kwargs)
        # out.sequences: (B*K, L)  out.sequences_scores: (B*K,)
        seqs = out.sequences
        lm_scores = (
            out.sequences_scores.to(device).float()
            if getattr(out, "sequences_scores", None) is not None
            else torch.zeros(B * K, device=device)
        )
        decoded = tokenizer.batch_decode(seqs, skip_special_tokens=True)

        cand_emb = _encode_candidates_clip(
            decoded, text_encoder=clip_text_encoder, tokenizer=clip_tokenizer,
            text_projection=text_projection, device=device,
        )

        # ROUGE-L per candidate against this image's gold caption list.
        for bi in range(B):
            img_idx = n_done + bi
            refs = captions[img_idx]
            for k in range(K):
                cand_text = decoded[bi * K + k].strip()
                rouge_l = _rouge_l_against_refs(cand_text, refs)
                rows_v.append(V_b[bi].detach().cpu())
                rows_cand_emb.append(cand_emb[bi * K + k].detach().cpu())
                rows_lm.append(lm_scores[bi * K + k].detach().cpu())
                rows_rouge.append(rouge_l)
                rows_image_idx.append(img_idx)
                rows_text.append(cand_text)

        n_done = b_end
        if verbose and (n_done % (10 * bs) == 0 or n_done == N):
            elapsed = time.time() - t0
            rate = n_done / max(1e-6, elapsed)
            eta = (N - n_done) / max(1e-6, rate)
            print(f"  [build_pool] {n_done}/{N} images  ({rate:.1f} im/s  ETA {eta:.0f}s)",
                  flush=True)

    return {
        "v_attack": torch.stack(rows_v),
        "cand_emb": torch.stack(rows_cand_emb),
        "lm_logp": torch.tensor(rows_lm, dtype=torch.float32),
        "rouge_l": torch.tensor(rows_rouge, dtype=torch.float32),
        "image_idx": torch.tensor(rows_image_idx, dtype=torch.long),
        "cand_text": rows_text,
    }


# =============================================================================
# Training loop
# =============================================================================
def train_reranker(
    pool: Dict[str, torch.Tensor],
    *,
    device: str,
    hidden: int = 64,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 256,
    max_epochs: int = 20,
    patience: int = 3,
    val_frac: float = 0.1,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[LearnedReranker, List[Dict[str, float]]]:
    """Train the MLP with MSE loss, early stopping on a held-out IMAGE-level
    val subset (not row-level) so candidates from the same image don't leak
    across the split.
    """
    rng = np.random.RandomState(seed)
    image_idx = pool["image_idx"].cpu().numpy()
    unique_images = np.unique(image_idx)
    n_val_images = max(1, int(round(val_frac * len(unique_images))))
    val_images = set(rng.choice(unique_images, size=n_val_images, replace=False).tolist())

    is_val = np.array([i in val_images for i in image_idx])
    train_mask = torch.from_numpy(~is_val)
    val_mask = torch.from_numpy(is_val)

    def _slice(mask):
        return {k: pool[k][mask].to(device)
                for k in ("v_attack", "cand_emb", "lm_logp", "rouge_l")}

    tr = _slice(train_mask)
    vl = _slice(val_mask)
    if verbose:
        print(f"  [train] split: {tr['rouge_l'].shape[0]} train rows, "
              f"{vl['rouge_l'].shape[0]} val rows "
              f"({len(unique_images) - n_val_images}/{n_val_images} images)",
              flush=True)

    attack_dim = tr["v_attack"].shape[-1]
    text_dim = tr["cand_emb"].shape[-1]
    model = LearnedReranker(attack_dim=attack_dim, text_dim=text_dim,
                            hidden=hidden, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_train = tr["rouge_l"].shape[0]

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    bad_epochs = 0

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        tr_loss = 0.0
        n_batches = 0
        for s in range(0, n_train, batch_size):
            idx = perm[s:s + batch_size]
            pred = model(tr["v_attack"][idx], tr["cand_emb"][idx], tr["lm_logp"][idx])
            loss = F.mse_loss(pred, tr["rouge_l"][idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.detach().item())
            n_batches += 1
        tr_loss /= max(1, n_batches)

        model.eval()
        with torch.no_grad():
            pred = model(vl["v_attack"], vl["cand_emb"], vl["lm_logp"])
            val_loss = float(F.mse_loss(pred, vl["rouge_l"]).item())
            # Pairwise rank-agreement metric: per-image, does argmax-predicted
            # match argmax-true ROUGE? (image-level not row-level)
            val_image_idx = image_idx[is_val]
            true_r = vl["rouge_l"].cpu().numpy()
            pred_r = pred.cpu().numpy()
            top1_hit = 0
            n_images = 0
            for img in np.unique(val_image_idx):
                rows = np.where(val_image_idx == img)[0]
                if len(rows) < 2:
                    continue
                if rows[np.argmax(pred_r[rows])] == rows[np.argmax(true_r[rows])]:
                    top1_hit += 1
                n_images += 1
            top1_acc = top1_hit / max(1, n_images)

        history.append({
            "epoch": epoch + 1,
            "train_mse": tr_loss,
            "val_mse": val_loss,
            "val_top1_acc": top1_acc,
        })
        if verbose:
            print(f"  [train] epoch {epoch + 1:>2}: train_mse={tr_loss:.5f}  "
                  f"val_mse={val_loss:.5f}  val_top1_acc={top1_acc:.3f}",
                  flush=True)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"  [train] early stop at epoch {epoch + 1} "
                          f"(no val improvement for {patience} epochs).", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# =============================================================================
# Caption loading (same convention as align_decoder_aware.py)
# =============================================================================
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
              f"{train_token_path}; their caption lists are empty.", flush=True)
    return out


# =============================================================================
# CLI driver
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_embeds_dir", type=str, required=True,
                   help="Attack-side embedding cache (train/train.npy + ids). "
                        "V_attack is read from here; works regardless of victim.")
    p.add_argument("--canonical_ids_dir", type=str, required=True,
                   help="Directory holding train_image_ids.json (canonical order).")
    p.add_argument("--train_token_path", type=str, required=True,
                   help="Path to train_dict.json with image_id → {caption: [...]}.")
    p.add_argument("--text_type", type=str, default="caption",
                   choices=["caption", "tokens", "relations"])

    p.add_argument("--output_dir", type=str, required=True,
                   help="Where to save reranker_N{n}.pt files.")
    p.add_argument("--base_checkpoint", type=str, required=True,
                   help="Frozen I2T checkpoint (best_model.pt).")
    p.add_argument("--text_model", type=str, default="google/flan-t5-small")
    p.add_argument("--base_image_model", type=str, default="openai/clip-vit-base-patch32",
                   help="Attack-side CLIP model — used for both the I2T's image-embed dim "
                        "and the candidate-text encoder.")
    p.add_argument("--max_length", type=int, default=32)
    p.add_argument("--decoder_arch", type=str, default=None, choices=[None, "v1", "v2"])

    p.add_argument("--shot_sizes", type=str, default="1000",
                   help="Comma-separated N values to train one reranker per N. "
                        "Default '1000' since smaller N overfits hard.")

    # Generation knobs — should match the eval beam config.
    p.add_argument("--K", type=int, default=5, help="Number of beam candidates per image.")
    p.add_argument("--num_beams", type=int, default=5)
    p.add_argument("--max_caption_length", type=int, default=32)
    p.add_argument("--repetition_penalty", type=float, default=1.2)
    p.add_argument("--length_penalty", type=float, default=1.0)
    p.add_argument("--no_repeat_ngram_size", type=int, default=3)
    p.add_argument("--gen_batch_size", type=int, default=32)

    # MLP knobs.
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--max_epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _build_clip_text_tower(base_image_model: str, device: str):
    """Load the attack-side CLIP text tower + projection. Matches the
    text-side load done by aligned_eval._build_clip_full_path so train-time
    candidate embedding = eval-time scorer embedding."""
    from transformers import CLIPModel, CLIPTokenizer
    clip = CLIPModel.from_pretrained(base_image_model).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(base_image_model)
    return {
        "text_encoder": clip.text_model,
        "tokenizer": tokenizer,
        "text_projection": clip.text_projection,
    }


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
    print(f">>> learned_reranker: device={device}", flush=True)

    shot_sizes = sorted(int(s) for s in args.shot_sizes.split(","))
    max_n = max(shot_sizes)

    # Canonical ids & V_attack & captions for the largest N (later N's slice in).
    train_ids = _read_canonical_ids(args.canonical_ids_dir, "train", limit=max_n)
    print(f">>> train_ids={len(train_ids)} (max_n={max_n})", flush=True)
    V_attack_full = _load_cached_embeddings(args.base_embeds_dir, "train", train_ids).to(device)
    print(f">>> V_attack={tuple(V_attack_full.shape)}", flush=True)
    captions_full = _load_captions_for_ids(
        args.train_token_path, train_ids, text_type=args.text_type,
    )

    # I2T (frozen).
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

    if args.decoder_arch is None:
        ckpt_peek = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
        decoder_arch = ckpt_peek.get("decoder_arch", "v1") if isinstance(ckpt_peek, dict) else "v1"
        del ckpt_peek
    else:
        decoder_arch = args.decoder_arch
    print(f">>> decoder_arch={decoder_arch}", flush=True)

    # CLIP text tower (attack-side, for candidate embedding).
    clip = _build_clip_text_tower(args.base_image_model, device)

    os.makedirs(args.output_dir, exist_ok=True)
    summary: Dict[str, Any] = {}
    for N in shot_sizes:
        actual_n = min(N, V_attack_full.shape[0])
        print(f"\n{'='*60}\n  N = {N}  (actual {actual_n} images)\n{'='*60}", flush=True)

        V_sub = V_attack_full[:actual_n]
        cap_sub = captions_full[:actual_n]

        t0 = time.time()
        pool = build_training_pool(
            V_attack=V_sub, captions=cap_sub, i2t_model=i2t,
            clip_text_encoder=clip["text_encoder"], clip_tokenizer=clip["tokenizer"],
            text_projection=clip["text_projection"],
            K=args.K, num_beams=args.num_beams,
            max_caption_length=args.max_caption_length,
            decoder_arch=decoder_arch, batch_size=args.gen_batch_size,
            repetition_penalty=args.repetition_penalty,
            length_penalty=args.length_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        gen_wall = time.time() - t0
        print(f"  [build_pool] done in {gen_wall:.1f}s, pool size = {pool['rouge_l'].shape[0]}",
              flush=True)

        # Diagnostic: distribution of ROUGE targets.
        r = pool["rouge_l"].cpu().numpy()
        print(f"  rouge_l: mean={r.mean():.3f}  median={np.median(r):.3f}  "
              f"std={r.std():.3f}  min={r.min():.3f}  max={r.max():.3f}",
              flush=True)

        t1 = time.time()
        model, history = train_reranker(
            pool, device=device,
            hidden=args.hidden, dropout=args.dropout,
            lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, max_epochs=args.max_epochs,
            patience=args.patience, val_frac=args.val_frac, seed=args.seed,
        )
        train_wall = time.time() - t1
        print(f"  [train] done in {train_wall:.1f}s", flush=True)

        save_path = os.path.join(args.output_dir, f"reranker_N{actual_n}.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "attack_dim": model.attack_dim,
            "text_dim": model.text_dim,
            "hidden": model.hidden,
            "dropout": model.dropout,
            "num_train_images": actual_n,
            "history": history,
            "rouge_stats": {
                "mean": float(r.mean()), "median": float(np.median(r)),
                "std": float(r.std()), "min": float(r.min()), "max": float(r.max()),
            },
            "config": {
                "K": args.K, "num_beams": args.num_beams,
                "max_caption_length": args.max_caption_length,
                "decoder_arch": decoder_arch,
                "base_image_model": args.base_image_model,
                "text_model": args.text_model,
                "base_checkpoint": args.base_checkpoint,
                "text_type": args.text_type,
                "lr": args.lr, "weight_decay": args.weight_decay,
                "batch_size": args.batch_size, "max_epochs": args.max_epochs,
                "patience": args.patience, "val_frac": args.val_frac,
                "seed": args.seed,
            },
            "gen_wall_s": gen_wall, "train_wall_s": train_wall,
        }, save_path)
        print(f"  Saved → {save_path}", flush=True)
        summary[str(actual_n)] = {
            "save_path": save_path,
            "final_val_mse": history[-1]["val_mse"] if history else None,
            "final_val_top1_acc": history[-1]["val_top1_acc"] if history else None,
            "best_val_mse": min(h["val_mse"] for h in history) if history else None,
            "gen_wall_s": gen_wall, "train_wall_s": train_wall,
            "rouge_stats": {
                "mean": float(r.mean()), "median": float(np.median(r)),
                "std": float(r.std()),
            },
        }

    summary_path = os.path.join(args.output_dir, "reranker_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary → {summary_path}", flush=True)


# =============================================================================
# Eval-time loader (used by aligned_eval.py)
# =============================================================================
def load_learned_reranker(path: str, device: str) -> LearnedReranker:
    bundle = torch.load(path, map_location=device, weights_only=False)
    model = LearnedReranker(
        attack_dim=bundle["attack_dim"], text_dim=bundle["text_dim"],
        hidden=bundle["hidden"], dropout=bundle["dropout"],
    ).to(device)
    model.load_state_dict(bundle["model_state_dict"])
    model.eval()
    return model


if __name__ == "__main__":
    main()
