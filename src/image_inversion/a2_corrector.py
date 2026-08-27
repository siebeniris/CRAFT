"""Approach 2 — learned corrector that refines A2's predictions.

Architecture parallels A2's `ImageToTextGenerator`, with an extra text-prefix
input carrying the current hypothesis. Three input variants control whether
a re-embedded hypothesis vector also conditions the model:

    v1            : (V_aligned,  hypothesis_text)
    v2_t5         : (V_aligned,  hypothesis_text,  T5_encoder(hyp_text) mean-pool)
    v2_clip       : (V_aligned,  hypothesis_text,  clip_text(hyp_text) normalized)

For non-shared-space victims (e.g., nvidia, gemini2), v2_clip is still well-
defined because V_aligned lives in the attack CLIP image space and the attack
CLIP text tower outputs in the same shared joint space.

Used at inference inside `eval_a2_corrector.py` with multi-step iteration:
    hyp_{k+1} = corrector.generate(V_aligned, hyp_k)
    stop when hyp_{k+1} == hyp_k.

Training:
    1. Load frozen A2 inverter (CrossImageAlignedInverter) for the (victim, N) pair.
    2. Precompute hypothesis_text[image_id] = A2.generate(V_aligned[image_id])
       for the N training images. Cache to disk so reruns skip step 2.
    3. Train an A2Corrector on (V_aligned, hyp_text) -> gold caption with
       standard seq2seq cross-entropy.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.inversion_utils import load_encoder_decoder_and_tokenizer, load_hf_clip_modules


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class A2Corrector(nn.Module):
    """Refines A2's text output conditioned on V_aligned + hypothesis_text.

    Encoder input layout (concatenated along seq dim, T5 hidden space):

        v1:        [SEP] [v_pseudo · N]                          [SEP] [hyp_tok · L]
        v2:        [SEP] [v_pseudo · N] [SEP] [h_pseudo · N]     [SEP] [hyp_tok · L]

    where N = num_repeat_tokens, L = current hypothesis length.

    `image_embed_dim` is the dim of V_aligned (attack image-embedding dim,
    typically 512 for CLIP-base or 768 for CLIP-large). For v2, `hyp_embed_dim`
    is the dim of the hypothesis re-embedding (T5 encoder hidden size for v2_t5,
    image_embed_dim for v2_clip).
    """

    def __init__(self,
                 text_model_name: str,
                 image_embed_dim: int,
                 variant: str = "v1",
                 hyp_embed_dim: Optional[int] = None,
                 max_length: int = 32,
                 num_repeat_tokens: int = 32,
                 checkpoint_path: Optional[str] = None,
                 device: Optional[str] = None):
        super().__init__()
        if variant not in {"v1", "v2_t5", "v2_clip"}:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.max_length = max_length
        self.num_repeat_tokens = num_repeat_tokens
        self.image_embed_dim = image_embed_dim

        self.encoder_decoder, self.tokenizer = load_encoder_decoder_and_tokenizer(
            text_model_name, self.device
        )
        self.decoder_hidden_dim = self.encoder_decoder.config.hidden_size

        # Freeze T5 encoder to mirror A2's training regime.
        for p in self.encoder_decoder.encoder.parameters():
            p.requires_grad = False
        self.encoder_decoder.encoder.eval()

        # MLP_image: V_aligned -> N pseudo-tokens of T5-hidden width.
        self.embedding_transform = nn.Sequential(
            nn.Linear(image_embed_dim, self.decoder_hidden_dim),
            nn.Dropout(0.2),
            nn.GELU(),
            nn.Linear(self.decoder_hidden_dim, self.decoder_hidden_dim * num_repeat_tokens),
        ).to(self.device)

        # MLP_hyp: optional, only for v2.
        if variant != "v1":
            if hyp_embed_dim is None:
                hyp_embed_dim = (
                    self.decoder_hidden_dim if variant == "v2_t5" else image_embed_dim
                )
            self.hyp_embed_dim = hyp_embed_dim
            self.hyp_embedding_transform = nn.Sequential(
                nn.Linear(hyp_embed_dim, self.decoder_hidden_dim),
                nn.Dropout(0.2),
                nn.GELU(),
                nn.Linear(self.decoder_hidden_dim, self.decoder_hidden_dim * num_repeat_tokens),
            ).to(self.device)
        else:
            self.hyp_embed_dim = None
            self.hyp_embedding_transform = None

        if checkpoint_path:
            self._load_checkpoint(checkpoint_path)

    def _load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        self.load_state_dict(state_dict, strict=False)
        print(f"[A2Corrector] loaded {path}")

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder_decoder.encoder.eval()  # keep frozen encoder in eval
        return self

    def _sep_embed(self, batch_size: int) -> torch.Tensor:
        sep_id = self.encoder_decoder.config.eos_token_id
        sep_tok = torch.full((batch_size, 1), sep_id, dtype=torch.long, device=self.device)
        return self.encoder_decoder.encoder.embed_tokens(sep_tok)  # [B, 1, H]

    def _build_encoder_input(self,
                             V_aligned: torch.Tensor,
                             hyp_input_ids: torch.Tensor,
                             hyp_attention_mask: torch.Tensor,
                             hyp_embedding: Optional[torch.Tensor]
                             ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = V_aligned.shape[0]
        N = self.num_repeat_tokens
        H = self.decoder_hidden_dim

        v_pseudo = self.embedding_transform(V_aligned).reshape(B, N, H)
        sep = self._sep_embed(B)
        hyp_tok_emb = self.encoder_decoder.encoder.embed_tokens(hyp_input_ids)

        if self.variant == "v1":
            inputs_embeds = torch.cat([sep, v_pseudo, sep, hyp_tok_emb], dim=1)
            mask_prefix = torch.ones(B, 1 + N + 1, device=self.device, dtype=torch.long)
        else:
            assert hyp_embedding is not None, f"variant={self.variant} requires hyp_embedding"
            h_pseudo = self.hyp_embedding_transform(hyp_embedding).reshape(B, N, H)
            inputs_embeds = torch.cat([sep, v_pseudo, sep, h_pseudo, sep, hyp_tok_emb], dim=1)
            mask_prefix = torch.ones(B, 1 + N + 1 + N + 1, device=self.device, dtype=torch.long)

        attention_mask = torch.cat([mask_prefix, hyp_attention_mask], dim=1)
        return inputs_embeds, attention_mask

    def forward(self,
                V_aligned: torch.Tensor,
                hyp_input_ids: torch.Tensor,
                hyp_attention_mask: torch.Tensor,
                labels: torch.Tensor,
                hyp_embedding: Optional[torch.Tensor] = None):
        inputs_embeds, attention_mask = self._build_encoder_input(
            V_aligned, hyp_input_ids, hyp_attention_mask, hyp_embedding
        )
        return self.encoder_decoder(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )

    @torch.no_grad()
    def generate(self,
                 V_aligned: torch.Tensor,
                 hyp_input_ids: torch.Tensor,
                 hyp_attention_mask: torch.Tensor,
                 hyp_embedding: Optional[torch.Tensor] = None,
                 num_beams: int = 3,
                 repetition_penalty: float = 2.0,
                 length_penalty: float = 2.0):
        inputs_embeds, attention_mask = self._build_encoder_input(
            V_aligned, hyp_input_ids, hyp_attention_mask, hyp_embedding
        )
        return self.encoder_decoder.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_length=self.max_length,
            num_beams=num_beams,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            early_stopping=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )


# ---------------------------------------------------------------------------
# Hypothesis re-embedding helpers
# ---------------------------------------------------------------------------

class HypothesisEmbedder:
    """Encodes text strings into the embedding space the corrector expects."""

    def __init__(self, variant: str, corrector: A2Corrector,
                 clip_text_modules: Optional[Dict] = None):
        self.variant = variant
        self.corrector = corrector
        self.device = corrector.device
        if variant == "v2_clip":
            assert clip_text_modules is not None, (
                "v2_clip needs {clip_text_encoder, clip_tokenizer, text_projection}"
            )
            self.clip_text_encoder = clip_text_modules["clip_text_encoder"]
            self.clip_tokenizer = clip_text_modules["clip_tokenizer"]
            self.text_projection = clip_text_modules["text_projection"]

    @torch.no_grad()
    def encode(self, texts: List[str]) -> Optional[torch.Tensor]:
        if self.variant == "v1":
            return None
        if self.variant == "v2_t5":
            enc = self.corrector.encoder_decoder.encoder
            toks = self.corrector.tokenizer(
                texts, padding="max_length", truncation=True,
                max_length=self.corrector.max_length, return_tensors="pt"
            ).to(self.device)
            out = enc(input_ids=toks["input_ids"], attention_mask=toks["attention_mask"])
            # Mean-pool over valid tokens.
            mask = toks["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            return pooled  # [B, H]
        # v2_clip
        toks = self.clip_tokenizer(
            texts, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        out = self.clip_text_encoder(input_ids=toks["input_ids"],
                                     attention_mask=toks["attention_mask"])
        feats = self.text_projection(out.pooler_output)
        return F.normalize(feats, p=2, dim=1)  # [B, D_attack]


# ---------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------

class CorrectorTrainDataset(Dataset):
    """(V_aligned, hyp_text, gold_caption) triples for corrector training.

    Embeddings are read from a precomputed cache so we don't reload images.
    Hypotheses are produced once by the frozen A2 inverter (see
    `precompute_hypotheses`).
    """

    def __init__(self,
                 image_ids: List[str],
                 V_aligned: torch.Tensor,          # [N, D_attack]
                 hypotheses: Dict[str, str],
                 captions_dict: Dict[str, dict],
                 tokenizer,
                 max_length: int):
        assert V_aligned.shape[0] == len(image_ids)
        self.image_ids = image_ids
        self.V_aligned = V_aligned.cpu()
        self.hypotheses = hypotheses
        self.captions_dict = captions_dict
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        iid = self.image_ids[idx]
        v = self.V_aligned[idx]
        hyp = self.hypotheses.get(iid, "")
        entry = self.captions_dict.get(str(iid)) or self.captions_dict.get(int(iid)) or {}
        caps = entry.get("caption") if isinstance(entry, dict) else entry
        if isinstance(caps, list) and caps:
            label = caps[0]
        elif isinstance(caps, str):
            label = caps
        else:
            label = ""

        hyp_enc = self.tokenizer(
            hyp, padding="max_length", truncation=True,
            max_length=self.max_length, return_tensors="pt"
        )
        lbl_enc = self.tokenizer(
            label, padding="max_length", truncation=True,
            max_length=self.max_length, return_tensors="pt"
        )
        label_ids = lbl_enc["input_ids"].squeeze(0)
        # Ignore pad in loss.
        label_ids = label_ids.masked_fill(label_ids == self.tokenizer.pad_token_id, -100)
        return {
            "V_aligned": v,
            "hyp_input_ids": hyp_enc["input_ids"].squeeze(0),
            "hyp_attention_mask": hyp_enc["attention_mask"].squeeze(0),
            "labels": label_ids,
            "hyp_text": hyp,
        }


def _collate(batch: List[dict]) -> dict:
    out = {}
    for k in ["V_aligned", "hyp_input_ids", "hyp_attention_mask", "labels"]:
        out[k] = torch.stack([b[k] for b in batch])
    out["hyp_texts"] = [b["hyp_text"] for b in batch]
    return out


# ---------------------------------------------------------------------------
# Precompute hypotheses (run A2 inverter once per training image)
# ---------------------------------------------------------------------------

@torch.no_grad()
def precompute_hypotheses(image_ids: List[str],
                          V_aligned: torch.Tensor,
                          a2_inverter,
                          batch_size: int,
                          cache_path: Optional[str] = None) -> Dict[str, str]:
    """Runs A2 inverter on V_aligned for each image; returns {image_id: text}.

    Loads/saves a JSON cache so reruns skip the generation pass.
    `a2_inverter` must expose a callable that takes [B, D] V_aligned and
    returns a list[str] of decoded captions of length B.
    """
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        if all(str(iid) in cached for iid in image_ids):
            print(f"[precompute_hypotheses] reusing cache {cache_path}")
            return {str(iid): cached[str(iid)] for iid in image_ids}

    hypotheses: Dict[str, str] = {}
    for start in tqdm(range(0, len(image_ids), batch_size),
                      desc="A2 inverter hypotheses"):
        ids_b = image_ids[start: start + batch_size]
        v_b = V_aligned[start: start + batch_size].to(a2_inverter.device)
        texts = a2_inverter(v_b)
        for iid, t in zip(ids_b, texts):
            hypotheses[str(iid)] = t

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(hypotheses, f, indent=2)
        print(f"[precompute_hypotheses] saved {cache_path}")
    return hypotheses


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_corrector(corrector: A2Corrector,
                    hyp_embedder: HypothesisEmbedder,
                    train_dataset: CorrectorTrainDataset,
                    val_dataset: Optional[CorrectorTrainDataset],
                    output_dir: str,
                    batch_size: int = 16,
                    learning_rate: float = 1e-4,
                    num_epochs: int = 20,
                    log_every: int = 50):
    os.makedirs(output_dir, exist_ok=True)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate)
        if val_dataset is not None else None
    )

    params = [p for p in corrector.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate)
    best_val = float("inf")

    for epoch in range(1, num_epochs + 1):
        corrector.train()
        running, count = 0.0, 0
        for step, batch in enumerate(train_loader):
            V = batch["V_aligned"].to(corrector.device)
            hyp_ids = batch["hyp_input_ids"].to(corrector.device)
            hyp_mask = batch["hyp_attention_mask"].to(corrector.device)
            labels = batch["labels"].to(corrector.device)
            hyp_emb = hyp_embedder.encode(batch["hyp_texts"])
            if hyp_emb is not None:
                hyp_emb = hyp_emb.to(corrector.device)

            out = corrector(
                V_aligned=V,
                hyp_input_ids=hyp_ids,
                hyp_attention_mask=hyp_mask,
                hyp_embedding=hyp_emb,
                labels=labels,
            )
            loss = out.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running += loss.item() * V.shape[0]
            count += V.shape[0]
            if step % log_every == 0:
                print(f"epoch {epoch} step {step}: loss={loss.item():.4f}")
        train_loss = running / max(count, 1)
        print(f"epoch {epoch} TRAIN loss={train_loss:.4f}")

        if val_loader is not None:
            corrector.eval()
            with torch.no_grad():
                running, count = 0.0, 0
                for batch in val_loader:
                    V = batch["V_aligned"].to(corrector.device)
                    hyp_ids = batch["hyp_input_ids"].to(corrector.device)
                    hyp_mask = batch["hyp_attention_mask"].to(corrector.device)
                    labels = batch["labels"].to(corrector.device)
                    hyp_emb = hyp_embedder.encode(batch["hyp_texts"])
                    if hyp_emb is not None:
                        hyp_emb = hyp_emb.to(corrector.device)
                    out = corrector(
                        V_aligned=V,
                        hyp_input_ids=hyp_ids,
                        hyp_attention_mask=hyp_mask,
                        hyp_embedding=hyp_emb,
                        labels=labels,
                    )
                    running += out.loss.item() * V.shape[0]
                    count += V.shape[0]
                val_loss = running / max(count, 1)
                print(f"epoch {epoch} VAL   loss={val_loss:.4f}")
                if val_loss < best_val:
                    best_val = val_loss
                    ckpt_path = os.path.join(output_dir, "corrector_best.pt")
                    torch.save({
                        "model_state_dict": corrector.state_dict(),
                        "variant": corrector.variant,
                        "image_embed_dim": corrector.image_embed_dim,
                        "hyp_embed_dim": corrector.hyp_embed_dim,
                        "num_repeat_tokens": corrector.num_repeat_tokens,
                        "max_length": corrector.max_length,
                        "epoch": epoch,
                        "val_loss": val_loss,
                    }, ckpt_path)
                    print(f"  saved {ckpt_path} (val_loss={val_loss:.4f})")

    # Always save the final epoch.
    final_path = os.path.join(output_dir, "corrector_final.pt")
    torch.save({
        "model_state_dict": corrector.state_dict(),
        "variant": corrector.variant,
        "image_embed_dim": corrector.image_embed_dim,
        "hyp_embed_dim": corrector.hyp_embed_dim,
        "num_repeat_tokens": corrector.num_repeat_tokens,
        "max_length": corrector.max_length,
    }, final_path)
    print(f"saved {final_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_a2_inverter_callable(args, device):
    """Builds a callable: V_aligned [B, D] -> list[str] using A2's frozen inverter."""
    from src.image_inversion.aligned_eval import CrossImageAlignedInverter

    inverter = CrossImageAlignedInverter(
        new_image_model_name=args.new_image_model_name,
        base_image_model_name=args.base_image_model_name,
        text_model_name=args.text_model_name,
        alignment_path=args.alignment_path,
        base_checkpoint_path=args.base_checkpoint_path,
        max_length=args.max_length,
        decoder_arch=args.decoder_arch,
        new_embeds_dir=args.new_embeds_dir,
        cache_split="train",
    )
    inverter.eval()

    def call(v_aligned: torch.Tensor) -> List[str]:
        # Bypass image encoding: feed V_aligned directly through base_model decoder.
        # CrossImageAlignedInverter pipes V_aligned via base_model.embedding_transform.
        v = v_aligned.to(inverter.device)
        with torch.no_grad():
            transformed = inverter.base_model.embedding_transform(v)
            transformed = transformed.reshape(
                v.shape[0], inverter.base_model.num_repeat_tokens,
                inverter.base_model.decoder_hidden_dim,
            )
            attn = torch.ones(transformed.shape[:2], device=inverter.device)
            ids = inverter.base_model.encoder_decoder.generate(
                inputs_embeds=transformed,
                attention_mask=attn,
                max_length=inverter.max_length,
                num_beams=3,
                repetition_penalty=2.0,
                length_penalty=2.0,
                early_stopping=True,
                pad_token_id=inverter.base_model.tokenizer.pad_token_id,
                eos_token_id=inverter.base_model.tokenizer.eos_token_id,
            )
        return inverter.base_model.tokenizer.batch_decode(ids, skip_special_tokens=True)

    return call, inverter


def _load_V_aligned(embed_npy: str, ids_path: str, alignment_path: str,
                    device: torch.device) -> Tuple[List[str], torch.Tensor]:
    V_victim = torch.from_numpy(np.load(embed_npy)).float()
    with open(ids_path) as f:
        ids = json.load(f)
    W = torch.load(alignment_path, map_location="cpu", weights_only=False)["W"]
    V_aligned = V_victim @ W
    V_aligned = F.normalize(V_aligned, p=2, dim=1)
    return [str(i) for i in ids], V_aligned


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["v1", "v2_t5", "v2_clip"], default="v1")
    p.add_argument("--text_model_name", required=True,
                   help="HF id of the T5/flan-t5 text model (matches A2's text model).")
    p.add_argument("--base_image_model_name", required=True,
                   help="HF id of the attack CLIP (for text tower in v2_clip + A2 inverter).")
    p.add_argument("--new_image_model_name", default=None,
                   help="HF id of victim CLIP (for stand-in text tower if not loadable).")
    p.add_argument("--alignment_path", required=True, help="Path to W .pt")
    p.add_argument("--base_checkpoint_path", required=True,
                   help="Frozen A2 inverter ckpt (used to seed hypotheses)")
    p.add_argument("--new_embeds_dir", required=True,
                   help="Victim embedding root, e.g. data/coco2014captions/embeds/victim_embeddings/<v>")
    p.add_argument("--train_embed_npy", required=True)
    p.add_argument("--train_ids_path", required=True)
    p.add_argument("--train_captions_path", required=True)
    p.add_argument("--val_embed_npy", default=None)
    p.add_argument("--val_ids_path", default=None)
    p.add_argument("--val_captions_path", default=None)
    p.add_argument("--max_train_samples", type=int, default=-1,
                   help="Cap on training images (matches the few-shot N of the inverter).")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--hypothesis_cache", default=None,
                   help="JSON cache of {image_id: hyp_text}. Defaults to <output_dir>/hyp_train.json")
    p.add_argument("--max_length", type=int, default=32)
    p.add_argument("--num_repeat_tokens", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--num_epochs", type=int, default=20)
    p.add_argument("--decoder_arch", default="v1",
                   help="A2 inverter decoder arch (v1 or v2). Must match base_checkpoint_path.")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Load V_aligned -----------------------------------------------------
    train_ids, V_train = _load_V_aligned(
        args.train_embed_npy, args.train_ids_path, args.alignment_path, device
    )
    if args.max_train_samples > 0:
        train_ids = train_ids[: args.max_train_samples]
        V_train = V_train[: args.max_train_samples]
    print(f"train: {len(train_ids)} images, V_aligned shape {tuple(V_train.shape)}")

    val_ids, V_val = (None, None)
    if args.val_embed_npy and args.val_ids_path:
        val_ids, V_val = _load_V_aligned(
            args.val_embed_npy, args.val_ids_path, args.alignment_path, device
        )
        print(f"val:   {len(val_ids)} images, V_aligned shape {tuple(V_val.shape)}")

    # ---- Build frozen A2 inverter ------------------------------------------
    print("Building frozen A2 inverter for hypothesis seeding...")
    a2_call, a2_inverter = _build_a2_inverter_callable(args, device)
    image_embed_dim = a2_inverter.base_model.image_embed_dim
    text_model_name = args.text_model_name
    print(f"A2 inverter ready. image_embed_dim={image_embed_dim}")

    # ---- Precompute hypotheses ---------------------------------------------
    hyp_cache = args.hypothesis_cache or os.path.join(args.output_dir, "hyp_train.json")
    train_hyps = precompute_hypotheses(
        train_ids, V_train, a2_inverter=type("X", (), {
            "device": a2_inverter.device, "__call__": lambda self, v: a2_call(v)
        })(), batch_size=args.batch_size, cache_path=hyp_cache,
    )
    val_hyps = None
    if V_val is not None:
        val_cache = os.path.join(args.output_dir, "hyp_val.json")
        val_hyps = precompute_hypotheses(
            val_ids, V_val, a2_inverter=type("X", (), {
                "device": a2_inverter.device, "__call__": lambda self, v: a2_call(v)
            })(), batch_size=args.batch_size, cache_path=val_cache,
        )

    # ---- Free the inverter --------------------------------------------------
    del a2_inverter, a2_call
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- Build corrector ----------------------------------------------------
    corrector = A2Corrector(
        text_model_name=text_model_name,
        image_embed_dim=image_embed_dim,
        variant=args.variant,
        max_length=args.max_length,
        num_repeat_tokens=args.num_repeat_tokens,
        device=device,
    )

    # Hypothesis embedder (needed at train + inference for v2).
    clip_modules = None
    if args.variant == "v2_clip":
        clip = load_hf_clip_modules(args.base_image_model_name, device)
        clip_modules = {
            "clip_text_encoder": clip[1],
            "clip_tokenizer": clip[2],
            "text_projection": clip[5],
        }
        for m in [clip_modules["clip_text_encoder"], clip_modules["text_projection"]]:
            for p_ in m.parameters():
                p_.requires_grad = False
    hyp_embedder = HypothesisEmbedder(args.variant, corrector, clip_modules)

    # ---- Datasets -----------------------------------------------------------
    with open(args.train_captions_path) as f:
        train_caps = json.load(f)
    train_dataset = CorrectorTrainDataset(
        train_ids, V_train, train_hyps, train_caps, corrector.tokenizer, args.max_length
    )
    val_dataset = None
    if V_val is not None:
        with open(args.val_captions_path) as f:
            val_caps = json.load(f)
        val_dataset = CorrectorTrainDataset(
            val_ids, V_val, val_hyps, val_caps, corrector.tokenizer, args.max_length
        )

    # ---- Train --------------------------------------------------------------
    train_corrector(
        corrector, hyp_embedder, train_dataset, val_dataset,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
    )


if __name__ == "__main__":
    main()
