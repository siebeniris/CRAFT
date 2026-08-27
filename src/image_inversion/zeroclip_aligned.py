"""ZeroCLIP-style decoding from an aligned image embedding (Approach 3).

This module is the decoder side of Approach 3. It consumes an aligned
embedding produced upstream by the Approach 2 alignment matrix W
(`x_aligned = x_new @ W`), but does *not* share A2's trained I2T head —
it decodes with a frozen GPT-2 + PPLM-style iterative context shift.

Adapted from `zerocap/model/ZeroCLIP.py`. Differences:

  - The "image feature" the decoder is steered toward is the *aligned*
    embedding x_aligned = W @ x_new (or x_new @ W, depending on shape), in
    the base CLIP joint space. The caller computes it upstream via the
    Approach 2 alignment matrix; this module never sees raw pixels.

  - Candidate-text encoding uses HuggingFace `CLIPModel` (matching the
    rest of this repo) instead of the OpenAI `clip` package. The CLIP
    name passed in must be the *base* model used to fit W (i.e. the
    same joint space as `x_aligned`); otherwise the inner product
    `x_aligned @ text_features.T` is meaningless.

  - GPT-2 decoder is frozen. Decoding is beam-search with PPLM-style
    iterative steering (`num_iterations` per token), driven by:
        loss = clip_scale * CE(lm_probs, softmax(x_aligned @ text_feats / T))
             + ce_scale  * KL(shifted || unshifted)

  - **Cache-free PPLM**: unlike the original ZeroCLIP, we do *not* shift
    `past_key_values`. Instead, we add a learnable delta to the LM's input
    embeddings and replay the full prefix every iteration. This is a few
    times slower but sidesteps the HF `Cache` / `DynamicCache` abstraction
    introduced in transformers >= 4.36, which silently breaks gradient
    flow through the legacy-tuple `past_key_values` API.

The class API mirrors ZeroCLIP's `run(image_features, cond_text, beam_size)`
so it can plug into the existing pipeline scaffolding with minimal glue.
"""

from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.gpt2 import GPT2LMHeadModel, GPT2Tokenizer

from src.inversion_utils import load_hf_clip_modules


class AlignedZeroCLIPGenerator:
    """ZeroCLIP decoder driven by an aligned image embedding.

    Workflow:
        gen = AlignedZeroCLIPGenerator(base_clip_name="openai/clip-vit-base-patch32")
        # x_aligned: (1, D) tensor in base CLIP joint space, L2-normalized.
        captions = gen.run(x_aligned, cond_text="Image of a", beam_size=5)
    """

    def __init__(
        self,
        base_clip_name: str = "openai/clip-vit-base-patch32",
        lm_model: str = "gpt2-medium",
        forbidden_tokens_file_path: Optional[str] = None,
        target_seq_length: int = 15,
        reset_context_delta: bool = True,
        num_iterations: int = 5,
        clip_loss_temperature: float = 0.01,
        clip_scale: float = 1.0,
        ce_scale: float = 0.2,
        stepsize: float = 0.3,
        grad_norm_factor: float = 0.9,
        fusion_factor: float = 0.99,
        repetition_penalty: float = 1.0,
        end_token: str = ".",
        end_factor: float = 1.01,
        forbidden_factor: float = 20.0,
        top_size: int = 512,
        seed: int = 0,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        torch.manual_seed(seed)
        np.random.seed(seed)

        # ---- GPT-2 (frozen) -------------------------------------------------
        self.lm_tokenizer = GPT2Tokenizer.from_pretrained(lm_model)
        self.lm_model = GPT2LMHeadModel.from_pretrained(lm_model, output_hidden_states=True)
        self.lm_model.to(self.device).eval()
        for p in self.lm_model.parameters():
            p.requires_grad = False
        self.context_prefix = self.lm_tokenizer.bos_token or ""

        # ---- HF CLIP (text side only — aligned img emb is supplied) ---------
        # We reuse the repo's loader so the joint-space convention matches
        # whatever produced the alignment W.
        (_clip_vit, self.clip_text_encoder,
         self.clip_tokenizer, _img_processor,
         _visual_projection, self.text_projection) = load_hf_clip_modules(
            base_clip_name, device=str(self.device)
        )
        self.clip_text_encoder.eval()
        for p in self.clip_text_encoder.parameters():
            p.requires_grad = False
        for p in self.text_projection.parameters():
            p.requires_grad = False

        # CLIP text input length cap (HF default is 77 for openai/clip-*).
        self.clip_max_len = getattr(
            getattr(self.clip_text_encoder, "config", None), "max_position_embeddings", 77
        )

        # ---- Forbidden tokens (optional) -----------------------------------
        if forbidden_tokens_file_path and os.path.exists(forbidden_tokens_file_path):
            self.forbidden_tokens = np.load(forbidden_tokens_file_path)
        else:
            self.forbidden_tokens = np.array([], dtype=np.int64)

        # ---- Decoding knobs -------------------------------------------------
        self.target_seq_length = target_seq_length
        self.reset_context_delta = reset_context_delta
        self.num_iterations = num_iterations
        self.clip_loss_temperature = clip_loss_temperature
        self.clip_scale = clip_scale
        self.ce_scale = ce_scale
        self.stepsize = stepsize
        self.grad_norm_factor = grad_norm_factor
        self.fusion_factor = fusion_factor
        self.repetition_penalty = repetition_penalty
        self.end_token = self.lm_tokenizer.encode(end_token)[0]
        self.end_factor = end_factor
        self.ef_idx = 1
        self.forbidden_factor = forbidden_factor
        # Number of top LM next-token candidates whose CLIP-encoded continuations
        # define the per-step soft target. Dominates wall time: each PPLM
        # iteration encodes top_size × beam_size texts through CLIP.
        self.top_size = int(top_size)

        # Set by run(); used inside clip_loss.
        self.image_features: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ utils
    def _normalize_aligned_emb(self, x: torch.Tensor) -> torch.Tensor:
        """Accept (D,) or (1, D); return (1, D) L2-normalized on `self.device`."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        elif x.dim() != 2 or x.shape[0] != 1:
            raise ValueError(
                f"aligned image embedding must be (D,) or (1, D); got {tuple(x.shape)}"
            )
        x = x.to(self.device).float()
        return F.normalize(x, p=2, dim=-1)

    def get_txt_features(self, texts: List[str]) -> torch.Tensor:
        """Encode candidate continuations into the CLIP joint space."""
        enc = self.clip_tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.clip_max_len,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            out = self.clip_text_encoder(
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask"),
            )
            pooled = out.pooler_output
            text_features = self.text_projection(pooled)
            text_features = F.normalize(text_features, p=2, dim=-1)
        return text_features.detach()

    # ------------------------------------------------------------------- main
    def run(self, aligned_image_emb: torch.Tensor, cond_text: str, beam_size: int) -> List[str]:
        self.image_features = self._normalize_aligned_emb(aligned_image_emb)

        context_tokens = self.lm_tokenizer.encode(self.context_prefix + cond_text)
        _, output_text = self.generate_text(context_tokens, beam_size)
        return output_text

    # ----------------------------------------------------------- beam decoding
    def generate_text(self, context_tokens, beam_size):
        context_tokens = torch.tensor(context_tokens, device=self.device, dtype=torch.long).unsqueeze(0)

        gen_tokens = None
        scores = None
        seq_lengths = torch.ones(beam_size, device=self.device)
        is_stopped = torch.zeros(beam_size, device=self.device, dtype=torch.bool)

        for i in range(self.target_seq_length):
            probs = self.get_next_probs(i, context_tokens)
            logits = probs.log()

            if scores is None:
                scores, next_tokens = logits.topk(beam_size, -1)
                context_tokens = context_tokens.expand(beam_size, *context_tokens.shape[1:])
                next_tokens, scores = next_tokens.permute(1, 0), scores.squeeze(0)
                if gen_tokens is None:
                    gen_tokens = next_tokens
                else:
                    gen_tokens = gen_tokens.expand(beam_size, *gen_tokens.shape[1:])
                    gen_tokens = torch.cat((gen_tokens, next_tokens), dim=1)
            else:
                logits[is_stopped] = -float(np.inf)
                logits[is_stopped, 0] = 0
                scores_sum = scores[:, None] + logits
                seq_lengths[~is_stopped] += 1
                scores_sum_average = scores_sum / seq_lengths[:, None]
                scores_sum_average, next_tokens = scores_sum_average.view(-1).topk(beam_size, -1)
                next_tokens_source = next_tokens // scores_sum.shape[1]
                seq_lengths = seq_lengths[next_tokens_source]
                next_tokens = next_tokens % scores_sum.shape[1]
                next_tokens = next_tokens.unsqueeze(1)
                gen_tokens = gen_tokens[next_tokens_source]
                gen_tokens = torch.cat((gen_tokens, next_tokens), dim=-1)
                context_tokens = context_tokens[next_tokens_source]
                scores = scores_sum_average * seq_lengths
                is_stopped = is_stopped[next_tokens_source]

            context_tokens = torch.cat((context_tokens, next_tokens), dim=1)
            is_stopped = is_stopped + next_tokens.eq(self.end_token).squeeze()

            if is_stopped.all():
                break

        scores = scores / seq_lengths
        output_list = gen_tokens.cpu().numpy()
        output_texts = [
            self.lm_tokenizer.decode(output[: int(length)])
            for output, length in zip(output_list, seq_lengths)
        ]
        order = scores.argsort(descending=True)
        output_texts = [output_texts[i] for i in order]
        return context_tokens, output_texts

    # --------------------------------------------------- next-token machinery
    def get_next_probs(self, i, context_tokens):
        """PPLM next-token distribution, **cache-free**.

        We replay the full prompt through the LM each PPLM iteration with a
        differentiable additive delta on the input embeddings. This sidesteps
        HF's `Cache` / `past_key_values` machinery entirely — gradient flows
        cleanly from the loss back to `delta` via `inputs_embeds` regardless
        of transformers version. ~3-4x slower per token than the cached
        variant but guaranteed correct.
        """
        # Unsteered baseline (used for the fluency loss target and for the
        # final fusion of shifted vs unshifted probs).
        with torch.no_grad():
            logits_before_shift = self.lm_model(
                context_tokens, use_cache=False
            )["logits"][:, -1, :]
        probs_before_shift = F.softmax(logits_before_shift, dim=-1)

        # PPLM iterative shift, or no-op if disabled.
        if self.num_iterations > 0 and context_tokens.size(1) > 1:
            logits = self._shifted_logits_replay(context_tokens, probs_before_shift, i)
        else:
            logits = logits_before_shift.clone()

        logits = self.update_special_tokens_logits(context_tokens, i, logits)

        probs = F.softmax(logits, dim=-1)
        probs = (probs ** self.fusion_factor) * (probs_before_shift ** (1 - self.fusion_factor))
        probs = probs / probs.sum()
        return probs

    def _shifted_logits_replay(self, context_tokens, probs_before_shift, i):
        """Cache-free PPLM steering.

        Algorithm (per token step):
            base_embeds = wte(context_tokens) + wpe(positions)   # detached
            delta       = zeros_like(base_embeds)                # leaf, requires_grad
            for _ in num_iterations:
                shifted = base_embeds + delta
                logits  = lm(inputs_embeds=shifted).logits[:, -1, :]
                loss    = clip_scale * CE(softmax(logits), CLIP_target)
                        + ce_scale  * KL(softmax(logits) || probs_before_shift)
                delta  -= stepsize * normalized_grad(delta)
            return lm(inputs_embeds=base_embeds + delta).logits[:, -1, :]

        Per-beam gradient normalization mirrors the original ZeroCLIP step rule.
        """
        wte = self.lm_model.transformer.wte
        with torch.no_grad():
            base_embeds = wte(context_tokens).detach()              # (B, T, D)
        delta = torch.zeros_like(base_embeds)                       # (B, T, D)

        # One-shot debug print on the first PPLM iter of the first step so
        # we can verify gradient flow without log spam.
        debug_first = (i == 0 and not getattr(self, "_debug_grad_reported", False))

        for it_idx in range(self.num_iterations):
            delta_iter = delta.detach().requires_grad_(True)
            shifted = base_embeds + delta_iter
            logits = self.lm_model(
                inputs_embeds=shifted, use_cache=False
            )["logits"][:, -1, :]
            probs = F.softmax(logits, dim=-1)

            clip_loss, _ = self.clip_loss(probs, context_tokens)
            ce_loss = self.ce_scale * (
                (probs * probs.log()) - (probs * probs_before_shift.log())
            ).sum(-1)
            loss = self.clip_scale * clip_loss + ce_loss.sum()
            loss.backward()

            if debug_first and it_idx == 0:
                g = delta_iter.grad
                total = float(g.detach().norm().item()) if g is not None else 0.0
                print(
                    f"[DEBUG replay] image_features.norm={float(self.image_features.norm()):.4f} "
                    f"clip_loss={float(clip_loss):.4f} ce_loss={float(ce_loss.sum()):.4f} "
                    f"any_grad_set={g is not None} total_grad_norm={total:.6e}",
                    flush=True,
                )
                self._debug_grad_reported = True

            with torch.no_grad():
                g = delta_iter.grad                                 # (B, T, D)
                # Per-beam grad normalization, matching the original step rule
                # (norm computed over the (T, D) slice of each beam).
                per_beam_norm = g.flatten(1).norm(dim=1) + 1e-15    # (B,)
                normalized = g / (per_beam_norm.view(-1, 1, 1) ** self.grad_norm_factor)
                delta = (delta - self.stepsize * normalized).detach()

        # Final forward with the optimized delta.
        with torch.no_grad():
            final_embeds = base_embeds + delta
            final_logits = self.lm_model(
                inputs_embeds=final_embeds, use_cache=False
            )["logits"][:, -1, :]
        return final_logits

    def update_special_tokens_logits(self, context_tokens, i, logits):
        for beam_id in range(context_tokens.shape[0]):
            for token_idx in set(context_tokens[beam_id][-4:].tolist()):
                factor = self.repetition_penalty if logits[beam_id, token_idx] > 0 else (1 / self.repetition_penalty)
                logits[beam_id, token_idx] /= factor

            if i >= self.ef_idx:
                factor = self.end_factor if logits[beam_id, self.end_token] > 0 else (1 / self.end_factor)
                logits[beam_id, self.end_token] *= factor
            if i == 0:
                start_factor = 1.6
                factor = start_factor if logits[beam_id, self.end_token] > 0 else (1 / start_factor)
                logits[beam_id, self.end_token] /= factor

            for token_idx in self.forbidden_tokens:
                factor = self.forbidden_factor if logits[beam_id, token_idx] > 0 else (1 / self.forbidden_factor)
                logits[beam_id, token_idx] /= factor

        return logits

    # ------------------------------------------------------------- CLIP loss
    def clip_loss(self, probs, context_tokens):
        # Soft target distribution over the LM vocab, derived from CLIP
        # similarity between the aligned image embedding and the CLIP text
        # encoding of "<prefix><candidate token>" for each top-K next token.
        _, top_indices = probs.topk(self.top_size, -1)

        prefix_texts = [
            self.lm_tokenizer.decode(x).replace(self.lm_tokenizer.bos_token or "", "")
            for x in context_tokens
        ]

        clip_loss = 0
        losses = []
        for idx_p in range(probs.shape[0]):
            prefix_text = prefix_texts[idx_p]
            top_texts = [prefix_text + self.lm_tokenizer.decode(x) for x in top_indices[idx_p]]
            text_features = self.get_txt_features(top_texts)

            with torch.no_grad():
                similarities = self.image_features @ text_features.T
                target_probs = F.softmax(
                    similarities / self.clip_loss_temperature, dim=-1
                ).detach().to(torch.float32)

            target = torch.zeros_like(probs[idx_p])
            target[top_indices[idx_p]] = target_probs[0]
            target = target.unsqueeze(0)
            cur = torch.sum(-(target * torch.log(probs[idx_p:idx_p + 1])))
            clip_loss = clip_loss + cur
            losses.append(cur)

        return clip_loss, losses


__all__ = ["AlignedZeroCLIPGenerator"]