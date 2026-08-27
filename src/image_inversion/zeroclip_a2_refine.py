"""ZeroCLIP-style iterative optimization for Approach 2.

This is *not* a separate approach — it's a new decoding pipeline for A2 that
augments A2's trained T5 I2T decoder with PPLM-style iterative steering.
The trained decoder, the alignment matrix W, and the rest of A2 stay
unchanged; we just add a per-image gradient correction on `V_aligned`
before the final beam decode.

Algorithm (per image)
---------------------
    V_aligned = V @ W                           # original alignment, frozen target
    candidates_K = a2.generate(V_aligned, num_beams=K, num_return_sequences=K)
    clip_scores  = cos(text_proj(clip_text(candidates_K)), V_aligned)   # (K,)
    delta = 0
    for _ in num_iterations:
        delta_iter = delta.detach().requires_grad_(True)
        z          = normalize(V_aligned + delta_iter)
        log_P_K    = teacher_forced_log_prob(z, candidates_K)            # (K,) — grad on z
        loss       = -(clip_scores.detach() * log_P_K).sum()             # REINFORCE-style
        loss.backward()
        delta -= stepsize * normalize(delta_iter.grad)
    return a2.generate(normalize(V_aligned + delta), num_beams=K)[0]

Why REINFORCE-style instead of pure PPLM
----------------------------------------
A2's pipeline is encoder-decoder T5; the natural gradient signal would have
to flow through discrete token decoding to score CLIP similarity, which
breaks autograd. We avoid this by:

  1. Generating K candidate captions once (no grad).
  2. Scoring each with CLIP (no grad) → fixed `clip_scores`.
  3. In the inner PPLM loop, computing `log P(candidate_k | shifted_V)` via
     teacher forcing — this is fully differentiable w.r.t. `shifted_V`.
  4. Maximizing the CLIP-score-weighted log-likelihood.

This is the policy-gradient variant of "iterative refinement on V_aligned":
push V toward producing whichever of the K candidates CLIP rates highest.

Interference: none. We import A2's `ImageToTextGenerator` and a few HF CLIP
pieces, and read but never write their parameters. No edits to
aligned_eval.py, eval_aligned.py, or compute_image_alignment.py.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


class A2PPLMRefiner:
    """Iterative ZeroCLIP-style refinement of `V_aligned` for A2's T5 decoder.

    Construction is cheap; reuse one refiner across many images. Call
    `refine(V_aligned)` per image.
    """

    def __init__(
        self,
        base_model,                       # ImageToTextGenerator
        clip_text_encoder,                # HF CLIP text encoder (base CLIP, joint space of V_aligned)
        clip_tokenizer,
        text_projection,                  # CLIP text-side projection into joint space
        num_iterations: int = 5,
        num_candidates: int = 5,
        stepsize: float = 0.3,
        target_seq_length: int = 32,
        num_beams_initial: int = 5,
        num_beams_final: int = 5,
        regenerate_each_iter: bool = False,
        repetition_penalty: float = 2.0,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.base_model = base_model
        self.tokenizer = base_model.tokenizer
        self.clip_text_encoder = clip_text_encoder
        self.clip_tokenizer = clip_tokenizer
        self.text_projection = text_projection

        # Freeze everything we touch — we only optimize V_aligned + delta.
        for module in (
            self.base_model.encoder_decoder,
            self.base_model.embedding_transform,
            self.clip_text_encoder,
            self.text_projection,
        ):
            for p in module.parameters():
                p.requires_grad = False
        self.clip_text_encoder.eval()
        self.base_model.encoder_decoder.eval()

        self.num_iterations = int(num_iterations)
        self.num_candidates = int(num_candidates)
        self.stepsize = float(stepsize)
        self.target_seq_length = int(target_seq_length)
        self.num_beams_initial = int(num_beams_initial)
        self.num_beams_final = int(num_beams_final)
        self.regenerate_each_iter = bool(regenerate_each_iter)
        self.repetition_penalty = float(repetition_penalty)
        self.length_penalty = float(length_penalty)
        self.no_repeat_ngram_size = int(no_repeat_ngram_size)

        self.num_repeat_tokens = base_model.num_repeat_tokens
        self.decoder_hidden_dim = base_model.decoder_hidden_dim

        # CLIP text length cap.
        self.clip_max_len = getattr(
            getattr(self.clip_text_encoder, "config", None),
            "max_position_embeddings", 77,
        )

        self._debug_reported = False

    # ------------------------------------------------------------------ utils
    def _embeds_from_V(self, V: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """V: (B, D_base) → (encoder_inputs_embeds, attention_mask).

        Mirrors the equivalent block in `ImageToTextGenerator.forward` so we
        stay consistent with how A2 trained the decoder.
        """
        transformed = self.base_model.embedding_transform(V)
        transformed = transformed.reshape(
            (V.shape[0], self.num_repeat_tokens, self.decoder_hidden_dim)
        )
        attention_mask = torch.ones(
            (V.shape[0], self.num_repeat_tokens), device=V.device
        )
        return transformed, attention_mask

    @torch.no_grad()
    def _generate_candidates(
        self, V: torch.Tensor, num_beams: int, num_return_sequences: int,
    ) -> torch.Tensor:
        """Greedy/beam decode from V. Returns (K, L) padded ids, with the
        leading T5 decoder_start_token stripped so the result can be fed
        directly as `labels` to `_log_prob_teacher_forced` (which re-adds
        decoder_start_token via `_shift_right`).
        """
        enc, mask = self._embeds_from_V(V)
        out = self.base_model.encoder_decoder.generate(
            inputs_embeds=enc,
            attention_mask=mask,
            max_length=self.target_seq_length,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            repetition_penalty=self.repetition_penalty,
            length_penalty=self.length_penalty,
            no_repeat_ngram_size=self.no_repeat_ngram_size,
            early_stopping=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        # T5's `generate` returns sequences that BEGIN with the
        # decoder_start_token (= pad_token for T5). Strip it so callers
        # treat the tensor as labels in the standard
        # "labels[t] is the t-th content token" convention.
        dst_id = getattr(
            self.base_model.encoder_decoder.config, "decoder_start_token_id", None,
        )
        if dst_id is None:
            dst_id = self.tokenizer.pad_token_id
        if out.shape[1] > 0 and bool((out[:, 0] == dst_id).all()):
            out = out[:, 1:]
        return out  # (K, L)

    @torch.no_grad()
    def _clip_score(self, captions_text: List[str], V_target: torch.Tensor) -> torch.Tensor:
        """CLIP cosine similarity of K texts vs (1, D_base) target. Returns (K,)."""
        enc = self.clip_tokenizer(
            captions_text,
            padding=True, truncation=True,
            max_length=self.clip_max_len,
            return_tensors="pt",
        ).to(self.device)
        out = self.clip_text_encoder(
            input_ids=enc["input_ids"],
            attention_mask=enc.get("attention_mask"),
        )
        text_feats = self.text_projection(out.pooler_output)
        text_feats = F.normalize(text_feats, p=2, dim=-1)
        # V_target shape (1, D); broadcast.
        return (text_feats @ F.normalize(V_target, p=2, dim=-1).T).squeeze(-1)

    def _log_prob_teacher_forced(
        self, V_with_grad: torch.Tensor, caption_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Per-sequence log-likelihood of K captions given V (one row of V).

        V_with_grad: (1, D_base) requires_grad=True
        caption_ids: (K, L)
        Returns:    (K,) log-probs, gradient flowing back through V_with_grad.
        """
        K = caption_ids.shape[0]
        V_rep = V_with_grad.expand(K, -1)                            # (K, D_base)
        enc, mask = self._embeds_from_V(V_rep)                       # (K, T_enc, H), (K, T_enc)

        # Teacher-forced forward — labels=caption_ids and let HF compute loss
        # internally would give us only a scalar mean. We need per-sequence
        # log-prob, so we feed decoder_input_ids and gather log-probs by hand.
        labels = caption_ids
        decoder_input_ids = self.base_model.encoder_decoder._shift_right(labels)

        out = self.base_model.encoder_decoder(
            inputs_embeds=enc,
            attention_mask=mask,
            decoder_input_ids=decoder_input_ids,
            return_dict=True,
        )
        logits = out.logits                                          # (K, L, V)
        log_probs = F.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(2, labels.unsqueeze(-1)).squeeze(-1)  # (K, L)
        # Mask out padding positions.
        pad_mask = (labels != self.tokenizer.pad_token_id).float()
        seq_log_p = (gathered * pad_mask).sum(dim=-1)                # (K,)
        return seq_log_p

    # ------------------------------------------------------------------ main
    def refine(
        self, V_aligned: torch.Tensor, debug: bool = False,
    ) -> Tuple[torch.Tensor, str, List[str], torch.Tensor]:
        """V_aligned: (1, D_base) tensor in base CLIP joint space, L2-normed.

        Returns (V_refined, final_caption_top1, all_candidate_texts, clip_scores).
        """
        assert V_aligned.dim() == 2 and V_aligned.shape[0] == 1, (
            f"expected (1, D_base); got {tuple(V_aligned.shape)}"
        )
        V_aligned = V_aligned.to(self.device).float()
        V_target = F.normalize(V_aligned.detach(), p=2, dim=-1)

        # 1. Initial K candidates (no grad).
        candidates_ids = self._generate_candidates(
            V_aligned, num_beams=self.num_beams_initial,
            num_return_sequences=self.num_candidates,
        )
        candidates_text = self.tokenizer.batch_decode(candidates_ids, skip_special_tokens=True)

        # 2. CLIP-score them (no grad).
        clip_scores = self._clip_score(candidates_text, V_target).detach()  # (K,)

        # 3. PPLM iterations on delta.
        delta = torch.zeros_like(V_aligned)
        for it_idx in range(self.num_iterations):
            delta_iter = delta.detach().requires_grad_(True)
            shifted_V = F.normalize(V_aligned + delta_iter, p=2, dim=-1)
            log_p = self._log_prob_teacher_forced(shifted_V, candidates_ids)  # (K,)
            # REINFORCE: maximize sum_k clip_score_k * log P_k.
            # Subtract a per-batch baseline (mean) to reduce variance.
            advantages = clip_scores - clip_scores.mean()
            loss = -(advantages * log_p).sum()
            loss.backward()

            if debug and not self._debug_reported and it_idx == 0:
                g = delta_iter.grad
                print(
                    f"[DEBUG a2_refine] V_target.norm={float(V_target.norm()):.4f} "
                    f"clip_scores={[f'{x:.3f}' for x in clip_scores.tolist()]} "
                    f"log_p={[f'{x:.2f}' for x in log_p.detach().tolist()]} "
                    f"grad_norm={float(g.norm()):.6e}",
                    flush=True,
                )
                self._debug_reported = True

            with torch.no_grad():
                g = delta_iter.grad
                g_norm = g.norm() + 1e-15
                delta = (delta - self.stepsize * g / g_norm).detach()

            if self.regenerate_each_iter:
                # Re-draw candidates from the current shifted V. Different
                # lengths are fine — pad_mask in _log_prob_teacher_forced
                # handles ragged sequences.
                with torch.no_grad():
                    candidates_ids = self._generate_candidates(
                        F.normalize(V_aligned + delta, p=2, dim=-1),
                        num_beams=self.num_beams_initial,
                        num_return_sequences=self.num_candidates,
                    )
                candidates_text = self.tokenizer.batch_decode(
                    candidates_ids, skip_special_tokens=True,
                )
                clip_scores = self._clip_score(candidates_text, V_target).detach()

        # 4. Final beam decode using the refined V.
        V_refined = F.normalize(V_aligned + delta, p=2, dim=-1)
        final_ids = self._generate_candidates(
            V_refined, num_beams=self.num_beams_final, num_return_sequences=1,
        )
        final_text = self.tokenizer.decode(final_ids[0], skip_special_tokens=True)
        return V_refined, final_text, candidates_text, clip_scores


__all__ = ["A2PPLMRefiner"]
