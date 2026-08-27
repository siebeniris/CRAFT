"""Path 2 — inference-time generator-space iterative refinement for Approach 2.

Variant of `a2_iter_text_refine.py` that operates entirely in the generator's
own hidden-state space — no external CLIP text tower, no modality-gap blending.
Per image, alternates beam decoding and T5-encoder re-encoding to iterate the
steering target IN THE SAME SPACE the decoder consumes.

    # v1 ckpt (default): pre-encode MLP output once so anchor and feedback
    # both live in T5-encoder output space.
    e_0      = T5_encoder(MLP(V_aligned).reshape(B, T, H))
    # v2 ckpt: e_0 = MLP(V_aligned).reshape(B, T, H) stays pre-encoder,
    # because the v2 decoder was trained to consume MLP output directly.
    for k = 0 .. K-1:
        candidates_k  = decoder(encoder_outputs=e_k)   # no second encoder pass
        best_text_k   = argmax_c anchor_score(c, e_0)
        e_t_k         = T5_encoder(tokenize(best_text_k, max_length=T))
                                                       # (B, T, H), shape matches e_0
        e_{k+1}       = lambda * e_0 + (1 - lambda) * e_t_k
        if best_text_{k+1} == best_text_k: break       # text fixed point

Without the v1 pre-encoding, e_0 (pre-encoder MLP output) and e_t (post-encoder
T5 output) live in different distributions; the cosine anchor becomes
meaningless and the decoder reads OOD hidden states starting from iter 1,
producing rapidly degrading word-salad ("a a a small s s the…"). Empirically
verified on flan-t5-small + cohere victim — DO NOT remove the pre-encode.

Why this might work where a2_iter_text_refine didn't
----------------------------------------------------
* iter_text_refine blends V_aligned (CLIP-image manifold) with CLIP_text(c)
  (CLIP-text manifold). They share dimensionality but not distribution —
  CLIP's known modality gap pushes the blended target onto an
  off-distribution mid-manifold point that the decoder didn't see in
  training, so the iteration produces near-duplicate candidates.
* Here, e_0 and e_t both live in the T5 encoder/decoder hidden-state space.
  e_0 is the MLP output shape the decoder was trained to consume; e_t is
  T5_encoder output, which is also exactly what the decoder consumes (in v1)
  or which has the same shape as MLP output (in v2). Blending stays in-
  distribution, so each iteration nudges the target somewhere the decoder
  can still decode coherently.

Anchor-cosine selection runs in the same space — `cos(pool(e_t), pool(e_0))`
— eliminating the external CLIP text tower entirely. The headline output is
the best caption across ALL iterations (anchor-monotone, can never regress
vs the iter-0 baseline).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput


class A2IterGenRefiner:
    """Generator-space iterative refinement of the (B, T, H) steering target.

    Construction is cheap; reuse one refiner across many images. Call
    `refine(V_aligned)` per image.
    """

    def __init__(
        self,
        base_model,                       # ImageToTextGenerator (v1 or v2)
        num_iterations: int = 3,
        lambda_anchor: float = 0.5,
        num_candidates: int = 5,
        num_beams: int = 5,
        diverse_beam_groups: int = 1,
        diversity_penalty: float = 0.0,
        target_seq_length: int = 32,
        repetition_penalty: float = 1.2,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3,
        early_stop_text_match: bool = True,
        decoder_arch: str = "v1",
        device: Optional[str] = None,
    ):
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.base = base_model
        self.tokenizer = base_model.tokenizer

        for module in (
            self.base.encoder_decoder,
            self.base.embedding_transform,
        ):
            for p in module.parameters():
                p.requires_grad = False
        self.base.encoder_decoder.eval()

        self.num_iterations = int(num_iterations)
        self.lambda_anchor = float(lambda_anchor)
        self.num_candidates = int(num_candidates)
        self.num_beams = max(int(num_beams), int(num_candidates))
        self.diverse_beam_groups = max(1, int(diverse_beam_groups))
        self.diversity_penalty = float(diversity_penalty)
        if self.diverse_beam_groups > 1 and (self.num_beams % self.diverse_beam_groups) != 0:
            raise ValueError(
                f"num_beams ({self.num_beams}) must be divisible by "
                f"diverse_beam_groups ({self.diverse_beam_groups})."
            )
        self.target_seq_length = int(target_seq_length)
        self.repetition_penalty = float(repetition_penalty)
        self.length_penalty = float(length_penalty)
        self.no_repeat_ngram_size = int(no_repeat_ngram_size)
        self.early_stop_text_match = bool(early_stop_text_match)
        # decoder_arch dispatches the decode call's HF interface:
        #   v1 (default): pass `inputs_embeds=e` so HF runs the (frozen) T5
        #                 encoder before the decoder — matches v1 training,
        #                 where the model was always: MLP -> T5_encoder -> T5_decoder.
        #   v2:           pass `encoder_outputs=BaseModelOutput(e)` so the T5
        #                 encoder is skipped — matches v2 training, where the
        #                 decoder consumes MLP output directly.
        # Mismatch (e.g. v2 dispatch on a v1 ckpt) produces garbage captions.
        self.decoder_arch = (decoder_arch or "v1").lower()
        if self.decoder_arch not in ("v1", "v2"):
            raise ValueError(f"decoder_arch must be 'v1' or 'v2', got {decoder_arch!r}")
        self.bypass_t5_encoder = (self.decoder_arch == "v2")

        self.T = base_model.num_repeat_tokens          # fixed sequence length
        self.H = base_model.decoder_hidden_dim

    # ------------------------------------------------------------------ utils
    def _decode_from_e(
        self, e: torch.Tensor, num_beams: int, num_return_sequences: int,
    ) -> List[str]:
        """Decode candidate texts from hidden states `e` of shape (B, T, H).
        `e` is in the decoder's training input distribution (post-T5-encoder
        for v1 — pre-encoded once in `refine()` — or raw MLP output for v2).
        Always passed via `encoder_outputs` so HF doesn't run an extra encoder
        pass on what's already an encoder output (or already a v2-style
        encoder-replacement).
        """
        B = e.size(0)
        attention_mask = torch.ones(B, self.T, device=self.device, dtype=torch.long)
        gen_kwargs = dict(
            encoder_outputs=BaseModelOutput(last_hidden_state=e),
            attention_mask=attention_mask,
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
        if self.diverse_beam_groups > 1:
            gen_kwargs["num_beam_groups"] = self.diverse_beam_groups
            gen_kwargs["diversity_penalty"] = self.diversity_penalty
        out = self.base.encoder_decoder.generate(**gen_kwargs)
        dst_id = getattr(
            self.base.encoder_decoder.config, "decoder_start_token_id", None,
        ) or self.tokenizer.pad_token_id
        if out.shape[1] > 0 and bool((out[:, 0] == dst_id).all()):
            out = out[:, 1:]
        texts = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        return [t.strip() for t in texts]

    def _encode_text(self, text: str) -> torch.Tensor:
        """T5-encode a single caption to (1, T, H), padded/truncated to T."""
        toks = self.tokenizer(
            [text],
            padding="max_length",
            truncation=True,
            max_length=self.T,
            return_tensors="pt",
        ).to(self.device)
        out = self.base.encoder_decoder.encoder(
            input_ids=toks["input_ids"],
            attention_mask=toks["attention_mask"],
        )
        return out.last_hidden_state                                  # (1, T, H)

    @staticmethod
    def _pool(hs: torch.Tensor) -> torch.Tensor:
        """Mean-pool over the T dim → (B, H), L2-normed for cosine."""
        x = hs.mean(dim=1)
        return F.normalize(x, p=2, dim=-1)

    # ------------------------------------------------------------------ main
    @torch.no_grad()
    def refine(
        self, V_aligned: torch.Tensor, debug: bool = False,
    ) -> Tuple[torch.Tensor, str, List[str], torch.Tensor, List[dict]]:
        """V_aligned: (1, D_attack) tensor. Returns:
          target_final     : (1, T, H) final steering target.
          best_caption     : best caption across ALL iterations (anchor-scored).
          last_candidates  : K candidates from the final iteration.
          last_anchor_scores: (K,) anchor cosines for the final iteration.
          trace            : per-iter debug dicts.
        """
        assert V_aligned.dim() == 2 and V_aligned.shape[0] == 1, (
            f"expected (1, D_attack); got {tuple(V_aligned.shape)}"
        )
        V_aligned = V_aligned.to(self.device).float()

        # e_0 must live in the SAME distribution as e_t = T5_encoder(text)
        # so the convex blend and the anchor cosine are meaningful. Otherwise
        # cosine in cross-distribution space picks gibberish, and the blend
        # passed back through the decoder produces OOD hidden states.
        #
        #   v1 ckpt (default): decoder was trained against T5_encoder output,
        #     so we pre-encode the MLP output through T5_encoder ONCE here to
        #     match. Both e_0 and e_t are then post-T5-encoder.
        #   v2 ckpt: decoder was trained against raw MLP output (T5_encoder
        #     bypassed in training), so e_0 stays as MLP output. e_t still
        #     comes from T5_encoder(text), so v2 has an unavoidable
        #     distribution mix between MLP and T5_encoder spaces — this loop
        #     is most meaningful for v1.
        mlp_out = self.base.embedding_transform(V_aligned).reshape(1, self.T, self.H)
        if self.bypass_t5_encoder:
            e_0 = mlp_out
        else:
            attn_init = torch.ones(1, self.T, device=self.device, dtype=torch.long)
            e_0 = self.base.encoder_decoder.encoder(
                inputs_embeds=mlp_out, attention_mask=attn_init,
            ).last_hidden_state                                       # (1, T, H)
        anchor_pooled = self._pool(e_0)                               # (1, H)

        e_i = e_0.clone()
        best_caption: str = ""
        best_score: float = float("-inf")
        prev_top_text: Optional[str] = None
        last_candidates: List[str] = []
        last_anchor_scores: torch.Tensor = torch.zeros(0, device=self.device)
        trace: List[dict] = []

        n_steps = max(1, self.num_iterations + 1)
        for k in range(n_steps):
            # 1. Decode K candidates from current target.
            cand_texts = self._decode_from_e(
                e_i, num_beams=self.num_beams,
                num_return_sequences=self.num_candidates,
            )

            # 2. Anchor-score each candidate via T5_encoder pool cosine vs e_0.
            cand_pooled = []
            for t in cand_texts:
                e_t_full = self._encode_text(t)                       # (1, T, H)
                cand_pooled.append(self._pool(e_t_full))              # (1, H)
            cand_pooled_t = torch.cat(cand_pooled, dim=0)             # (K, H)
            anchor_scores = (cand_pooled_t @ anchor_pooled.T).squeeze(-1)   # (K,)
            top_idx = int(anchor_scores.argmax().item())
            top_text = cand_texts[top_idx]
            top_score = float(anchor_scores[top_idx].item())

            if top_score > best_score:
                best_score = top_score
                best_caption = top_text

            trace.append({
                "iter": k,
                "lambda_used": 0.0 if k == 0 else self.lambda_anchor,
                "top_score": top_score,
                "top_text": top_text,
                "top_idx": top_idx,
                # Persist BOTH the K candidate texts and their anchor scores per
                # iteration so post-hoc analysis (or per-image inspection) can
                # see how the candidate pool evolved without re-running.
                "all_texts": list(cand_texts),
                "all_scores": [float(x) for x in anchor_scores.tolist()],
            })

            if debug:
                drift = float((self._pool(e_i) * anchor_pooled).sum().item())
                if k == 0:
                    print(
                        f"[DEBUG a2_iter_gen] anchor_pool.norm={float(anchor_pooled.norm()):.4f}  "
                        f"K_cand={self.num_candidates}  K_iter={n_steps}  "
                        f"lambda={self.lambda_anchor:.3f}",
                        flush=True,
                    )
                lines = [
                    f"  [iter {k}]  cos(pool(e_i),pool(e_0))={drift:.6f}  "
                    f"top_score={top_score:.3f}  top: {top_text!r}",
                ]
                for i, (sc, txt) in enumerate(zip(anchor_scores.tolist(), cand_texts)):
                    marker = "*" if i == top_idx else " "
                    lines.append(f"        {marker} cand[{i}] {float(sc):+.3f}: {txt!r}")
                print("\n".join(lines), flush=True)

            last_candidates = cand_texts
            last_anchor_scores = anchor_scores

            # 3. Early stop on text fixed point.
            if (
                self.early_stop_text_match
                and prev_top_text is not None
                and top_text == prev_top_text
            ):
                break
            prev_top_text = top_text

            # Last iteration: no need to recompute target.
            if k == n_steps - 1:
                break

            # 4. Re-encode top text with T5 encoder, get (1, T, H).
            e_t_top = self._encode_text(top_text)

            # 5. Anchored blend in (1, T, H) space.
            e_i = self.lambda_anchor * e_0 + (1.0 - self.lambda_anchor) * e_t_top

        return e_i, best_caption, last_candidates, last_anchor_scores, trace


__all__ = ["A2IterGenRefiner"]
