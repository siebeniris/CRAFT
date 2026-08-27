"""Path 1 — inference-time text-encoder-feedback refinement for Approach 2.

Reuses A2's frozen W and trained ImageToTextGenerator. Per image, alternates
beam decoding and attack-CLIP text re-encoding to iterate the steering target
in the attack image-embedding space. No gradients, no W update — just a per-
sample fixed-point search:

    V_aligned     = normalize(V @ W)              # frozen anchor in attack space
    target_0      = V_aligned
    for k = 0 .. K-1:
        candidates_k     = beam_decode(target_k, num_beams, num_candidates)
        best_text_k      = argmax_c cos(clip_text(c), V_aligned)
        e_t_k            = normalize(clip_text(best_text_k))
        target_{k+1}     = normalize((1 - lambda) * target_k + lambda * e_t_k)
        if best_text_{k+1} == best_text_k: break  # text fixed point

The recurrence uses target_k (not V_aligned) on the left of the convex blend
so each iteration genuinely advances along a trajectory: target accumulates
λ-weighted text-embedding feedback across iterations. After K steps with
constant λ, the anchor's weight is (1-λ)^K — small for K≥3 — so the trajectory
can drift onto the text-embedding manifold rather than just hovering near
V_aligned. The safety net comes from scoring + best-caption tracking below.

The best caption per step is scored against V_aligned (the original alignment
— what we actually want the caption to describe), not against the moving
target_k. The final return is the caption with the highest such score across
ALL iterations, so a noisy iteration can never make the result worse than the
initial decode.

Why this exists: the captioner may decode better from a point on the attack
TEXT-embedding manifold (modality-gap correction) than from V_aligned itself
(which lives on the IMAGE-embedding manifold). This loop projects V_aligned
toward the text manifold via the attack text encoder, without retraining W.

Interference: imports A2's `ImageToTextGenerator` and a frozen HF CLIP text
tower; reads but never writes their parameters. No edits to aligned_eval.py,
eval_aligned.py, or compute_image_alignment.py.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


class A2IterTextRefiner:
    """Inference-time iterative text-encoder-feedback refinement of V_aligned.

    Construction is cheap; reuse one refiner across many images. Call
    `refine(V_aligned)` per image.
    """

    def __init__(
        self,
        base_model,                       # ImageToTextGenerator
        clip_text_encoder,                # HF CLIP text encoder (attack-side, joint with V_aligned)
        clip_tokenizer,
        text_projection,                  # CLIP text-side projection into attack joint space
        num_iterations: int = 3,
        lambda_mix: float = 0.5,
        num_candidates: int = 5,
        num_beams: int = 5,
        diverse_beam_groups: int = 1,
        diversity_penalty: float = 0.0,
        target_seq_length: int = 32,
        repetition_penalty: float = 1.2,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3,
        early_stop_text_match: bool = True,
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
        self.lambda_mix = float(lambda_mix)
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

        self.num_repeat_tokens = base_model.num_repeat_tokens
        self.decoder_hidden_dim = base_model.decoder_hidden_dim

        self.clip_max_len = getattr(
            getattr(self.clip_text_encoder, "config", None),
            "max_position_embeddings", 77,
        )


    # ------------------------------------------------------------------ utils
    def _embeds_from_V(self, V: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """V: (B, D_base) → (encoder_inputs_embeds, attention_mask)."""
        transformed = self.base_model.embedding_transform(V)
        transformed = transformed.reshape(
            (V.shape[0], self.num_repeat_tokens, self.decoder_hidden_dim)
        )
        attention_mask = torch.ones(
            (V.shape[0], self.num_repeat_tokens), device=V.device
        )
        return transformed, attention_mask

    @torch.no_grad()
    def _decode(
        self, V: torch.Tensor, num_beams: int, num_return_sequences: int,
    ) -> Tuple[torch.Tensor, List[str]]:
        """Beam-decode from V; returns (ids, texts). Strips T5 decoder_start_token
        from `ids` so they match the standard "labels[t] = t-th content token" shape.
        """
        enc, mask = self._embeds_from_V(V)
        gen_kwargs = dict(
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
        # Diverse beam: HF runs `num_beams // num_beam_groups` beams per group
        # and applies `diversity_penalty` between groups, surfacing K candidates
        # that span the conditional rather than cluster on the top mode.
        if self.diverse_beam_groups > 1:
            gen_kwargs["num_beam_groups"] = self.diverse_beam_groups
            gen_kwargs["diversity_penalty"] = self.diversity_penalty
        out = self.base_model.encoder_decoder.generate(**gen_kwargs)
        dst_id = getattr(
            self.base_model.encoder_decoder.config, "decoder_start_token_id", None,
        )
        if dst_id is None:
            dst_id = self.tokenizer.pad_token_id
        if out.shape[1] > 0 and bool((out[:, 0] == dst_id).all()):
            out = out[:, 1:]
        texts = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        return out, [t.strip() for t in texts]

    @torch.no_grad()
    def _clip_text_embed(self, captions_text: List[str]) -> torch.Tensor:
        """CLIP-encode K captions via the attack-side text tower; return (K, D_base)
        L2-normalized embeddings in the attack joint space.
        """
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
        return F.normalize(text_feats, p=2, dim=-1)

    # ------------------------------------------------------------------ main
    @torch.no_grad()
    def refine(
        self, V_aligned: torch.Tensor, debug: bool = False,
    ) -> Tuple[torch.Tensor, str, List[str], torch.Tensor, List[dict]]:
        """V_aligned: (1, D_base) tensor in attack CLIP joint space, L2-normed.

        Returns:
          target_final     : (1, D_base) final steering target after K iterations.
          best_caption     : best single caption across ALL iterations (by anchor score).
          last_candidates  : list of `num_candidates` captions from the final iteration.
          last_anchor_scores: (num_candidates,) CLIP-text cosine vs V_aligned, last iter.
          trace            : list of per-iteration dicts (k, target_norm, top_score, top_text).
        """
        assert V_aligned.dim() == 2 and V_aligned.shape[0] == 1, (
            f"expected (1, D_base); got {tuple(V_aligned.shape)}"
        )
        V_aligned = V_aligned.to(self.device).float()
        anchor = F.normalize(V_aligned.detach(), p=2, dim=-1)        # (1, D_base)

        target = anchor.clone()
        best_caption: str = ""
        best_score: float = float("-inf")
        prev_top_text: Optional[str] = None
        last_candidates: List[str] = []
        last_anchor_scores: torch.Tensor = torch.zeros(0, device=self.device)
        trace: List[dict] = []

        # K+1 decodes total: k=0 (V_aligned itself), then K iterations of feedback.
        n_steps = max(1, self.num_iterations + 1)
        for k in range(n_steps):
            _ids, texts = self._decode(
                target, num_beams=self.num_beams,
                num_return_sequences=self.num_candidates,
            )
            text_emb = self._clip_text_embed(texts)                  # (K, D_base)
            anchor_scores = (text_emb @ anchor.T).squeeze(-1)        # (K,) cos vs V_aligned
            top_idx = int(anchor_scores.argmax().item())
            top_text = texts[top_idx]
            top_score = float(anchor_scores[top_idx].item())

            if top_score > best_score:
                best_score = top_score
                best_caption = top_text

            trace.append({
                "iter": k,
                "lambda_used": 0.0 if k == 0 else self.lambda_mix,
                "top_score": top_score,
                "top_text": top_text,
                "all_scores": [float(x) for x in anchor_scores.tolist()],
            })

            if debug:
                drift = float((target * anchor).sum().item())   # cos(target, anchor)
                if k == 0:
                    print(
                        f"[DEBUG a2_iter_text] anchor.norm={float(anchor.norm()):.4f}  "
                        f"K_cand={self.num_candidates}  K_iter={n_steps}  "
                        f"lambda={self.lambda_mix:.3f}",
                        flush=True,
                    )
                lines = [
                    f"  [iter {k}]  cos(target,anchor)={drift:.6f}  "
                    f"top_score={top_score:.3f}  top: {top_text!r}",
                ]
                # show up to 5 candidates of this iteration with their anchor scores
                for i, (sc, txt) in enumerate(
                    zip(anchor_scores.tolist(), texts[: max(5, len(texts))])
                ):
                    marker = "*" if i == top_idx else " "
                    lines.append(f"        {marker} cand[{i}] {float(sc):+.3f}: {txt!r}")
                print("\n".join(lines), flush=True)

            last_candidates = texts
            last_anchor_scores = anchor_scores

            # Early stop: text fixed point.
            if (
                self.early_stop_text_match
                and prev_top_text is not None
                and top_text == prev_top_text
            ):
                break
            prev_top_text = top_text

            # Last loop iteration only writes the trace; no need to recompute target.
            if k == n_steps - 1:
                break

            # Convex combination in attack image-embedding space, re-normalize.
            # Blend the previous target (not anchor) so iterations actually
            # accumulate: anchor's weight decays as (1-lambda)^k, allowing
            # target to genuinely drift onto the text-embedding manifold over
            # multiple steps. Anchor scoring + best-across-iters tracking
            # above (line 206) keep the headline metric safe even if the
            # trajectory drifts somewhere unhelpful.
            e_t = text_emb[top_idx:top_idx + 1]                      # (1, D_base)
            target = F.normalize(
                (1.0 - self.lambda_mix) * target + self.lambda_mix * e_t,
                p=2, dim=-1,
            )

        return target, best_caption, last_candidates, last_anchor_scores, trace


__all__ = ["A2IterTextRefiner"]
