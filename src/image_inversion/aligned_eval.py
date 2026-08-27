"""
Evaluation wrappers that prepend a frozen linear projection W in front of a
trained inversion model. Used for both:

  Approach 1: image embedding (CLIP) --W--> text embedding space
              --> trained text-to-text DecoderFinetuneModel
  Approach 2: new image embedding (different CLIP)
              --W--> trained image embedding space
              --> trained ImageToTextGenerator
"""

import os
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.inversion_utils import load_hf_clip_modules, mean_pool
from .decoder_finetune import DecoderFinetuneModel
from .model import ImageToTextGenerator
from .decoding import (
    CombinedScorer,
    CLIPTextCosineScorer,
    LMSequenceScorer,
    T5EncoderCosineScorer,
    nbest_rerank,
    adversarial_beam_search,
    make_t5_next_token_fn,
)
from .decoding.rerank import broadcast_context
from .decoding.refinement import latent_refine_generate, llm_refine_generate


# `latent_refine` is A1-only (needs T5 re-encode loop); `llm_refine` is
# available to both A1 and A2 — it operates in text/CLIP joint space.
PIPELINES = (
    "beam",
    "t5_rerank",
    "clip_rerank",
    "hybrid_rerank",
    "ad_beam",
    "latent_refine",
    "llm_refine",
    "learned_rerank",
)
A2_PIPELINES = ("beam", "clip_rerank", "ad_beam", "llm_refine", "learned_rerank")


def _build_diverse_generate_kwargs(
    num_beams: int,
    num_return_sequences: int,
    diverse_beam_groups: int,
    diversity_penalty: float,
    do_sample: bool,
    sampling_top_p: float,
    sampling_temperature: float,
):
    """Return a dict of HF-`generate` kwargs that toggles between three modes:

      - vanilla beam search (default; ``diverse_beam_groups<=1`` and ``do_sample=False``)
      - diverse beam search (``diverse_beam_groups>1``)
      - nucleus / top-p sampling (``do_sample=True``)

    The three modes are mutually exclusive in HuggingFace `generate`. This
    helper enforces the constraint so callers don't have to remember which
    flags conflict with which.
    """
    if do_sample and diverse_beam_groups > 1:
        raise ValueError(
            "do_sample=True and diverse_beam_groups>1 cannot be used together; "
            "diverse-beam is a deterministic mode and sampling is stochastic."
        )

    if do_sample:
        # Nucleus sampling. num_beams=1 (HF requires this with do_sample).
        return {
            "do_sample": True,
            "num_beams": 1,
            "top_p": float(sampling_top_p),
            "temperature": float(sampling_temperature),
            "num_return_sequences": int(num_return_sequences),
            "early_stopping": False,
        }

    if diverse_beam_groups and diverse_beam_groups > 1:
        # Diverse beam: HF requires num_beams divisible by groups, and
        # early_stopping must be False.
        groups = int(diverse_beam_groups)
        beams = max(int(num_beams), groups)
        if beams % groups != 0:
            beams = ((beams + groups - 1) // groups) * groups
        return {
            "do_sample": False,
            "num_beams": beams,
            "num_beam_groups": groups,
            "diversity_penalty": float(diversity_penalty),
            "num_return_sequences": min(int(num_return_sequences), beams),
            "early_stopping": False,
        }

    # Vanilla beam.
    return {
        "do_sample": False,
        "num_beams": int(num_beams),
        "num_return_sequences": int(num_return_sequences),
        "early_stopping": True,
    }


def _load_W(alignment_path, device):
    # weights_only=False: alignment files come from our own compute_alignment
    # scripts and may pickle numpy scalars (lambda_reg, val_loss). PyTorch 2.6+
    # blocks those under the new weights_only=True default.
    data = torch.load(alignment_path, map_location=device, weights_only=False)
    W = data["W"].to(device)
    return W


def _build_clip_full_path(clip_model_name, device):
    """
    Return the full CLIP path (vision + text + both projections + tokenizer +
    image processor), all frozen.
    """
    (clip_vit, clip_text_encoder, clip_tokenizer, clip_vit_processor,
     visual_projection, text_projection) = load_hf_clip_modules(clip_model_name, device)
    for m in [clip_vit, clip_text_encoder, visual_projection, text_projection]:
        for p in m.parameters():
            p.requires_grad = False
    image_embed_dim = visual_projection.out_features
    return {
        "clip_vit": clip_vit,
        "clip_text_encoder": clip_text_encoder,
        "clip_tokenizer": clip_tokenizer,
        "clip_vit_processor": clip_vit_processor,
        "visual_projection": visual_projection,
        "text_projection": text_projection,
        "image_embed_dim": image_embed_dim,
    }


def _build_clip_image_path(clip_model_name, device):
    """Backwards-compatible thin wrapper."""
    p = _build_clip_full_path(clip_model_name, device)
    return p["clip_vit"], p["visual_projection"], p["clip_vit_processor"], p["image_embed_dim"]


class AlignedDecoderInverter(nn.Module):
    """
    Approach 1.

    image -> CLIP image features -> W -> trained DecoderFinetuneModel
    """

    def __init__(self, image_model_name, text_model_name,
                 alignment_path, decoder_checkpoint_path, max_length=32,
                 defense=None, new_embeds_dir=None, cache_split="val"):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_length = max_length
        self.defense = defense

        # Cache mode: read X-side V from disk, skip HF CLIP image encoder.
        # Mirrors the same pattern as CrossImageAlignedInverter.
        # `cache_split` (default "val") names the subdir under
        # new_embeds_dir to read — set to "test" for cross-dataset eval
        # (e.g. evaluating a COCO-trained A2 on nocaps test).
        self._cache_image_id_to_row: dict | None = None
        self._cache_array: torch.Tensor | None = None
        self._current_image_ids: list | None = None
        self._cache_split = cache_split

        if new_embeds_dir:
            self._load_new_image_cache(new_embeds_dir)
            self.clip_vit = None
            self.visual_projection = None
            self.clip_vit_processor = None
            self.image_embed_dim = self._cache_array.shape[-1]
            # Try to load HF CLIP TEXT tower for clip_rerank-style scoring.
            # Fail silently for API victims; pipelines needing text tower
            # will error clearly if invoked.
            try:
                clip = _build_clip_full_path(image_model_name, self.device)
                self.clip_text_encoder = clip["clip_text_encoder"]
                self.clip_tokenizer = clip["clip_tokenizer"]
                self.text_projection = clip["text_projection"]
            except Exception as e:
                print(f"[AlignedDecoderInverter] cache mode without HF text "
                      f"tower for {image_model_name!r}: {e}\n"
                      f"  pipelines that need text encoder (clip_rerank, "
                      f"hybrid_rerank) will not be usable.")
                self.clip_text_encoder = None
                self.clip_tokenizer = None
                self.text_projection = None
        else:
            clip = _build_clip_full_path(image_model_name, self.device)
            self.clip_vit = clip["clip_vit"]
            self.visual_projection = clip["visual_projection"]
            self.clip_vit_processor = clip["clip_vit_processor"]
            self.image_embed_dim = clip["image_embed_dim"]
            self.clip_text_encoder = clip["clip_text_encoder"]
            self.clip_tokenizer = clip["clip_tokenizer"]
            self.text_projection = clip["text_projection"]

        # Frozen text-to-text decoder model (loaded from checkpoint).
        # weights_only=False: our trainer pickles numpy scalars (epoch, loss);
        # PyTorch 2.6+ default rejects those.
        self.decoder_model = DecoderFinetuneModel(text_model_name, max_length=max_length)
        ckpt = torch.load(decoder_checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        self.decoder_model.load_state_dict(state_dict)
        for p in self.decoder_model.parameters():
            p.requires_grad = False

        # Frozen W: image -> text-pooled. Built once here, swappable via
        # set_alignment() so callers can sweep alignment files without
        # rebuilding CLIP + decoder.
        self.alignment = nn.Linear(
            self.image_embed_dim, self.decoder_model.embedder_dim, bias=False
        ).to(self.device)
        for p in self.alignment.parameters():
            p.requires_grad = False
        self.alignment_path = None
        self.set_alignment(alignment_path)

        self.tokenizer = self.decoder_model.tokenizer

        # Lazy LLM attachment for `llm_refine` pipeline (set via set_llm_refiner).
        self._llm = None
        self._llm_tokenizer = None

    @torch.no_grad()
    def set_alignment(self, alignment_path):
        """Load a new W and overwrite self.alignment.weight in-place."""
        W = _load_W(alignment_path, self.device)
        assert W.shape[0] == self.image_embed_dim, (
            f"W shape {tuple(W.shape)} does not match image_embed_dim {self.image_embed_dim}"
        )
        assert W.shape[1] == self.decoder_model.embedder_dim, (
            f"W shape {tuple(W.shape)} does not match text_embed_dim {self.decoder_model.embedder_dim}"
        )
        self.alignment.weight.copy_(W.T)
        self.alignment_path = alignment_path

    def _load_new_image_cache(self, new_embeds_dir: str) -> None:
        """Load eval-split cache (default "val", "test" for cross-dataset)."""
        split = self._cache_split
        npy = os.path.join(new_embeds_dir, split, f"{split}.npy")
        ids_path = os.path.join(new_embeds_dir, split, f"{split}_image_ids.json")
        if not (os.path.exists(npy) and os.path.exists(ids_path)):
            raise FileNotFoundError(f"AlignedDecoderInverter cache missing: {npy} / {ids_path}")
        import numpy as _np, json as _json
        arr = _np.load(npy).astype("float32")
        ids = [str(x) for x in _json.load(open(ids_path))]
        norms = _np.linalg.norm(arr, axis=-1, keepdims=True)
        arr = arr / _np.maximum(norms, 1e-8)
        self._cache_array = torch.from_numpy(arr).to(self.device)
        self._cache_image_id_to_row = {cid: i for i, cid in enumerate(ids)}
        print(f"[AlignedDecoderInverter] loaded V cache: shape={arr.shape}, "
              f"first_id={ids[0]}", flush=True)

    def set_current_image_ids(self, image_ids):
        """Eval loops in cache mode must call this before each forward."""
        self._current_image_ids = [str(x) for x in image_ids]

    def get_image_embeddings(self, pixel_values):
        # Cache mode: ignore pixel_values, look up V by image_id.
        if self._cache_array is not None:
            if self._current_image_ids is None:
                raise RuntimeError(
                    "cache mode active but no current image_ids set; "
                    "eval loop must call set_current_image_ids(batch['image_ids'])."
                )
            missing = [c for c in self._current_image_ids
                       if c not in self._cache_image_id_to_row]
            if missing:
                raise KeyError(
                    f"{len(missing)} image_ids missing from V cache "
                    f"(first 3 = {missing[:3]})"
                )
            rows = [self._cache_image_id_to_row[c] for c in self._current_image_ids]
            return self._cache_array[rows]
        with torch.no_grad():
            vision = self.clip_vit(pixel_values=pixel_values)
            features = self.visual_projection(vision.pooler_output)
        return F.normalize(features, p=2, dim=1)

    def _project(self, pixel_values):
        x = self.get_image_embeddings(pixel_values)
        projected = self.alignment(x)  # (B, D_text)
        if self.defense is not None and not self.defense.is_noop():
            projected = self.defense.apply(projected)
        return projected

    # ------------------------------------------------------------------
    # Modular decoding entry point
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        pixel_values,
        pipeline: str = "beam",
        num_beams: int = 5,
        repetition_penalty: float = 1.2,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        # Rerank knobs
        rerank_num_candidates: int = 5,
        rerank_t5_weight: float = 1.0,
        rerank_clip_weight: float = 1.0,
        rerank_lm_weight: float = 0.05,
        # Diversity knobs (apply to vanilla beam + rerank pipelines).
        diverse_beam_groups: int = 1,
        diversity_penalty: float = 0.0,
        do_sample: bool = False,
        sampling_top_p: float = 0.95,
        sampling_temperature: float = 1.0,
        # Step-level beam knobs
        ad_beam_top_k: int = 10,
        ad_beam_top_p: float = 1.0,
        ad_beam_clip_weight: float = 1.0,
        ad_beam_t5_weight: float = 0.0,
        ad_beam_lm_weight: float = 0.05,
        # Latent refinement (A1 only)
        latent_refine_iterations: int = 3,
        latent_refine_alpha_schedule: Optional[Sequence[float]] = None,
        # LLM actor-critic refinement (lazy LM load via set_llm_refiner)
        llm_refine_iterations: int = 3,
        llm_refine_n_proposals: int = 8,
        llm_refine_n_seeds: int = 5,
        llm_refine_n_alternates: int = 3,
        llm_refine_temperature: float = 0.7,
        llm_refine_max_new_tokens: int = 64,
    ) -> torch.Tensor:
        if pipeline not in PIPELINES:
            raise ValueError(f"Unknown pipeline {pipeline!r}; choose from {PIPELINES}")
        pooled = self._project(pixel_values)
        clip_image_emb = self.get_image_embeddings(pixel_values)  # (B, D_clip), normalized
        attention_mask = torch.ones(
            (pooled.size(0), self.decoder_model.num_repeat_tokens),
            dtype=torch.long, device=self.device,
        )

        if pipeline == "ad_beam":
            return self._generate_ad_beam(
                pooled=pooled, attention_mask=attention_mask,
                clip_image_emb=clip_image_emb,
                max_steps=self.max_length, beam_width=num_beams,
                top_k=ad_beam_top_k, top_p=ad_beam_top_p,
                repetition_penalty=repetition_penalty,
                clip_weight=ad_beam_clip_weight,
                t5_weight=ad_beam_t5_weight,
                lm_weight=ad_beam_lm_weight,
            )

        if pipeline == "latent_refine":
            return self._generate_latent_refine(
                pooled=pooled, attention_mask=attention_mask,
                clip_image_emb=clip_image_emb,
                num_beams=num_beams, repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                max_iters=latent_refine_iterations,
                alpha_schedule=latent_refine_alpha_schedule,
            )

        if pipeline == "llm_refine":
            return self._generate_llm_refine(
                pooled=pooled, attention_mask=attention_mask,
                clip_image_emb=clip_image_emb,
                num_beams=num_beams, repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                n_iter=llm_refine_iterations,
                n_proposals=llm_refine_n_proposals,
                n_seeds=llm_refine_n_seeds,
                n_alternates=llm_refine_n_alternates,
                temperature=llm_refine_temperature,
                max_new_tokens=llm_refine_max_new_tokens,
            )

        # All other pipelines run HF generate first.
        diverse_kwargs = dict(
            diverse_beam_groups=diverse_beam_groups,
            diversity_penalty=diversity_penalty,
            do_sample=do_sample,
            sampling_top_p=sampling_top_p,
            sampling_temperature=sampling_temperature,
        )
        if pipeline == "beam":
            sequences = self._hf_generate(
                pooled, attention_mask, num_beams,
                repetition_penalty, length_penalty, no_repeat_ngram_size,
                num_return_sequences=1, **diverse_kwargs,
            )
            return sequences

        # Rerank pipelines: get K candidates from HF beam, then rerank.
        # When diverse-beam or sampling is on, K can exceed num_beams
        # (we want the full diverse pool, not just the top-K of beams).
        K = max(1, rerank_num_candidates)
        if not (do_sample or diverse_beam_groups > 1):
            K = min(K, num_beams)
        gen = self._hf_generate(
            pooled, attention_mask, num_beams,
            repetition_penalty, length_penalty, no_repeat_ngram_size,
            num_return_sequences=K, return_dict=True, **diverse_kwargs,
        )
        scorer = self._build_rerank_scorer(
            pipeline=pipeline,
            t5_weight=rerank_t5_weight,
            clip_weight=rerank_clip_weight,
            lm_weight=rerank_lm_weight,
        )
        ctx = broadcast_context(
            {
                "target_t5_pooled": pooled,
                "target_clip_image": clip_image_emb,
            },
            num_candidates=K,
        )
        ctx["lm_sequence_scores"] = (
            gen.sequences_scores.to(self.device).float()
            if getattr(gen, "sequences_scores", None) is not None
            else torch.zeros(pooled.size(0) * K, device=self.device)
        )
        chosen = nbest_rerank(
            sequences=gen.sequences,
            batch_size=pooled.size(0),
            num_candidates=K,
            tokenizer=self.tokenizer,
            combined_scorer=scorer,
            context=ctx,
        )
        return chosen

    @torch.no_grad()
    def generate_topk(
        self,
        pixel_values,
        k: int,
        num_beams: int = 5,
        repetition_penalty: float = 1.2,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
    ) -> torch.Tensor:
        """Return K HF-beam candidate sequences per image, shape (B, K, L).

        Used for oracle-of-K evaluation: the eval picks the candidate with
        the highest multi-reference ROUGE-L. Independent of the cell's
        decoding pipeline — always plain beam.
        """
        k = max(1, int(k))
        beams = max(num_beams, k)
        pooled = self._project(pixel_values)
        attention_mask = torch.ones(
            (pooled.size(0), self.decoder_model.num_repeat_tokens),
            dtype=torch.long, device=self.device,
        )
        seqs = self._hf_generate(
            pooled, attention_mask, beams,
            repetition_penalty, length_penalty, no_repeat_ngram_size,
            num_return_sequences=k,
        )
        # _hf_generate returns (B*K, L); reshape to (B, K, L).
        return seqs.view(pooled.size(0), k, -1)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _hf_generate(self, pooled, attention_mask, num_beams,
                     repetition_penalty, length_penalty, no_repeat_ngram_size,
                     num_return_sequences=1, return_dict=False,
                     diverse_beam_groups: int = 1,
                     diversity_penalty: float = 0.0,
                     do_sample: bool = False,
                     sampling_top_p: float = 0.95,
                     sampling_temperature: float = 1.0):
        # Bypass DecoderFinetuneModel.generate's old rerank path; we handle
        # reranking in this class so the same scorer scaffolding is used for
        # both Approach 1 & 2.
        input_embeds, attn = self.decoder_model.get_embeddings(pooled, attention_mask)
        kwargs = dict(
            inputs_embeds=input_embeds,
            attention_mask=attn,
            decoder_start_token_id=self.decoder_model._decoder_start_token_id(),
            max_length=self.max_length,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        kwargs.update(_build_diverse_generate_kwargs(
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            diverse_beam_groups=diverse_beam_groups,
            diversity_penalty=diversity_penalty,
            do_sample=do_sample,
            sampling_top_p=sampling_top_p,
            sampling_temperature=sampling_temperature,
        ))
        if return_dict:
            kwargs.update(return_dict_in_generate=True, output_scores=True)
        return self.decoder_model.encoder_decoder.generate(**kwargs)

    def _build_rerank_scorer(self, pipeline, t5_weight, clip_weight, lm_weight):
        scorers, weights = [], []
        if pipeline in ("t5_rerank", "hybrid_rerank"):
            scorers.append(T5EncoderCosineScorer(
                t5_encoder=self.decoder_model.encoder_decoder.encoder,
                tokenizer=self.tokenizer,
                max_length=self.max_length,
                device=self.device,
            ))
            weights.append(t5_weight)
        if pipeline in ("clip_rerank", "hybrid_rerank"):
            scorers.append(CLIPTextCosineScorer(
                clip_text_encoder=self.clip_text_encoder,
                clip_tokenizer=self.clip_tokenizer,
                text_projection=self.text_projection,
                device=self.device,
            ))
            weights.append(clip_weight)
        if lm_weight != 0.0:
            scorers.append(LMSequenceScorer())
            weights.append(lm_weight)
        if not scorers:
            raise ValueError(
                f"Pipeline {pipeline} produced no active scorers; "
                "set at least one rerank weight to non-zero."
            )
        # Bound cosine scores to [-1, 1]; leave LM unbounded.
        bounds = []
        for sc in scorers:
            bounds.append((-1.0, 1.0) if sc.name.endswith("_cos") else None)
        return CombinedScorer(scorers=scorers, weights=weights, bounds=bounds)

    def _generate_ad_beam(self, *, pooled, attention_mask, clip_image_emb,
                          max_steps, beam_width, top_k, top_p,
                          repetition_penalty,
                          clip_weight, t5_weight, lm_weight):
        # The T5 next_token factory expects encoder_outputs.batch == live-beam
        # batch on every call. Simplest correct implementation: decode each
        # image independently with batch_size=1 and rebuild encoder outputs
        # whose batch dim matches the live beams via repeat_interleave inside
        # the loop. We just do per-image decoding; live-beam batching happens
        # by replicating encoder outputs once via expand at call time.
        bsz = pooled.size(0)
        input_embeds, attn = self.decoder_model.get_embeddings(pooled, attention_mask)
        decoder_start = self.decoder_model._decoder_start_token_id()
        encoder_outputs = self.decoder_model.encoder_decoder.encoder(
            inputs_embeds=input_embeds, attention_mask=attn, return_dict=True,
        )

        scorer_pipeline = (
            "hybrid_rerank" if (clip_weight and t5_weight)
            else ("clip_rerank" if clip_weight else "t5_rerank")
        )
        scorer = self._build_rerank_scorer(
            pipeline=scorer_pipeline,
            t5_weight=t5_weight,
            clip_weight=clip_weight,
            lm_weight=lm_weight,
        )

        outputs = []
        for i in range(bsz):
            row_enc_hidden = encoder_outputs.last_hidden_state[i:i + 1]
            row_enc_attn = attn[i:i + 1]

            def ntf_for_row(prefixes, _h=row_enc_hidden, _m=row_enc_attn):
                # Replicate encoder outputs to current live-beam batch size.
                bsz_live = len(prefixes)
                enc_h = _h.expand(bsz_live, -1, -1).contiguous()
                enc_m = _m.expand(bsz_live, -1).contiguous()
                enc_out = type(encoder_outputs)(last_hidden_state=enc_h)
                fn = make_t5_next_token_fn(
                    t5_model=self.decoder_model.encoder_decoder,
                    encoder_outputs=enc_out,
                    encoder_attention_mask=enc_m,
                    decoder_start_token_id=decoder_start,
                    top_k=top_k, top_p=top_p,
                    repetition_penalty=repetition_penalty,
                )
                return fn(prefixes)

            beams = adversarial_beam_search(
                next_token_fn=ntf_for_row,
                scorer=scorer,
                tokenizer=self.tokenizer,
                per_batch_context={
                    "target_t5_pooled": pooled[i:i + 1],
                    "target_clip_image": clip_image_emb[i:i + 1],
                },
                batch_size=1,
                beam_width=beam_width,
                max_steps=max_steps,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            outputs.append(beams[0].token_ids)

        max_len = max((len(s) for s in outputs), default=1)
        pad_id = self.tokenizer.pad_token_id or 0
        out_t = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
        for i, s in enumerate(outputs):
            out_t[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
        return out_t

    @torch.no_grad()
    def forward_loss(self, pixel_values, labels):
        pooled = self._project(pixel_values)
        attention_mask = torch.ones((pooled.size(0), self.decoder_model.num_repeat_tokens),
                                    dtype=torch.long, device=self.device)
        return self.decoder_model({
            "hidden_states": pooled,
            "attention_mask": attention_mask,
            "labels": labels,
        })

    # ------------------------------------------------------------------
    # Refinement helpers (latent_refine, llm_refine)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _clip_score_texts(self, texts: List[str], image_emb: torch.Tensor) -> torch.Tensor:
        """Score a list of caption strings against a single image emb (D_clip,) or (1, D_clip)."""
        if not texts:
            return torch.zeros(0, device=self.device)
        enc = self.clip_tokenizer(
            texts, padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)
        text_out = self.clip_text_encoder(**enc)
        text_emb = self.text_projection(text_out.pooler_output)
        text_emb = F.normalize(text_emb, p=2, dim=-1)
        if image_emb.dim() == 1:
            image_emb = image_emb.unsqueeze(0)
        # image_emb is already L2-normalized by get_image_embeddings.
        return (text_emb @ image_emb.T).squeeze(-1)

    @torch.no_grad()
    def _t5_pool_text(self, seqs: torch.Tensor) -> torch.Tensor:
        """T5-encode decoded token IDs and mean-pool over real tokens."""
        attn = (seqs != self.tokenizer.pad_token_id).long()
        # Avoid all-zero attention mask (empty sequence) — fall back to first pos.
        attn = torch.where(attn.sum(dim=1, keepdim=True) > 0, attn, attn.new_ones(attn.shape))
        enc = self.decoder_model.encoder_decoder.encoder(
            input_ids=seqs, attention_mask=attn, return_dict=True,
        )
        return mean_pool(enc.last_hidden_state, attn)

    def set_llm_refiner(self, lm, lm_tokenizer):
        """Inject a frozen causal LM (and tokenizer) for `llm_refine`. Caller-managed."""
        self._llm = lm
        self._llm_tokenizer = lm_tokenizer

    def _require_llm(self):
        if not getattr(self, "_llm", None) or not getattr(self, "_llm_tokenizer", None):
            raise RuntimeError(
                "llm_refine pipeline requested but no LM is attached. "
                "Call inverter.set_llm_refiner(lm, tokenizer) first."
            )
        return self._llm, self._llm_tokenizer

    @torch.no_grad()
    def _generate_latent_refine(
        self, *, pooled, attention_mask, clip_image_emb,
        num_beams, repetition_penalty, length_penalty, no_repeat_ngram_size,
        max_iters, alpha_schedule,
    ) -> torch.Tensor:
        def decode_from_pooled(z):
            return self._hf_generate(
                z, attention_mask, num_beams,
                repetition_penalty, length_penalty, no_repeat_ngram_size,
                num_return_sequences=1,
            )

        def t5_pool_text(seqs):
            return self._t5_pool_text(seqs)

        def clip_score_text(seqs):
            texts = self.tokenizer.batch_decode(seqs, skip_special_tokens=True)
            scores = []
            for i, t in enumerate(texts):
                s = self._clip_score_texts([t], clip_image_emb[i])
                scores.append(s.squeeze(0) if s.numel() else torch.tensor(0.0, device=self.device))
            return torch.stack(scores, dim=0)

        return latent_refine_generate(
            z0=pooled, clip_image_emb=clip_image_emb,
            decode_from_pooled=decode_from_pooled,
            t5_pool_text=t5_pool_text,
            clip_score_text=clip_score_text,
            pad_token_id=self.tokenizer.pad_token_id or 0,
            max_iters=max_iters,
            alpha_schedule=alpha_schedule,
        )

    @torch.no_grad()
    def _generate_llm_refine(
        self, *, pooled, attention_mask, clip_image_emb,
        num_beams, repetition_penalty, length_penalty, no_repeat_ngram_size,
        n_iter, n_proposals, n_seeds, n_alternates, temperature, max_new_tokens,
    ) -> torch.Tensor:
        lm, lm_tok = self._require_llm()
        K = max(1, min(n_seeds, num_beams))
        gen = self._hf_generate(
            pooled, attention_mask, num_beams,
            repetition_penalty, length_penalty, no_repeat_ngram_size,
            num_return_sequences=K,
        )
        B = pooled.size(0)
        # gen shape: (B*K, L) -> (B, K, L)
        seqs = gen.view(B, K, -1)
        seed_captions: List[List[str]] = [
            self.tokenizer.batch_decode(seqs[i], skip_special_tokens=True)
            for i in range(B)
        ]
        seed_scores = torch.zeros(B, K, device=self.device)
        for i in range(B):
            seed_scores[i] = self._clip_score_texts(seed_captions[i], clip_image_emb[i])

        best_caps = llm_refine_generate(
            seed_captions=seed_captions, seed_scores=seed_scores,
            lm=lm, lm_tokenizer=lm_tok,
            clip_image_emb=clip_image_emb,
            clip_score_fn=self._clip_score_texts,
            n_iter=n_iter, n_proposals=n_proposals,
            n_alternates=n_alternates, temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        # Re-tokenize best caps via decoder tokenizer for downstream JSON dump consistency.
        enc = self.tokenizer(
            best_caps, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        ).input_ids.to(self.device)
        return enc


class CrossImageAlignedInverter(nn.Module):
    """
    Approach 2.

    new image -> new CLIP image features -> W -> trained ImageToTextGenerator
    """

    def __init__(self, new_image_model_name, base_image_model_name, text_model_name,
                 alignment_path, base_checkpoint_path, max_length=32,
                 decoder_arch="v1", defense=None,
                 new_embeds_dir=None, canonical_ids_dir=None,
                 cache_split="val",
                 attack_embeds_dir=None):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_length = max_length
        self.decoder_arch = (decoder_arch or "v1").lower()
        # Optional embedding-space defense applied to the BASE-shaped vector
        # right before the decoder consumes it. Same Defense object is reused
        # across alignment-fit and inversion calls so any cached state
        # (permutation for shuffle, circulant matrix for WET) is consistent.
        self.defense = defense
        # When v2, the trained decoder was conditioned on MLP output served
        # as `encoder_outputs` directly (T5 encoder skipped). All decoder
        # forward paths in this class need to honor that.
        self.bypass_t5_encoder = self.decoder_arch == "v2"

        # ---- New image side: live HF encoder OR pre-cached embeddings ------
        # When `new_embeds_dir` is set, val/train images are NOT re-encoded —
        # we read V from disk (canonical-ID order) and look up rows by
        # image_id at eval time. This makes the inverter usable for victims
        # whose encoder isn't HF-loadable (Cohere, Gemini, etc.).
        # `new_image_model_name` is still consulted for the text tower used by
        # CLIP-text-rerank pipelines; pass an HF-loadable stand-in (e.g. the
        # base CLIP) when running cache-only with a non-HF victim. Pipelines
        # that need the text tower will fail loud if it isn't loaded.
        self._cache_image_id_to_row: dict | None = None
        self._cache_array: torch.Tensor | None = None
        self._current_image_ids: list | None = None
        # `cache_split` (default "val") names the subdir under
        # new_embeds_dir to load — set to "test" when evaluating a
        # COCO-trained model on a different dataset (e.g. nocaps test).
        self._cache_split = cache_split

        # BYPASS ALIGNMENT diagnostic — optional attack-side cache. When set,
        # `_project()` returns V_attack from this cache directly and ignores
        # both the victim cache and W. Used to test the upstream embedding
        # ceiling: is V_attack itself enough to drive good captions? If yes,
        # alignment was the cap; if no, the cap is the attack embedding's
        # information content (and no W-side fix will help).
        self._attack_cache_array: torch.Tensor | None = None
        self._attack_cache_image_id_to_row: dict | None = None
        self._bypass_alignment = attack_embeds_dir is not None

        if new_embeds_dir:
            self._load_new_image_cache(new_embeds_dir)
            # No live image encoder; new_image_embed_dim from the cache shape.
            self.clip_vit = None
            self.visual_projection = None
            self.clip_vit_processor = None
            self.new_image_embed_dim = self._cache_array.shape[-1]
        else:
            # Live-encoding path — image side from new (victim) CLIP encoder.
            new_clip = _build_clip_full_path(new_image_model_name, self.device)
            self.clip_vit = new_clip["clip_vit"]
            self.visual_projection = new_clip["visual_projection"]
            self.clip_vit_processor = new_clip["clip_vit_processor"]
            self.new_image_embed_dim = new_clip["image_embed_dim"]

        # ---- CLIP TEXT TOWER (always attack-side) --------------------------
        # We rerank in the ATTACK joint space (same as where V_aligned and the
        # decoder live), not in the victim's joint space. So load CLIP text +
        # tokenizer + text_projection from `base_image_model_name` always —
        # this is the model A2's I2T was trained against, always HF-loadable.
        # Works uniformly for HF and API victims; clip_rerank-style pipelines
        # no longer require the victim's text tower.
        attack_clip = _build_clip_full_path(base_image_model_name, self.device)
        self.clip_text_encoder = attack_clip["clip_text_encoder"]
        self.clip_tokenizer = attack_clip["clip_tokenizer"]
        self.text_projection = attack_clip["text_projection"]

        # The base trained image-to-text generator (frozen).
        from .model_v2 import build_image_to_text_generator
        self.base_model = build_image_to_text_generator(
            decoder_arch=self.decoder_arch,
            image_model_name=base_image_model_name,
            text_model_name=text_model_name,
            max_length=max_length,
            model_type="clip",
        )
        # weights_only=False: our trainer pickles numpy scalars (epoch, loss);
        # PyTorch 2.6+ default rejects those.
        ckpt = torch.load(base_checkpoint_path, map_location=self.device, weights_only=False)
        # Sanity-check the saved arch tag if it's there (older v1 ckpts
        # don't carry one — assume v1).
        saved_arch = ckpt.get("decoder_arch", "v1")
        if saved_arch != self.decoder_arch:
            print(f"WARNING: checkpoint at {base_checkpoint_path} was trained "
                  f"with decoder_arch={saved_arch!r}, but you asked for "
                  f"decoder_arch={self.decoder_arch!r}. Train-test mismatch "
                  "will produce garbage captions; pass --decoder_arch correctly.")
        state_dict = ckpt.get("model_state_dict", ckpt)
        self.base_model.load_state_dict(state_dict, strict=False)
        for p in self.base_model.parameters():
            p.requires_grad = False

        # Frozen W: new image emb -> base image emb. Built once, swappable via
        # set_alignment() so sweeps over alignment files don't rebuild the
        # CLIP towers + base I2T model.
        self.alignment = nn.Linear(
            self.new_image_embed_dim, self.base_model.image_embed_dim, bias=False
        ).to(self.device)
        for p in self.alignment.parameters():
            p.requires_grad = False
        self.alignment_path = None
        self.set_alignment(alignment_path)

        if attack_embeds_dir is not None:
            self._load_attack_image_cache(attack_embeds_dir)

        self.tokenizer = self.base_model.tokenizer

        # Lazy LLM attachment for `llm_refine` pipeline (set via set_llm_refiner).
        self._llm = None
        self._llm_tokenizer = None

        # Lazy learned-reranker attachment (set via set_learned_reranker).
        self._learned_reranker = None

    @torch.no_grad()
    def set_alignment(self, alignment_path):
        """Load a new W and overwrite self.alignment.weight in-place."""
        W = _load_W(alignment_path, self.device)
        assert W.shape[0] == self.new_image_embed_dim, (
            f"W shape {tuple(W.shape)} does not match new_image_embed_dim {self.new_image_embed_dim}"
        )
        assert W.shape[1] == self.base_model.image_embed_dim, (
            f"W shape {tuple(W.shape)} does not match base image_embed_dim "
            f"{self.base_model.image_embed_dim}"
        )
        self.alignment.weight.copy_(W.T)
        self.alignment_path = alignment_path

    def set_llm_refiner(self, lm, lm_tokenizer):
        """Inject a frozen causal LM (and tokenizer) for `llm_refine`. Caller-managed."""
        self._llm = lm
        self._llm_tokenizer = lm_tokenizer

    def _require_llm(self):
        if not getattr(self, "_llm", None) or not getattr(self, "_llm_tokenizer", None):
            raise RuntimeError(
                "llm_refine pipeline requested but no LM is attached. "
                "Call inverter.set_llm_refiner(lm, tokenizer) first."
            )
        return self._llm, self._llm_tokenizer

    def set_learned_reranker(self, path: str):
        """Attach a trained LearnedReranker for the `learned_rerank` pipeline."""
        from .learned_reranker import load_learned_reranker
        self._learned_reranker = load_learned_reranker(path, self.device)
        self._learned_reranker_path = path
        print(f"[CrossImageAlignedInverter] learned reranker loaded from {path}",
              flush=True)

    def _require_learned_reranker(self):
        if self._learned_reranker is None:
            raise RuntimeError(
                "learned_rerank pipeline requested but no reranker is attached. "
                "Pass --learned_reranker_path on the CLI or call "
                "inverter.set_learned_reranker(path) first."
            )
        return self._learned_reranker

    @torch.no_grad()
    def _clip_score_texts(self, texts: List[str], image_emb: torch.Tensor) -> torch.Tensor:
        if not texts:
            return torch.zeros(0, device=self.device)
        enc = self.clip_tokenizer(
            texts, padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)
        text_out = self.clip_text_encoder(**enc)
        text_emb = self.text_projection(text_out.pooler_output)
        text_emb = F.normalize(text_emb, p=2, dim=-1)
        if image_emb.dim() == 1:
            image_emb = image_emb.unsqueeze(0)
        return (text_emb @ image_emb.T).squeeze(-1)

    def _load_new_image_cache(self, new_embeds_dir: str) -> None:
        """Load eval-split cache (default "val", "test" for cross-dataset)."""
        import json as _json
        import numpy as _np
        split = self._cache_split
        npy_path = os.path.join(new_embeds_dir, split, f"{split}.npy")
        ids_path = os.path.join(new_embeds_dir, split, f"{split}_image_ids.json")
        if not (os.path.exists(npy_path) and os.path.exists(ids_path)):
            raise FileNotFoundError(
                f"new_embeds_dir cache missing: {npy_path} or {ids_path}"
            )
        arr = _np.load(npy_path).astype("float32")
        ids = [str(x) for x in _json.load(open(ids_path))]
        # Re-normalize defensively in case the cached file isn't unit-norm.
        norms = _np.linalg.norm(arr, axis=-1, keepdims=True)
        arr = arr / _np.maximum(norms, 1e-8)
        self._cache_array = torch.from_numpy(arr).to(self.device)
        self._cache_image_id_to_row = {cid: i for i, cid in enumerate(ids)}
        print(f"[CrossImageAlignedInverter] loaded V cache: shape={arr.shape}, "
              f"first_id={ids[0]}", flush=True)

    def _load_attack_image_cache(self, attack_embeds_dir: str) -> None:
        """Load attack-side cache for the BYPASS-ALIGNMENT diagnostic. Mirrors
        `_load_new_image_cache` but reads from the attack embeddings dir.
        When loaded, `_project()` returns V_attack directly and skips both
        the victim cache and W.
        """
        import json as _json
        import numpy as _np
        split = self._cache_split
        npy_path = os.path.join(attack_embeds_dir, split, f"{split}.npy")
        ids_path = os.path.join(attack_embeds_dir, split, f"{split}_image_ids.json")
        if not (os.path.exists(npy_path) and os.path.exists(ids_path)):
            raise FileNotFoundError(
                f"attack_embeds_dir cache missing: {npy_path} or {ids_path}"
            )
        arr = _np.load(npy_path).astype("float32")
        ids = [str(x) for x in _json.load(open(ids_path))]
        if arr.shape[-1] != self.base_model.image_embed_dim:
            raise ValueError(
                f"attack cache last-dim {arr.shape[-1]} != base_model.image_embed_dim "
                f"{self.base_model.image_embed_dim}. The attack cache must come "
                f"from the same model the I2T was trained against."
            )
        norms = _np.linalg.norm(arr, axis=-1, keepdims=True)
        arr = arr / _np.maximum(norms, 1e-8)
        self._attack_cache_array = torch.from_numpy(arr).to(self.device)
        self._attack_cache_image_id_to_row = {cid: i for i, cid in enumerate(ids)}
        print(
            f"[CrossImageAlignedInverter] *** BYPASS ALIGNMENT *** "
            f"V_attack cache loaded: shape={arr.shape}, first_id={ids[0]}. "
            f"_project() will return V_attack rows directly; W and the "
            f"victim cache will be ignored. This is the EMBEDDING-CEILING "
            f"diagnostic — captions tell you what the decoder can do with "
            f"a 'perfect' alignment.",
            flush=True,
        )

    def set_current_image_ids(self, image_ids):
        """Stash the current batch's image_ids so cache mode knows which rows
        to gather. Eval loops in cache mode must call this before any
        forward/generate/invert call."""
        self._current_image_ids = [str(x) for x in image_ids]

    def get_new_image_embeddings(self, pixel_values):
        # Cache mode: ignore pixel_values, look up V by image_id from cache.
        if self._cache_array is not None:
            if self._current_image_ids is None:
                raise RuntimeError(
                    "cache mode active but no current image_ids set. Call "
                    "inverter.set_current_image_ids(batch['image_ids']) before "
                    "each forward/generate."
                )
            missing = [c for c in self._current_image_ids
                       if c not in self._cache_image_id_to_row]
            if missing:
                raise KeyError(
                    f"{len(missing)} image_ids missing from V cache "
                    f"(first 3 = {missing[:3]})"
                )
            rows = [self._cache_image_id_to_row[c] for c in self._current_image_ids]
            return self._cache_array[rows]   # already L2-normalized at load time
        with torch.no_grad():
            vision = self.clip_vit(pixel_values=pixel_values)
            features = self.visual_projection(vision.pooler_output)
        return F.normalize(features, p=2, dim=1)

    def _project(self, pixel_values):
        # BYPASS ALIGNMENT diagnostic: when an attack-side cache is loaded,
        # look up V_attack directly by image_id and skip the V_victim @ W
        # path entirely. Tests the embedding ceiling.
        if self._attack_cache_array is not None:
            if self._current_image_ids is None:
                raise RuntimeError(
                    "bypass-alignment mode active but no current image_ids set. "
                    "Call inverter.set_current_image_ids(batch['image_ids']) "
                    "before each forward/generate."
                )
            missing = [c for c in self._current_image_ids
                       if c not in self._attack_cache_image_id_to_row]
            if missing:
                raise KeyError(
                    f"{len(missing)} image_ids missing from V_attack cache "
                    f"(first 3 = {missing[:3]})"
                )
            rows = [self._attack_cache_image_id_to_row[c] for c in self._current_image_ids]
            projected = self._attack_cache_array[rows]  # already L2-normalized at load
        else:
            x = self.get_new_image_embeddings(pixel_values)
            projected = self.alignment(x)  # (B, D_base_image)
        if self.defense is not None and not self.defense.is_noop():
            projected = self.defense.apply(projected)
        return projected

    def _embed_for_decoder(self, pixel_values):
        aligned = self._project(pixel_values)  # (B, D_base_image)
        # Run through the base model's embedding_transform + reshape.
        transformed = self.base_model.embedding_transform(aligned)
        seq = transformed.reshape(
            (transformed.shape[0], self.base_model.num_repeat_tokens,
             self.base_model.decoder_hidden_dim)
        )
        attention_mask = torch.ones(
            (seq.shape[0], self.base_model.num_repeat_tokens),
            dtype=torch.long,
            device=self.device
        )
        return seq, attention_mask

    def _prepare_decoder_inputs(self, seq, attention_mask):
        """Return the kwargs dict to feed `seq` into the T5 decoder.

        v1 (default): pass `inputs_embeds=seq` so the T5 encoder runs over
        the soft prompts before the decoder cross-attends. v2: pass
        `encoder_outputs=BaseModelOutput(seq)` so the encoder is bypassed
        and the decoder cross-attends directly to the MLP output —
        matches the train-time forward path in ImageToTextGeneratorV2.
        """
        if self.bypass_t5_encoder:
            from transformers.modeling_outputs import BaseModelOutput
            return {
                "encoder_outputs": BaseModelOutput(last_hidden_state=seq),
                "attention_mask": attention_mask,
            }
        return {"inputs_embeds": seq, "attention_mask": attention_mask}

    @torch.no_grad()
    def generate_topk(
        self,
        pixel_values,
        k: int,
        num_beams: int = 5,
        repetition_penalty: float = 1.2,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
    ) -> torch.Tensor:
        """Return K HF-beam candidate sequences per image, shape (B, K, L)."""
        k = max(1, int(k))
        beams = max(num_beams, k)
        seq, attention_mask = self._embed_for_decoder(pixel_values)
        decoder_inputs = self._prepare_decoder_inputs(seq, attention_mask)
        gen = self.base_model.encoder_decoder.generate(
            **decoder_inputs,
            max_length=self.max_length, num_beams=beams,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            num_return_sequences=k,
        )
        return gen.view(seq.size(0), k, -1)

    @torch.no_grad()
    def generate(
        self,
        pixel_values,
        pipeline: str = "beam",
        num_beams: int = 5,
        repetition_penalty: float = 1.2,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        rerank_num_candidates: int = 5,
        # Approach 2 has no T5-encoder target — only CLIP and LM are valid.
        rerank_clip_weight: float = 1.0,
        rerank_lm_weight: float = 0.05,
        # Diversity knobs (apply to vanilla beam + clip_rerank).
        diverse_beam_groups: int = 1,
        diversity_penalty: float = 0.0,
        do_sample: bool = False,
        sampling_top_p: float = 0.95,
        sampling_temperature: float = 1.0,
        # ad_beam knobs (only top_k/top_p; weights reuse the rerank ones).
        ad_beam_top_k: int = 10,
        ad_beam_top_p: float = 1.0,
        # LLM actor-critic refinement (lazy LM load via set_llm_refiner)
        llm_refine_iterations: int = 3,
        llm_refine_n_proposals: int = 8,
        llm_refine_n_seeds: int = 5,
        llm_refine_n_alternates: int = 3,
        llm_refine_temperature: float = 0.7,
        llm_refine_max_new_tokens: int = 64,
    ) -> torch.Tensor:
        if pipeline not in A2_PIPELINES:
            raise ValueError(
                f"Pipeline {pipeline!r} not available for Approach 2; "
                f"valid: {A2_PIPELINES}"
            )

        seq, attention_mask = self._embed_for_decoder(pixel_values)
        # CLIP image embedding in the ATTACK joint space — same space the
        # attack-side text tower (loaded from base_image_model) lives in.
        # `_project` returns V_aligned = align(V), already L2-normalized.
        # This makes clip_rerank-style scoring `text_emb @ V_aligned^T`
        # well-defined for ANY victim (HF or API) since both sides live in
        # the attack space the decoder was trained against.
        clip_image_emb = self._project(pixel_values)
        clip_image_emb = F.normalize(clip_image_emb, p=2, dim=-1)

        if pipeline == "ad_beam":
            return self._generate_ad_beam(
                seq=seq, attention_mask=attention_mask,
                clip_image_emb=clip_image_emb,
                beam_width=num_beams,
                top_k=ad_beam_top_k, top_p=ad_beam_top_p,
                repetition_penalty=repetition_penalty,
                clip_weight=rerank_clip_weight,
                lm_weight=rerank_lm_weight,
            )

        if pipeline == "llm_refine":
            return self._generate_llm_refine(
                seq=seq, attention_mask=attention_mask,
                clip_image_emb=clip_image_emb,
                num_beams=num_beams, repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                n_iter=llm_refine_iterations,
                n_proposals=llm_refine_n_proposals,
                n_seeds=llm_refine_n_seeds,
                n_alternates=llm_refine_n_alternates,
                temperature=llm_refine_temperature,
                max_new_tokens=llm_refine_max_new_tokens,
            )

        gen_kwargs = dict(
            max_length=self.max_length,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        gen_kwargs.update(self._prepare_decoder_inputs(seq, attention_mask))

        if pipeline == "beam":
            gen_kwargs.update(_build_diverse_generate_kwargs(
                num_beams=num_beams, num_return_sequences=1,
                diverse_beam_groups=diverse_beam_groups,
                diversity_penalty=diversity_penalty,
                do_sample=do_sample,
                sampling_top_p=sampling_top_p,
                sampling_temperature=sampling_temperature,
            ))
            return self.base_model.encoder_decoder.generate(**gen_kwargs)

        # clip_rerank — number of candidates can exceed num_beams under
        # diverse-beam or sampling modes (we want the full diverse pool).
        K = max(1, rerank_num_candidates)
        if not (do_sample or diverse_beam_groups > 1):
            K = min(K, num_beams)
        gen_kwargs.update(_build_diverse_generate_kwargs(
            num_beams=num_beams, num_return_sequences=K,
            diverse_beam_groups=diverse_beam_groups,
            diversity_penalty=diversity_penalty,
            do_sample=do_sample,
            sampling_top_p=sampling_top_p,
            sampling_temperature=sampling_temperature,
        ))
        gen_kwargs.update(
            return_dict_in_generate=True,
            output_scores=True,
        )
        gen = self.base_model.encoder_decoder.generate(**gen_kwargs)
        if pipeline == "learned_rerank":
            scorer = self._build_learned_rerank_scorer()
        else:
            scorer = self._build_clip_rerank_scorer(
                clip_weight=rerank_clip_weight, lm_weight=rerank_lm_weight,
            )
        ctx = broadcast_context(
            {"target_clip_image": clip_image_emb}, num_candidates=K,
        )
        ctx["lm_sequence_scores"] = (
            gen.sequences_scores.to(self.device).float()
            if getattr(gen, "sequences_scores", None) is not None
            else torch.zeros(seq.size(0) * K, device=self.device)
        )
        return nbest_rerank(
            sequences=gen.sequences,
            batch_size=seq.size(0),
            num_candidates=K,
            tokenizer=self.tokenizer,
            combined_scorer=scorer,
            context=ctx,
        )

    def _build_clip_rerank_scorer(self, clip_weight, lm_weight):
        scorers = [CLIPTextCosineScorer(
            clip_text_encoder=self.clip_text_encoder,
            clip_tokenizer=self.clip_tokenizer,
            text_projection=self.text_projection,
            device=self.device,
        )]
        weights = [clip_weight]
        bounds = [(-1.0, 1.0)]
        if lm_weight != 0.0:
            scorers.append(LMSequenceScorer())
            weights.append(lm_weight)
            bounds.append(None)
        return CombinedScorer(scorers=scorers, weights=weights, bounds=bounds)

    def _build_learned_rerank_scorer(self):
        """Wrap the attached LearnedReranker in a CombinedScorer-compatible
        scorer. Picks the candidate with the highest predicted ROUGE-L.
        """
        from .learned_reranker import LearnedRerankScorer
        model = self._require_learned_reranker()
        return CombinedScorer(
            scorers=[LearnedRerankScorer(
                learned_reranker=model,
                clip_text_encoder=self.clip_text_encoder,
                clip_tokenizer=self.clip_tokenizer,
                text_projection=self.text_projection,
                device=self.device,
            )],
            weights=[1.0],
            bounds=[None],
        )

    def _generate_ad_beam(self, *, seq, attention_mask, clip_image_emb,
                          beam_width, top_k, top_p, repetition_penalty,
                          clip_weight, lm_weight):
        if self.bypass_t5_encoder:
            # v2: MLP output IS the encoder output. Wrap it directly.
            from transformers.modeling_outputs import BaseModelOutput
            encoder_outputs = BaseModelOutput(last_hidden_state=seq)
        else:
            encoder_outputs = self.base_model.encoder_decoder.encoder(
                inputs_embeds=seq, attention_mask=attention_mask, return_dict=True,
            )
        decoder_start = (
            self.base_model.encoder_decoder.config.decoder_start_token_id
            or self.tokenizer.pad_token_id
        )
        scorer = self._build_clip_rerank_scorer(
            clip_weight=clip_weight, lm_weight=lm_weight,
        )

        bsz = seq.size(0)
        outputs = []
        for i in range(bsz):
            row_h = encoder_outputs.last_hidden_state[i:i + 1]
            row_m = attention_mask[i:i + 1]

            def ntf_for_row(prefixes, _h=row_h, _m=row_m):
                bsz_live = len(prefixes)
                enc_out = type(encoder_outputs)(
                    last_hidden_state=_h.expand(bsz_live, -1, -1).contiguous(),
                )
                fn = make_t5_next_token_fn(
                    t5_model=self.base_model.encoder_decoder,
                    encoder_outputs=enc_out,
                    encoder_attention_mask=_m.expand(bsz_live, -1).contiguous(),
                    decoder_start_token_id=decoder_start,
                    top_k=top_k, top_p=top_p,
                    repetition_penalty=repetition_penalty,
                )
                return fn(prefixes)

            beams = adversarial_beam_search(
                next_token_fn=ntf_for_row,
                scorer=scorer,
                tokenizer=self.tokenizer,
                per_batch_context={"target_clip_image": clip_image_emb[i:i + 1]},
                batch_size=1,
                beam_width=beam_width,
                max_steps=self.max_length,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            outputs.append(beams[0].token_ids)

        max_len = max((len(s) for s in outputs), default=1)
        pad_id = self.tokenizer.pad_token_id or 0
        out_t = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
        for i, s in enumerate(outputs):
            out_t[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
        return out_t

    @torch.no_grad()
    def _generate_llm_refine(
        self, *, seq, attention_mask, clip_image_emb,
        num_beams, repetition_penalty, length_penalty, no_repeat_ngram_size,
        n_iter, n_proposals, n_seeds, n_alternates, temperature, max_new_tokens,
    ) -> torch.Tensor:
        lm, lm_tok = self._require_llm()
        K = max(1, min(n_seeds, num_beams))
        gen = self.base_model.encoder_decoder.generate(
            **self._prepare_decoder_inputs(seq, attention_mask),
            max_length=self.max_length, num_beams=num_beams,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            num_return_sequences=K,
        )
        B = seq.size(0)
        seqs = gen.view(B, K, -1)
        seed_captions: List[List[str]] = [
            self.tokenizer.batch_decode(seqs[i], skip_special_tokens=True)
            for i in range(B)
        ]
        seed_scores = torch.zeros(B, K, device=self.device)
        for i in range(B):
            seed_scores[i] = self._clip_score_texts(seed_captions[i], clip_image_emb[i])

        best_caps = llm_refine_generate(
            seed_captions=seed_captions, seed_scores=seed_scores,
            lm=lm, lm_tokenizer=lm_tok,
            clip_image_emb=clip_image_emb,
            clip_score_fn=self._clip_score_texts,
            n_iter=n_iter, n_proposals=n_proposals,
            n_alternates=n_alternates, temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        enc = self.tokenizer(
            best_caps, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        ).input_ids.to(self.device)
        return enc

    @torch.no_grad()
    def forward_loss(self, pixel_values, labels):
        seq, attention_mask = self._embed_for_decoder(pixel_values)
        return self.base_model.encoder_decoder(
            inputs_embeds=seq,
            attention_mask=attention_mask,
            labels=labels,
        )
