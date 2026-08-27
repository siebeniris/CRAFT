"""
Approach 2 decoder — Phase 1 architecture (skip the T5 encoder).

Same components as `ImageToTextGenerator` (CLIP visual + frozen + MLP +
trainable T5 decoder) but the forward / generate paths bypass the
(frozen) T5 encoder and feed the MLP-projected image embeddings
directly to the T5 decoder via `encoder_outputs`.

Why this exists
---------------
In v1, every training step does `T5_encoder(MLP(image))` followed by
`T5_decoder(...)`. The encoder is frozen, so it doesn't learn — and the
input it sees (image-projected vectors, not natural text token
embeddings) is well outside its pretraining distribution. So the
encoder is mostly burning FLOPs while filtering the MLP's signal
through a frozen, irrelevant transformation. Skipping it:

    1. Halves the forward FLOPs.
    2. Removes a frozen bottleneck between the trainable MLP and the
       trainable decoder, so gradients flow more directly.
    3. Removes a text-shaped inductive bias the encoder would
       otherwise impose on image-shaped soft prompts.

State dict compatibility
------------------------
The trainable parameters of v2 are identical to v1's (same MLP, same
decoder, same frozen encoder kept around for state_dict reasons) — so
v1 checkpoints load into v2 and vice versa. The difference is purely
runtime behaviour. **However**, a v2-trained decoder has *learned* to
take MLP output directly; running its weights through v1 (which would
re-insert the encoder pass) creates a train-test mismatch and produces
garbage. Always run inference with the same `decoder_arch` the model
was trained with.
"""
from __future__ import annotations

import torch
from transformers.modeling_outputs import BaseModelOutput

from .model import ImageToTextGenerator


class ImageToTextGeneratorV2(ImageToTextGenerator):
    """v1's twin, with the T5 encoder forward bypassed."""

    DECODER_ARCH = "v2"

    def _wrap_as_encoder_outputs(self, transformed_embeddings):
        """Cast MLP output to a BaseModelOutput so T5's decoder sees it
        as if the encoder had already produced these hidden states."""
        return BaseModelOutput(last_hidden_state=transformed_embeddings)

    def _embed_image_as_seq(self, pixel_values):
        image_embeddings = self.get_image_embeddings(pixel_values)
        transformed_embeddings = self.embedding_transform(image_embeddings)
        transformed_embeddings = transformed_embeddings.reshape(
            (transformed_embeddings.shape[0],
             self.num_repeat_tokens, self.decoder_hidden_dim)
        )
        attention_mask = torch.ones(
            (transformed_embeddings.shape[0], self.num_repeat_tokens),
            device=self.device,
        )
        return transformed_embeddings, attention_mask

    def forward(self, pixel_values, labels):
        seq, attention_mask = self._embed_image_as_seq(pixel_values)
        return self.encoder_decoder(
            encoder_outputs=self._wrap_as_encoder_outputs(seq),
            attention_mask=attention_mask,
            labels=labels,
        )

    def generate(self, pixel_values):
        seq, attention_mask = self._embed_image_as_seq(pixel_values)
        return self.encoder_decoder.generate(
            encoder_outputs=self._wrap_as_encoder_outputs(seq),
            attention_mask=attention_mask,
            max_length=self.max_length,
            num_beams=3,
            repetition_penalty=2.0,
            length_penalty=2.0,
            early_stopping=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )


def build_image_to_text_generator(decoder_arch: str = "v1", **kwargs):
    """Factory: pick `ImageToTextGenerator` or `ImageToTextGeneratorV2`.

    Centralises the v1/v2 dispatch so callers (trainer.py, eval_aligned.py,
    aligned_eval.py) don't each need their own branch. Unknown values raise.
    """
    arch = (decoder_arch or "v1").lower()
    if arch in ("v1", "v1.0", "default"):
        return ImageToTextGenerator(**kwargs)
    if arch in ("v2", "v2.0", "skip_t5_encoder"):
        return ImageToTextGeneratorV2(**kwargs)
    raise ValueError(
        f"Unknown decoder_arch={decoder_arch!r}; expected one of "
        "'v1' (default, runs T5 encoder) or 'v2' (skips T5 encoder)."
    )
