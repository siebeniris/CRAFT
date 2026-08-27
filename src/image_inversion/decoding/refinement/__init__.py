"""
Iterative-refinement decoding pipelines (test-time compute).

These extend the modular decoding interface with two new pipelines that build
on top of an existing base pipeline (e.g. `beam` or `ad_beam`):

  - `latent_refine`: instance-level fixed-point iteration in the T5-pooled
    latent space. Re-encodes decoded text through T5 and blends it with the
    image-projected latent. See `latent_refine.py`.

  - `llm_refine`: text-domain actor-critic loop. A frozen causal LM proposes
    variations of the current best caption; CLIP scores them; the argmax is
    fed back. See `llm_refine.py`.

Each module is a pure function over (model bits, target context, knobs) and
holds no state, so the same callable can be invoked per-batch without
recreating internal scaffolding.
"""

from .latent_refine import latent_refine_generate
from .llm_refine import llm_refine_generate

__all__ = ["latent_refine_generate", "llm_refine_generate"]
