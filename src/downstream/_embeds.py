"""Shared embedding helpers — load CLIP, embed images (defended), embed text (clean)."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from src.inversion_utils import load_hf_clip_modules


class CLIPDefenseEmbedder:
    """Load a CLIP, expose `embed_images` (defended) + `embed_texts` (clean).

    The defense is applied to *image* embeddings only; text embeddings are
    used as the unmodified retrieval / classification target. Matches the
    threat model in eval_aligned.py where the victim defends image-side
    embeddings before exposing them.
    """

    def __init__(self, clip_model_name: str, defense=None,
                 device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.defense = defense
        self.clip_model_name = clip_model_name

        (clip_vit, clip_text_encoder,
         clip_tokenizer, clip_vit_processor,
         visual_projection, text_projection) = load_hf_clip_modules(
            clip_model_name, self.device
        )
        self.clip_vit = clip_vit
        self.clip_text_encoder = clip_text_encoder
        self.clip_tokenizer = clip_tokenizer
        self.clip_vit_processor = clip_vit_processor
        self.visual_projection = visual_projection
        self.text_projection = text_projection

        for m in (clip_vit, clip_text_encoder, visual_projection, text_projection):
            for p in m.parameters():
                p.requires_grad = False
            m.eval()

        # Probe joint dim by running a single fake image / text.
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=self.device)
            try:
                feat = visual_projection(clip_vit(pixel_values=dummy).pooler_output)
            except Exception:
                # Open-clip wrapper path.
                feat = visual_projection(clip_vit(pixel_values=dummy).pooler_output)
            self.embed_dim = feat.shape[-1]

    @torch.no_grad()
    def embed_images(self, images: List[Image.Image], batch_size: int = 64,
                     apply_defense: bool = True) -> torch.Tensor:
        """Return (N, D) L2-normalized image embeddings, optionally defended."""
        out = []
        for i in tqdm(range(0, len(images), batch_size),
                      desc="img-embed", leave=False):
            batch = images[i:i + batch_size]
            pv = self.clip_vit_processor(
                images=batch, return_tensors="pt"
            ).pixel_values.to(self.device)
            vision = self.clip_vit(pixel_values=pv)
            feats = self.visual_projection(vision.pooler_output)
            feats = F.normalize(feats, p=2, dim=-1)
            if apply_defense and self.defense is not None and not self.defense.is_noop():
                feats = self.defense.apply(feats)
                # Re-normalize after defenses that don't enforce unit norm
                # (LapMech leaves output un-normalized by upstream design).
                norms = feats.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
                feats = feats / norms
            out.append(feats.cpu())
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def embed_texts(self, texts: List[str], batch_size: int = 256) -> torch.Tensor:
        """Return (N, D) L2-normalized text embeddings (no defense)."""
        out = []
        for i in tqdm(range(0, len(texts), batch_size),
                      desc="txt-embed", leave=False):
            batch = texts[i:i + batch_size]
            enc = self.clip_tokenizer(
                batch, padding=True, truncation=True, return_tensors="pt"
            ).to(self.device)
            text_out = self.clip_text_encoder(**enc)
            feats = self.text_projection(text_out.pooler_output)
            feats = F.normalize(feats, p=2, dim=-1)
            out.append(feats.cpu())
        return torch.cat(out, dim=0)
