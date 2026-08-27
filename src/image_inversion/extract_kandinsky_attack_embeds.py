"""Extract Kandinsky-v2.2 attack image embeddings from COCO train/val/test images.

The Kandinsky 2.2 prior pipeline carries a CLIP-ViT-bigG/14 image encoder
(1280-dim, L2-normalized post-projection features). That's the attack space
we want to align victim embeddings INTO so we can feed the result directly
to the Kandinsky decoder (`KandinskyV22Pipeline`) to generate an image.

For each COCO split:
    1. Read the canonical image_ids list (matched to the existing victim caches).
    2. Load each image as PIL.
    3. Encode in batches via Kandinsky's image_processor + image_encoder.
    4. Save:
        <output_dir>/<split>/<split>.npy             # [N, 1280] float32
        <output_dir>/<split>/<split>_image_ids.json  # list[str]

By default the canonical image_ids are read from the existing victim embed
folders (so train order matches victim caches one-to-one). Override with
--ids_path if you need a different ordering.

Example:
    python -m src.image_inversion.extract_kandinsky_attack_embeds \\
        --image_dir data/coco2014captions/images \\
        --split train \\
        --canonical_ids_dir data/coco2014captions/embeds/victim_embeddings/cohere \\
        --output_dir data/coco2014captions/embeds/attack_embeddings/kandinsky \\
        --batch_size 16
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


def _resolve_image_path(image_dir: Path, image_id: str) -> Path:
    """Return the on-disk image path for a COCO image_id.

    COCO 2014 filenames follow `COCO_<split>_<padded_id>.jpg`, but the
    images may also be stored as plain `<image_id>.jpg`. We try the
    common patterns and return the first match.
    """
    candidates = [
        image_dir / f"{int(image_id)}.jpg",
        image_dir / f"{image_id}.jpg",
        image_dir / f"COCO_train2014_{int(image_id):012d}.jpg",
        image_dir / f"COCO_val2014_{int(image_id):012d}.jpg",
        image_dir / f"COCO_test2014_{int(image_id):012d}.jpg",
        image_dir / f"{int(image_id):012d}.jpg",
        image_dir / f"{int(image_id)}.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not locate image for id={image_id!r} under {image_dir}. "
        f"Tried: {[str(c.name) for c in candidates]}"
    )


def _load_canonical_ids(canonical_ids_dir: Path, split: str,
                        explicit_ids_path: str | None) -> List[str]:
    """Read the per-split canonical image_ids in their fixed order."""
    if explicit_ids_path:
        with open(explicit_ids_path) as f:
            ids = json.load(f)
        return [str(i) for i in ids]

    flat = canonical_ids_dir / f"{split}_image_ids.json"
    nested = canonical_ids_dir / split / f"{split}_image_ids.json"
    if flat.exists():
        ids_path = flat
    elif nested.exists():
        ids_path = nested
    else:
        raise FileNotFoundError(
            f"Canonical IDs not found at {flat} or {nested}. "
            "Pass --ids_path to point at the right file."
        )
    with open(ids_path) as f:
        ids = json.load(f)
    return [str(i) for i in ids]


@torch.no_grad()
def encode_images(image_paths: List[Path],
                  image_encoder, image_processor,
                  batch_size: int, device: torch.device,
                  dtype: torch.dtype) -> np.ndarray:
    """Run Kandinsky prior's CLIP-ViT-bigG image encoder on a list of images.

    Returns [N, 1280] float32 L2-normalized embeddings.
    """
    feats: List[np.ndarray] = []
    for start in tqdm(range(0, len(image_paths), batch_size), desc="encode"):
        paths = image_paths[start: start + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in paths]
        inputs = image_processor(images=imgs, return_tensors="pt").to(device, dtype)
        out = image_encoder(pixel_values=inputs.pixel_values)
        # Kandinsky's image_encoder is a CLIPVisionModelWithProjection;
        # the projected output is `image_embeds` (post-visual-projection).
        embeds = out.image_embeds
        embeds = F.normalize(embeds, p=2, dim=1)
        feats.append(embeds.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir", required=True,
                   help="COCO image directory (e.g. data/coco2014captions/images)")
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--canonical_ids_dir", default=None,
                   help="A victim embed root whose <split>/<split>_image_ids.json "
                        "we should follow for ordering. Either this or --ids_path "
                        "must be set.")
    p.add_argument("--ids_path", default=None,
                   help="Explicit path to <split>_image_ids.json overriding the lookup.")
    p.add_argument("--output_dir", required=True,
                   help="Root output dir; embeddings go to <output_dir>/<split>/.")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--prior_model", default="kandinsky-community/kandinsky-2-2-prior",
                   help="HF id of the Kandinsky prior (carries the image encoder).")
    p.add_argument("--dtype", default="float16",
                   choices=["float16", "float32", "bfloat16"])
    p.add_argument("--device", default=None,
                   help="cuda / cpu (default: auto)")
    args = p.parse_args()

    if not args.canonical_ids_dir and not args.ids_path:
        raise SystemExit("Pass either --canonical_ids_dir or --ids_path")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = {"float16": torch.float16, "float32": torch.float32,
             "bfloat16": torch.bfloat16}[args.dtype]

    image_dir = Path(args.image_dir)
    canonical_ids_dir = Path(args.canonical_ids_dir) if args.canonical_ids_dir else None
    out_root = Path(args.output_dir)
    out_split = out_root / args.split
    out_split.mkdir(parents=True, exist_ok=True)

    # 1. Resolve image_ids in canonical order.
    ids = _load_canonical_ids(canonical_ids_dir, args.split, args.ids_path)
    print(f"[{args.split}] {len(ids)} image_ids; first 3: {ids[:3]}")

    # 2. Resolve on-disk paths (fail loudly if any missing).
    paths = [_resolve_image_path(image_dir, iid) for iid in ids]

    # 3. Load Kandinsky prior; we only need its image_encoder + image_processor.
    print(f"Loading prior {args.prior_model} (dtype={args.dtype}) on {device}...")
    from diffusers import KandinskyV22PriorPipeline
    pipe_prior = KandinskyV22PriorPipeline.from_pretrained(
        args.prior_model, torch_dtype=dtype
    ).to(device)
    image_encoder = pipe_prior.image_encoder
    image_processor = pipe_prior.image_processor
    image_encoder.eval()
    for q in image_encoder.parameters():
        q.requires_grad = False

    # 4. Encode.
    feats = encode_images(
        paths, image_encoder, image_processor,
        batch_size=args.batch_size, device=device, dtype=dtype,
    )
    print(f"[{args.split}] embeddings shape: {feats.shape}, dtype={feats.dtype}")

    # 5. Save.
    npy_path = out_split / f"{args.split}.npy"
    ids_path = out_split / f"{args.split}_image_ids.json"
    np.save(npy_path, feats.astype(np.float32))
    with open(ids_path, "w") as f:
        json.dump(ids, f)
    print(f"saved {npy_path} and {ids_path}")


if __name__ == "__main__":
    main()
