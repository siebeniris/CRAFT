"""Convert nlphuji/flickr30k (HuggingFace) → local layout for our pipeline.

The HF dataset ships ALL 31,014 images under a single split called "test"
with a `split` column that mirrors the Karpathy train/val/test partition.
Per the user spec we ignore the Karpathy sizes and re-split deterministically:

    val   = 500 images
    test  = 500 images
    train = the remaining ~30,014 images

Writes (under --output_dir, default `data/flickr30k/`):

    images/<filename>          # the original .jpg, copied unchanged
    train_dict.json
    val_dict.json
    test_dict.json
    flickr30k_prep_meta.json   # split sizes, seed, source revision

JSON schema (each split):
    {
      "<image_id>": { "caption": ["<cap1>", "<cap2>", ...] },
      ...
    }

`image_id` is the filename without `.jpg`. ImageTextDataset constructs
`<image_dir>/<image_id>.jpg` so the paths line up automatically.

Usage (inside the LUMI singularity image):
    python -m src.data_prep.prep_flickr30k \\
        --output_dir data/flickr30k \\
        --val_size 500 --test_size 500 \\
        --seed 42

Re-running is idempotent — the same seed deterministically produces the
same train/val/test partition, and existing image files are kept.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Optional

from PIL import Image
from tqdm import tqdm


_IMAGE_FIELDS = ("image", "img", "Image")
_CAPTION_FIELDS = ("caption", "captions", "Caption", "sentences")
_FILENAME_FIELDS = ("filename", "img_name", "image_name", "image_id", "img_id")


def _autodetect_field(features, candidates) -> Optional[str]:
    for f in candidates:
        if f in features:
            return f
    return None


def _coerce_captions(value) -> list[str]:
    """Always return a list of cleaned non-empty captions."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _save_image(img, path: str, fmt: str = "JPEG", quality: int = 92):
    if isinstance(img, str):
        img = Image.open(img)
    if not isinstance(img, Image.Image):
        raise TypeError(f"Expected PIL.Image-like, got {type(img).__name__}")
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(path, format=fmt, quality=quality, optimize=True)


def _derive_image_id(row, filename_field: str, idx: int) -> str:
    raw = row.get(filename_field) if filename_field else None
    if not raw:
        return f"img_{idx:08d}"
    s = str(raw)
    if s.lower().endswith((".jpg", ".jpeg", ".png")):
        s = os.path.splitext(s)[0]
    return s


def _process_indices(
    ds, indices, split_name: str, images_dir: str,
    image_field: str, caption_field: str, filename_field: str,
    overwrite_images: bool,
) -> dict:
    out: dict = {}
    skipped_no_cap = 0
    skipped_dupe = 0

    for i in tqdm(indices, desc=f"writing {split_name}"):
        row = ds[i]
        captions = _coerce_captions(row.get(caption_field))
        if not captions:
            skipped_no_cap += 1
            continue

        image_id = _derive_image_id(row, filename_field, i)
        if image_id in out:
            # Duplicate id within the chosen indices — extremely unlikely, but
            # if the source has dupes we keep the first.
            skipped_dupe += 1
            continue

        img = row.get(image_field)
        if img is None:
            skipped_no_cap += 1
            continue

        out_path = os.path.join(images_dir, f"{image_id}.jpg")
        if overwrite_images or not os.path.exists(out_path):
            _save_image(img, out_path)

        out[image_id] = {"caption": captions}

    if skipped_no_cap:
        print(f"  [{split_name}] skipped {skipped_no_cap} rows without caption/image")
    if skipped_dupe:
        print(f"  [{split_name}] skipped {skipped_dupe} duplicate image_ids")
    return out


def main():
    p = argparse.ArgumentParser(description="Prep nlphuji/flickr30k for our pipeline.")
    p.add_argument("--hf_dataset", default="nlphuji/flickr30k")
    p.add_argument("--hf_split", default="test",
                   help="The single HF split that holds all images "
                        "(nlphuji/flickr30k uses 'test' for the full set).")
    p.add_argument("--output_dir", default="data/flickr30k")
    p.add_argument("--val_size", type=int, default=500)
    p.add_argument("--test_size", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_total", type=int, default=0,
                   help="If >0, take only the first N rows of the source. "
                        "Useful for smoke tests.")
    p.add_argument("--image_field", default=None)
    p.add_argument("--caption_field", default=None)
    p.add_argument("--filename_field", default=None)
    p.add_argument("--overwrite_images", action="store_true",
                   help="Re-write image files even if they already exist.")
    args = p.parse_args()

    images_dir = os.path.join(args.output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: `datasets` is required. pip install datasets", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {args.hf_dataset!r} (split={args.hf_split!r})…")
    ds = load_dataset(args.hf_dataset, split=args.hf_split)
    feats = set(ds.features.keys())

    image_field = args.image_field or _autodetect_field(feats, _IMAGE_FIELDS)
    caption_field = args.caption_field or _autodetect_field(feats, _CAPTION_FIELDS)
    filename_field = args.filename_field or _autodetect_field(feats, _FILENAME_FIELDS)
    if not image_field or not caption_field:
        raise RuntimeError(
            f"Could not autodetect image/caption fields. Available: {sorted(feats)}. "
            f"Pass --image_field / --caption_field explicitly."
        )
    print(f"  image_field={image_field!r}  caption_field={caption_field!r}  "
          f"filename_field={filename_field!r}")
    print(f"  {len(ds):,} total rows")

    n_total = len(ds)
    if args.max_total > 0:
        n_total = min(n_total, args.max_total)

    if args.val_size + args.test_size >= n_total:
        raise ValueError(
            f"val_size + test_size ({args.val_size + args.test_size}) "
            f">= total rows ({n_total}); shrink the held-out splits."
        )

    rng = random.Random(args.seed)
    all_indices = list(range(n_total))
    rng.shuffle(all_indices)

    test_indices = sorted(all_indices[: args.test_size])
    val_indices = sorted(all_indices[args.test_size: args.test_size + args.val_size])
    train_indices = sorted(all_indices[args.test_size + args.val_size:])
    print(f"  split sizes (deterministic, seed={args.seed}): "
          f"train={len(train_indices)} val={len(val_indices)} test={len(test_indices)}")

    splits_meta: dict = {}
    for split_name, indices in (
        ("train", train_indices),
        ("val", val_indices),
        ("test", test_indices),
    ):
        out = _process_indices(
            ds, indices, split_name, images_dir,
            image_field, caption_field, filename_field,
            overwrite_images=args.overwrite_images,
        )
        out_path = os.path.join(args.output_dir, f"{split_name}_dict.json")
        with open(out_path, "w") as f:
            json.dump(out, f)
        # Canonical ID list (insertion-order = deterministic from --seed). The
        # embedding extractor reads this directly; without it,
        # `extract_embeds.py --data_root data/flickr30k` errors at startup.
        ids_path = os.path.join(args.output_dir, f"{split_name}_image_ids.json")
        with open(ids_path, "w") as f:
            json.dump(list(out.keys()), f)
        cap_counts = [len(v["caption"]) for v in out.values()]
        print(f"  wrote {out_path}  ({len(out)} images, "
              f"{sum(cap_counts)} captions, "
              f"avg {sum(cap_counts)/max(len(cap_counts),1):.1f} caps/img)")
        print(f"  wrote {ids_path}  ({len(out)} canonical IDs)")
        splits_meta[split_name] = {
            "n_images": len(out),
            "n_captions": sum(cap_counts),
            "first_id": next(iter(out), None),
        }

    meta = {
        "source": args.hf_dataset,
        "hf_split": args.hf_split,
        "seed": args.seed,
        "val_size": args.val_size,
        "test_size": args.test_size,
        "image_field": image_field,
        "caption_field": caption_field,
        "filename_field": filename_field,
        "splits": splits_meta,
    }
    with open(os.path.join(args.output_dir, "flickr30k_prep_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  meta -> {os.path.join(args.output_dir, 'flickr30k_prep_meta.json')}")


if __name__ == "__main__":
    main()
