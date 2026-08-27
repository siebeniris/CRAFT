"""
Convert a CelebA-with-attributes HuggingFace dataset → local layout used by
ImageTextDataset (src/image_inversion/dataset.py) + the defense pipeline's
attribute_classification task.

Writes (under --output_dir, default `data/celeba/`):

    images/<image_id>.jpg
    train_dict.json
    val_dict.json
    train_image_ids.json / val_image_ids.json   # canonical order; extract_embeds reads these
    attributes_meta.json

JSON schema per entry in *_dict.json:
    {
      "<image_id>": {
        "caption":    ["a photo of a person with <attr1>, <attr2>, ..."],
        "attributes": {"5_o_Clock_Shadow": 0, ..., "Young": 1}
      },
      ...
    }

The synthesized caption is mostly for symmetry with the other dataset layouts;
the actual utility task (attribute_classification) reads `attributes`, not
`caption`. The attack stage is typically SKIPPED for CelebA (no domain-trained
inverter), so the caption being weak is fine.

attributes_meta.json:
    {
      "names": ["5_o_Clock_Shadow", "Arched_Eyebrows", ..., "Young"],
      "templates": {
        "positive": "a photo of a person with {}",
        "negative": "a photo of a person without {}"
      }
    }

Usage
-----
Default to a public CelebA-attrs HF dataset; override --hf_dataset as needed.

    python -m src.data_prep.prep_celeba \\
        --hf_dataset tpremoli/CelebA-attrs \\
        --output_dir data/celeba \\
        --max_per_split 20000        # 0 = all

Then run the embedding extractor (uses the same ImageTextDataset loader as
ROCOv2 / Flickr30K) before launching the defense pipeline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Iterable, List, Optional

from PIL import Image
from tqdm import tqdm


# Standard CelebA 40-attribute names, in the canonical order used by the
# original CelebA release. The HF datasets normally expose these as columns,
# but as a fallback we use this list when the schema differs.
CELEBA_40 = [
    "5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes",
    "Bald", "Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair",
    "Blurry", "Brown_Hair", "Bushy_Eyebrows", "Chubby", "Double_Chin",
    "Eyeglasses", "Goatee", "Gray_Hair", "Heavy_Makeup", "High_Cheekbones",
    "Male", "Mouth_Slightly_Open", "Mustache", "Narrow_Eyes", "No_Beard",
    "Oval_Face", "Pale_Skin", "Pointy_Nose", "Receding_Hairline",
    "Rosy_Cheeks", "Sideburns", "Smiling", "Straight_Hair", "Wavy_Hair",
    "Wearing_Earrings", "Wearing_Hat", "Wearing_Lipstick", "Wearing_Necklace",
    "Wearing_Necktie", "Young",
]

_IMAGE_FIELDS = ("image", "img", "Image")


def _autodetect_image_field(features) -> Optional[str]:
    for f in _IMAGE_FIELDS:
        if f in features:
            return f
    return None


def _attribute_columns(features, attr_names: List[str]) -> List[str]:
    """Find which of the 40 attribute names exist as direct columns. Some HF
    revisions bundle them under a single 'attributes' field instead — we
    handle that path inline at row-iteration time."""
    return [n for n in attr_names if n in features]


def _save_image(img, path: str, fmt: str = "JPEG", quality: int = 92):
    if isinstance(img, str):
        img = Image.open(img)
    if not isinstance(img, Image.Image):
        raise TypeError(f"Expected PIL.Image-like, got {type(img).__name__}")
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(path, format=fmt, quality=quality, optimize=True)


def _row_attributes(row: dict, attr_names: List[str], direct_cols: List[str]) -> Optional[dict]:
    """Extract a {name: 0/1} dict from a single dataset row. Returns None if
    we can't find any usable attribute fields."""
    out: dict = {}
    if direct_cols:
        for n in attr_names:
            v = row.get(n)
            if v is None:
                continue
            out[n] = 1 if int(v) > 0 else 0
    elif "attributes" in row and isinstance(row["attributes"], (list, tuple)):
        vals = row["attributes"]
        if len(vals) == len(attr_names):
            for n, v in zip(attr_names, vals):
                out[n] = 1 if int(v) > 0 else 0
    elif "attributes" in row and isinstance(row["attributes"], dict):
        for n in attr_names:
            v = row["attributes"].get(n)
            if v is not None:
                out[n] = 1 if int(v) > 0 else 0
    return out if out else None


def _synth_caption(attrs: dict) -> str:
    """Cheap synthetic caption — never used for the utility task; only there
    so eval_aligned can still load the dataset structurally."""
    pos = [n.replace("_", " ").lower() for n, v in attrs.items() if v == 1]
    if not pos:
        return "a photo of a person"
    if len(pos) > 8:
        pos = pos[:8]
    return "a photo of a person with " + ", ".join(pos)


def _process_split(ds_split, split_name: str, images_dir: str,
                   image_field: str, direct_cols: List[str],
                   attr_names: List[str], max_per_split: int,
                   skip_existing_images: bool) -> dict:
    out: dict = {}
    iterator: Iterable = ds_split if max_per_split <= 0 else ds_split.take(max_per_split)
    try:                                  # streaming (IterableDataset) has no len()
        n_total = len(ds_split) if max_per_split <= 0 else min(max_per_split, len(ds_split))
    except TypeError:
        n_total = max_per_split if max_per_split > 0 else None
    for idx, row in enumerate(tqdm(iterator, total=n_total, desc=split_name)):
        attrs = _row_attributes(row, attr_names, direct_cols)
        if attrs is None:
            continue
        image_id = f"celeba_{split_name}_{idx:08d}"
        out_path = os.path.join(images_dir, f"{image_id}.jpg")
        if not (skip_existing_images and os.path.isfile(out_path)):
            try:
                _save_image(row[image_field], out_path)
            except Exception as exc:  # noqa: BLE001
                print(f"[skip] {image_id}: cannot save image — {exc}", file=sys.stderr)
                continue
        out[image_id] = {
            "caption": [_synth_caption(attrs)],
            "attributes": attrs,
        }
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hf_dataset", default="tpremoli/CelebA-attrs",
                   help="HuggingFace dataset id holding CelebA images + attrs.")
    p.add_argument("--hf_revision", default=None)
    p.add_argument("--output_dir", default="data/celeba")
    p.add_argument("--splits", nargs="+", default=["train", "validation"])
    p.add_argument("--max_per_split", type=int, default=0,
                   help="0 = full split; >0 caps for quick runs.")
    p.add_argument("--no_skip_existing_images", action="store_true")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--streaming", action="store_true",
                   help="Stream the HF dataset instead of downloading full splits "
                        "— avoids pulling all 162k train images just to keep a "
                        "capped subset. Order is preserved, so ids match a "
                        "non-streaming prep.")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    images_dir = os.path.join(args.output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "The `datasets` library is required (pip install datasets) "
            "or run inside the LUMI singularity image which already has it."
        ) from exc

    print(f"Loading {args.hf_dataset}"
          + (f"@{args.hf_revision}" if args.hf_revision else "") + " …")
    ds = load_dataset(args.hf_dataset, revision=args.hf_revision,
                      cache_dir=args.cache_dir, streaming=args.streaming)
    first = next((s for s in args.splits if s in ds), None)
    if first is None:
        raise SystemExit(f"None of {args.splits} in dataset. Available: {list(ds.keys())}")

    feats = ds[first].features
    image_field = _autodetect_image_field(feats)
    if image_field is None:
        raise SystemExit(
            f"Cannot find image column in {list(feats.keys())}. Override or "
            f"adapt _IMAGE_FIELDS in prep_celeba.py."
        )
    direct_cols = _attribute_columns(feats, CELEBA_40)
    if direct_cols:
        print(f"  attribute layout: direct columns ({len(direct_cols)}/40 present)")
    else:
        print(f"  attribute layout: nested under 'attributes' (no direct columns found)")

    split_map = {"train": "train", "validation": "val", "valid": "val", "val": "val", "test": "test"}
    summary = {}
    for hf_split in args.splits:
        if hf_split not in ds:
            print(f"[skip] split {hf_split!r} not in dataset")
            continue
        out_name = split_map.get(hf_split, hf_split)
        out = _process_split(
            ds_split=ds[hf_split], split_name=out_name, images_dir=images_dir,
            image_field=image_field, direct_cols=direct_cols,
            attr_names=CELEBA_40, max_per_split=args.max_per_split,
            skip_existing_images=not args.no_skip_existing_images,
        )
        json_path = os.path.join(args.output_dir, f"{out_name}_dict.json")
        with open(json_path, "w") as f:
            json.dump(out, f, ensure_ascii=False)
        # Canonical ID list (insertion order = HF iteration order, deterministic).
        # extract_embeds.py reads this; without it, the extractor errors at startup.
        ids_path = os.path.join(args.output_dir, f"{out_name}_image_ids.json")
        with open(ids_path, "w") as f:
            json.dump(list(out.keys()), f, ensure_ascii=False)
        size_mb = os.path.getsize(json_path) / (1024 * 1024)
        print(f"  {hf_split:>10} → {out_name:>5}_dict.json: {len(out):>7} entries ({size_mb:.1f} MB) + {out_name}_image_ids.json")
        summary[out_name] = {"n": len(out), "json": json_path}

    meta_path = os.path.join(args.output_dir, "attributes_meta.json")
    with open(meta_path, "w") as f:
        json.dump({
            "names": CELEBA_40,
            "templates": {
                "positive": "a photo of a person with {}",
                "negative": "a photo of a person without {}",
            },
        }, f, indent=2)
    print(f"Wrote {meta_path}")

    rec_path = os.path.join(args.output_dir, "celeba_prep_meta.json")
    with open(rec_path, "w") as f:
        json.dump({
            "hf_dataset": args.hf_dataset, "hf_revision": args.hf_revision,
            "image_field": image_field,
            "direct_attribute_columns": direct_cols,
            "splits": summary, "max_per_split": args.max_per_split,
        }, f, indent=2)
    print(f"Done. Use --dataset {args.output_dir} with the existing scripts.")


if __name__ == "__main__":
    main()
