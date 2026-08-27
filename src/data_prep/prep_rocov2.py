"""
Convert eltorio/ROCOv2-radiology (HuggingFace) → local COCO-style layout
that ImageTextDataset (src/image_inversion/dataset.py) expects.

Writes (under --output_dir, default `data/rocov2/`):

    images/<image_id>.jpg
    train_dict.json
    val_dict.json          # from HF "validation" split
    test_dict.json         # from HF "test" split (optional, off by default)

JSON schema for each split:
    {
      "<image_id>": { "caption": ["<single caption>"],
                       "cui": ["C0040405", ...] },   # UMLS concepts, if present
      ...
    }

ROCOv2 has exactly one caption per image (medical captions are singular),
so the `caption` field is always a length-1 list — this keeps the file
compatible with the multi-caption code path in dataset.py without forcing
a special case for "single-caption datasets" downstream.

Each image also carries 1-3 UMLS Concept Unique Identifiers (`cui`, 1,947
unique across the dataset). They power the cui_attack concept-detection target
in run_defense_pipeline (more fine-grained / sensitive than modality). The
field is omitted for images with no listed concepts. Disable with --cui_field ''.

Usage (inside the LUMI singularity image):
    python -m src.data_prep.prep_rocov2 \\
        --output_dir data/rocov2 \\
        --max_per_split 0          # 0 = all examples
    # Subsequent runs are idempotent; existing image files are kept.

The adapter auto-detects the dataset's image / caption / id fields. If the
upstream schema changes, override with --image_field / --caption_field /
--id_field.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Iterable, Optional

from PIL import Image
from tqdm import tqdm


# Field-name candidates we'll probe in order. The dataset card has used
# different names across HF revisions; this list covers the variants we've
# seen plus the most common conventions.
_IMAGE_FIELDS = ("image", "img", "Image")
_CAPTION_FIELDS = ("caption", "captions", "Caption", "text", "raw_text")
_ID_FIELDS = ("ID", "id", "image_id", "pmcid", "PMC_ID", "uuid")
# UMLS Concept Unique Identifiers (multi-label, 1-3 per image in ROCOv2).
_CUI_FIELDS = ("cui", "cuis", "CUIs", "concepts", "cui_codes")
# Some HF revisions have nested split names, this lets us map them.
_SPLIT_MAP = {
    "train": "train",
    "validation": "val",
    "valid": "val",
    "val": "val",
    "test": "test",
}


def _autodetect_field(features, candidates) -> Optional[str]:
    for f in candidates:
        if f in features:
            return f
    return None


def _coerce_caption(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)) and value:
        return str(value[0]).strip()
    return ""


def _coerce_cui_list(value) -> list:
    """Normalize the CUI field to a list of CUI strings. Accepts a list/tuple,
    or a single string (one CUI, or comma/semicolon-separated)."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(c).strip() for c in value if str(c).strip()]
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace(";", ",").split(",")]
        return [p for p in parts if p]
    return [str(value).strip()]


def _save_image(img, path: str, fmt: str = "JPEG", quality: int = 92):
    """Persist a PIL.Image (or anything PIL.Image.open can read) to disk."""
    if isinstance(img, str):
        img = Image.open(img)
    if not isinstance(img, Image.Image):
        raise TypeError(f"Expected PIL.Image-like, got {type(img).__name__}")
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(path, format=fmt, quality=quality, optimize=True)


def _process_split(
    ds_split,
    split_name: str,
    images_dir: str,
    image_field: str,
    caption_field: str,
    id_field: Optional[str],
    cui_field: Optional[str],
    max_per_split: int,
    skip_existing_images: bool,
) -> dict:
    out: dict[str, dict] = {}
    iterator: Iterable = ds_split if max_per_split <= 0 else ds_split.take(max_per_split)
    n_total = len(ds_split) if max_per_split <= 0 else min(max_per_split, len(ds_split))

    for idx, row in enumerate(tqdm(iterator, total=n_total, desc=f"{split_name}")):
        # Resolve a stable image_id. Prefer the upstream id field; fall back
        # to a deterministic synthetic id so re-runs reproduce the same names.
        if id_field is not None and row.get(id_field) is not None:
            image_id = f"rocov2_{split_name}_{row[id_field]}"
        else:
            image_id = f"rocov2_{split_name}_{idx:08d}"
        # Sanitize: PIL doesn't care, but downstream Path joins do.
        image_id = (
            image_id.replace("/", "_").replace(" ", "_").replace(":", "_")
        )

        caption = _coerce_caption(row.get(caption_field))
        if not caption:
            continue  # drop captionless rows

        out_path = os.path.join(images_dir, f"{image_id}.jpg")
        if not (skip_existing_images and os.path.isfile(out_path)):
            try:
                _save_image(row[image_field], out_path)
            except Exception as exc:  # noqa: BLE001
                print(f"[skip] {image_id}: cannot save image — {exc}",
                      file=sys.stderr)
                continue

        entry: dict = {"caption": [caption]}
        if cui_field is not None:
            cuis = _coerce_cui_list(row.get(cui_field))
            if cuis:
                entry["cui"] = cuis
        out[image_id] = entry
    return out


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert eltorio/ROCOv2-radiology to local COCO-style layout."
    )
    p.add_argument("--hf_dataset", default="eltorio/ROCOv2-radiology",
                   help="HuggingFace dataset id (defaults to ROCOv2-radiology).")
    p.add_argument("--hf_revision", default=None,
                   help="Optional dataset revision (commit hash / tag).")
    p.add_argument("--output_dir", default="data/rocov2")
    p.add_argument("--splits", nargs="+", default=["train", "validation"],
                   help="HF splits to convert. Use 'test' as an extra arg to "
                        "also export the test split.")
    p.add_argument("--max_per_split", type=int, default=0,
                   help="0 = use the full split; >0 caps per-split rows for "
                        "smoke tests.")
    p.add_argument("--image_field", default=None,
                   help="Override the image column name (else autodetected).")
    p.add_argument("--caption_field", default=None,
                   help="Override the caption column name.")
    p.add_argument("--id_field", default=None,
                   help="Override the id column name (else synthetic).")
    p.add_argument("--cui_field", default=None,
                   help="Override the CUI/concept column name (else autodetected). "
                        "Set to '' to skip CUI export.")
    p.add_argument("--no_skip_existing_images", action="store_true",
                   help="Re-save images even if the JPG already exists on disk.")
    p.add_argument("--cache_dir", default=None,
                   help="Forwarded to datasets.load_dataset (HF cache root).")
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
          + (f"@{args.hf_revision}" if args.hf_revision else "")
          + " from HuggingFace …")
    ds = load_dataset(
        args.hf_dataset, revision=args.hf_revision, cache_dir=args.cache_dir,
    )

    # Field detection from the first split that exists in `args.splits`.
    first = next((s for s in args.splits if s in ds), None)
    if first is None:
        raise SystemExit(
            f"None of the requested splits {args.splits} exist in the "
            f"dataset. Available: {list(ds.keys())}"
        )
    feats = ds[first].features
    image_field = args.image_field or _autodetect_field(feats, _IMAGE_FIELDS)
    caption_field = args.caption_field or _autodetect_field(feats, _CAPTION_FIELDS)
    id_field = args.id_field or _autodetect_field(feats, _ID_FIELDS)
    # CUI/concept column: explicit '' disables; None autodetects.
    if args.cui_field == "":
        cui_field = None
    else:
        cui_field = args.cui_field or _autodetect_field(feats, _CUI_FIELDS)
    if image_field is None or caption_field is None:
        raise SystemExit(
            f"Could not autodetect image/caption fields. Available columns: "
            f"{list(feats.keys())}. Pass --image_field / --caption_field."
        )
    print(f"  image  column: {image_field}")
    print(f"  caption column: {caption_field}")
    print(f"  id      column: {id_field or '(synthetic per index)'}")
    print(f"  cui     column: {cui_field or '(none — CUI labels not exported)'}")

    summary = {}
    for hf_split in args.splits:
        if hf_split not in ds:
            print(f"[skip] split {hf_split!r} not in dataset")
            continue
        out_split_name = _SPLIT_MAP.get(hf_split, hf_split)
        out = _process_split(
            ds_split=ds[hf_split],
            split_name=out_split_name,
            images_dir=images_dir,
            image_field=image_field,
            caption_field=caption_field,
            id_field=id_field,
            cui_field=cui_field,
            max_per_split=args.max_per_split,
            skip_existing_images=not args.no_skip_existing_images,
        )
        json_path = os.path.join(args.output_dir, f"{out_split_name}_dict.json")
        with open(json_path, "w") as f:
            json.dump(out, f, ensure_ascii=False)
        # Canonical ID list (insertion order = HF dataset iteration order, which
        # is deterministic). The embedding extractor reads this; without it,
        # `extract_embeds.py --data_root data/rocov2` errors at startup.
        ids_path = os.path.join(args.output_dir, f"{out_split_name}_image_ids.json")
        with open(ids_path, "w") as f:
            json.dump(list(out.keys()), f, ensure_ascii=False)
        n = len(out)
        size_mb = os.path.getsize(json_path) / (1024 * 1024)
        print(f"  {hf_split:>10} → {out_split_name:>5}_dict.json: "
              f"{n:>7} entries  ({size_mb:.1f} MB) + {out_split_name}_image_ids.json")
        summary[out_split_name] = {"n": n, "json": json_path}

    meta_path = os.path.join(args.output_dir, "rocov2_prep_meta.json")
    with open(meta_path, "w") as f:
        json.dump(
            {
                "hf_dataset": args.hf_dataset,
                "hf_revision": args.hf_revision,
                "image_field": image_field,
                "caption_field": caption_field,
                "id_field": id_field,
                "cui_field": cui_field,
                "splits": summary,
                "max_per_split": args.max_per_split,
            },
            f, indent=2,
        )
    print(f"Wrote {meta_path}")
    print(f"Done. Use --dataset {args.output_dir} with the existing scripts.")


if __name__ == "__main__":
    main()
