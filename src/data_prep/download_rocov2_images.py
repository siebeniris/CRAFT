"""Download ROCOv2 images for a canonical-list SUBSET (random-sampled).

Sister script to `download_flickr30k_images.py`. Mirrors the local layout
the COCO and Flickr30K datasets use:

    data/rocov2/
        images/                  # only the subset's JPEGs
        train_dict.json          # FULL prep output (untouched)
        val_dict.json
        train_image_ids.json     # N_train random ids (subset; new / overwritten)
        val_image_ids.json       # N_val random ids
        train_image_ids.json.bak # previous canonical (if any)
        val_image_ids.json.bak
        rocov2_prep_meta.json    # from prep_rocov2.py

Two things happen in one pass:

    1. Read existing {split}_dict.json (must already exist — produced by
       prep_rocov2.py). Randomly sample N keys per split with a deterministic
       seed. Back up any existing {split}_image_ids.json to .bak, then write
       the new id file.

    2. Load `eltorio/ROCOv2-radiology` from HuggingFace, iterate rows ONCE,
       derive each row's image_id with the same convention prep_rocov2.py
       uses (`rocov2_{split}_{ID}`), and save those images that match the
       subset to data/rocov2/images/{image_id}.jpg.

After running, both the dicts AND the local images line up with the new
{split}_image_ids.json. Idempotent — existing JPEGs are kept.

Important: this changes data/rocov2/{split}_image_ids.json. If LUMI's
data/rocov2/{split}_image_ids.json already holds the full canonical list
(e.g. from a fresh prep_rocov2.py run), you need to sync the new id files
back so both sides agree on the canonical order. Otherwise the
extract_embeds.py prefix-check will reject the local cache when uploaded.

Defaults: train=10000, val=1000.

Usage
-----
    # Default: 10K random train + 1K random val.
    python -m src.data_prep.download_rocov2_images

    # Smaller val for fast iteration.
    python -m src.data_prep.download_rocov2_images --val_size 500

    # Reproducibility — set the seed (default 42).
    python -m src.data_prep.download_rocov2_images --seed 7

    # Strict-prefix mode (no LUMI sync needed; subset is a prefix of full).
    python -m src.data_prep.download_rocov2_images --sample first
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from typing import List, Set, Tuple


# Field-name candidates matching prep_rocov2.py.
_IMAGE_FIELDS = ("image", "img", "Image")
_ID_FIELDS = ("ID", "id", "image_id", "pmcid", "PMC_ID", "uuid")
_HF_SPLIT_TO_LOCAL = {
    "train": "train", "validation": "val", "valid": "val",
    "val": "val", "test": "test",
}


def _autodetect_field(features, candidates):
    for f in candidates:
        if f in features:
            return f
    return None


def _image_id_for_row(row, idx: int, id_field: str | None, split_name: str) -> str:
    """Recreate prep_rocov2.py's image-id derivation so downloaded images
    match the keys in {split}_dict.json."""
    if id_field is not None and row.get(id_field) is not None:
        image_id = f"rocov2_{split_name}_{row[id_field]}"
    else:
        image_id = f"rocov2_{split_name}_{idx:08d}"
    return (
        image_id.replace("/", "_").replace(" ", "_").replace(":", "_")
    )


def _carve_ids(data_root: str, split: str, size: int, sample: str, seed: int) -> List[str]:
    """Pick `size` keys from {split}_dict.json. Backs up existing id file."""
    dict_path = os.path.join(data_root, f"{split}_dict.json")
    if not os.path.exists(dict_path):
        raise SystemExit(
            f"Missing {dict_path}. Run prep_rocov2.py first to populate "
            f"data/rocov2/ from the HF dataset."
        )
    full = json.load(open(dict_path))
    full_ids = list(full.keys())

    if size <= 0 or size >= len(full_ids):
        keep = full_ids
        print(f"  {split}: full has {len(full_ids)} ids; keeping all")
    elif sample == "first":
        keep = full_ids[: size]
        print(f"  {split}: full has {len(full_ids)} ids; keeping first {len(keep)} (sample=first)")
    elif sample == "random":
        rng = random.Random(seed)
        keep = sorted(rng.sample(full_ids, size))
        print(f"  {split}: full has {len(full_ids)} ids; keeping {len(keep)} random (seed={seed})")
    else:
        raise ValueError(f"unknown sample mode: {sample!r}")

    ids_path = os.path.join(data_root, f"{split}_image_ids.json")
    if os.path.exists(ids_path):
        bak = ids_path + ".bak"
        shutil.copyfile(ids_path, bak)
        print(f"    backed up existing → {bak}")
    with open(ids_path, "w") as f:
        json.dump(keep, f, ensure_ascii=False)
    print(f"    wrote {ids_path}")
    return keep


def _save_image(img, path: str, fmt: str = "JPEG", quality: int = 92) -> None:
    from PIL import Image
    if not isinstance(img, Image.Image):
        raise TypeError(f"expected PIL.Image, got {type(img).__name__}")
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(path, format=fmt, quality=quality, optimize=True)


def _download_split(images_dir: str, wanted: Set[str], hf_dataset: str,
                    hf_split: str, local_split: str, image_field: str | None,
                    id_field: str | None, overwrite: bool) -> Tuple[int, int, Set[str]]:
    """Iterate ONE HF split, save images whose derived image_id ∈ `wanted`."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("The `datasets` library is required (pip install datasets).")

    print(f"\nLoading {hf_dataset!r} (split={hf_split!r})…")
    ds = load_dataset(hf_dataset, split=hf_split)
    feats = set(ds.features.keys())
    img_f = image_field or _autodetect_field(feats, _IMAGE_FIELDS)
    id_f = id_field or _autodetect_field(feats, _ID_FIELDS)
    if img_f is None:
        raise SystemExit(f"Cannot autodetect image field. Available: {sorted(feats)}.")
    print(f"  image_field={img_f!r}  id_field={id_f or '(synthetic)'!r}  rows={len(ds):,}")
    print(f"  scanning for {len(wanted)} target images (local split={local_split!r})…")

    saved = skipped = 0
    missing = wanted.copy()
    try:
        from tqdm import tqdm
        it = tqdm(enumerate(ds), total=len(ds), desc=f"{hf_split}")
    except ImportError:
        it = enumerate(ds)

    for idx, row in it:
        image_id = _image_id_for_row(row, idx, id_f, local_split)
        if image_id not in wanted:
            continue
        out_path = os.path.join(images_dir, f"{image_id}.jpg")
        if os.path.exists(out_path) and not overwrite:
            skipped += 1
            missing.discard(image_id)
            continue
        try:
            _save_image(row[img_f], out_path)
            saved += 1
            missing.discard(image_id)
        except Exception as exc:                                # noqa: BLE001
            print(f"  [skip] {image_id}: {exc}", file=sys.stderr)
        if len(missing) == 0:
            break

    return saved, skipped, missing


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data_root", default="data/rocov2",
                   help="Holds {split}_dict.json; will gain {split}_image_ids.json + images/.")
    p.add_argument("--hf_dataset", default="eltorio/ROCOv2-radiology")
    p.add_argument("--image_field", default=None)
    p.add_argument("--id_field", default=None)
    p.add_argument("--train_size", type=int, default=10000,
                   help="N keys from train_dict.json to keep as the subset.")
    p.add_argument("--val_size", type=int, default=1000,
                   help="N keys from val_dict.json to keep (use 500 for fast iter).")
    p.add_argument("--test_size", type=int, default=0,
                   help="N test ids; 0 = skip test entirely (default — prep_rocov2.py "
                        "does not export test by default).")
    p.add_argument("--sample", choices=("random", "first"), default="random",
                   help="How to pick the subset. 'random' (default) matches the "
                        "COCO/Flickr30K local layout. 'first' keeps the original "
                        "ordering so the subset is a strict prefix of the full canon.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite_images", action="store_true",
                   help="Re-save image files even if they already exist on disk.")
    return p.parse_args()


def main():
    args = parse_args()
    data_root = args.data_root.rstrip("/")
    images_dir = os.path.join(data_root, "images")
    os.makedirs(images_dir, exist_ok=True)

    print(f"Carving canonical-id subsets under {data_root}/  "
          f"(sample={args.sample}, seed={args.seed}):")
    wanted_per_local_split: dict[str, Set[str]] = {}
    for local_split, size in (("train", args.train_size),
                              ("val",   args.val_size),
                              ("test",  args.test_size)):
        if size <= 0:
            print(f"  {local_split}: --{local_split}_size={size}, skipping")
            continue
        ids = _carve_ids(data_root, local_split, size, args.sample, args.seed)
        wanted_per_local_split[local_split] = set(ids)

    if not wanted_per_local_split:
        print("No splits requested — nothing to download.")
        return

    # ROCOv2 image ids are split-prefixed (rocov2_{split}_…), so we iterate
    # the HF split that corresponds to each local split. Different HF splits
    # = different rows, so we never confuse a train id with a val id.
    local_to_hf = {"train": "train", "val": "validation", "test": "test"}
    total_saved = total_skipped = 0
    all_missing: Set[str] = set()
    for local_split, wanted in wanted_per_local_split.items():
        hf_split = local_to_hf[local_split]
        saved, skipped, missing = _download_split(
            images_dir=images_dir, wanted=wanted,
            hf_dataset=args.hf_dataset, hf_split=hf_split, local_split=local_split,
            image_field=args.image_field, id_field=args.id_field,
            overwrite=args.overwrite_images,
        )
        print(f"  {local_split}: {saved} new + {skipped} kept; {len(missing)} missing")
        total_saved += saved
        total_skipped += skipped
        all_missing.update(missing)

    on_disk = len([f for f in os.listdir(images_dir) if f.endswith(".jpg")])
    print(f"\nTotals: {total_saved} new, {total_skipped} kept, "
          f"{len(all_missing)} unresolved missing")
    print(f"{images_dir} now has {on_disk} .jpg files")
    if all_missing and len(all_missing) <= 20:
        print(f"  missing: {sorted(all_missing)}")
    elif all_missing:
        print(f"  missing (first 20): {sorted(all_missing)[:20]}")


if __name__ == "__main__":
    main()
