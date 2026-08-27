"""Download Flickr30K images for a canonical-list SUBSET.

Mirrors the COCO pattern at data/coco2014captions/ — keep the full
`{split}_dict.json` intact (it carries all 5 captions / image), but maintain
`{split}_image_ids.json` as the *subset* the local-extraction workflow
operates on. Existing image_ids.json (if any) gets backed up to .bak before
being overwritten.

What this script does, given existing `{split}_dict.json` files:

    1. For each requested split, take the first N keys of {split}_dict.json
       (insertion-ordered, same convention as prep_flickr30k.py) and write
       them to {split}_image_ids.json. Back up the previous file to .bak.

    2. Load nlphuji/flickr30k from HuggingFace ONCE. Iterate its rows; for
       each row whose derived image_id is in any of the subset lists, save
       the image to data/flickr30k/images/{image_id}.jpg.

    3. Idempotent: existing JPEGs are kept. Re-running picks up where it
       left off (or extends the subset if you ask for a larger N).

Defaults match the COCO local layout: train=10000, val=1000, test=1000.

Usage
-----
    # Default (10K train / 1K val / 1K test).
    python -m src.data_prep.download_flickr30k_images

    # Smoke test — tiny subset.
    python -m src.data_prep.download_flickr30k_images \\
        --train_size 100 --val_size 50 --test_size 50

    # Different data root.
    python -m src.data_prep.download_flickr30k_images \\
        --data_root data/flickr30k_smoke --train_size 200

After this script finishes, the local layout matches what extract_embeds.py
expects:

    data/flickr30k/
        images/                 # 12K jpgs (10K train + 1K val + 1K test)
        train_dict.json         # FULL 29K dicts (untouched)
        val_dict.json
        test_dict.json
        train_image_ids.json    # 10K subset (new / overwritten)
        val_image_ids.json
        test_image_ids.json
        train_image_ids.json.bak  # only if there was a previous file
        ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from typing import Dict, List, Set


_IMAGE_FIELDS = ("image", "img", "Image")
_FILENAME_FIELDS = ("filename", "image_filename", "img_filename", "fname")


def _autodetect_field(features, candidates):
    for f in candidates:
        if f in features:
            return f
    return None


def _stem(name: str) -> str:
    """Mirror prep_flickr30k.py's image_id derivation: filename without ext."""
    return os.path.splitext(str(name))[0]


def _carve_ids(data_root: str, split: str, size: int, sample: str, seed: int) -> List[str]:
    """Pick `size` keys from {split}_dict.json (or all if size <= 0 or size >= N).

    sample:
      - "random" (default): seeded `random.sample`. Matches the COCO local
        subset's pattern — random IDs whose order is preserved in the output
        JSON for downstream reproducibility.
      - "first": deterministic prefix, useful when you want the local subset
        to be a strict prefix of LUMI's full canonical list (no need to sync
        the new id file back).

    Backs up any pre-existing {split}_image_ids.json to .bak before
    overwriting. Returns the kept ID list (in the order written)."""
    dict_path = os.path.join(data_root, f"{split}_dict.json")
    if not os.path.exists(dict_path):
        raise SystemExit(
            f"Missing {dict_path}. Run prep_flickr30k.py first to populate "
            f"data/flickr30k/ from the HF dataset."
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
        # Sort the kept ids so the canonical order is stable & inspectable —
        # the prefix-check downstream only cares that the cache order matches
        # the canonical file's order, not what that order is.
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


def _download(images_dir: str, wanted: Set[str], hf_dataset: str, hf_split: str,
              image_field: str | None, filename_field: str | None,
              overwrite: bool) -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit(
            "The `datasets` library is required (pip install datasets)."
        )

    print(f"\nLoading {hf_dataset!r} (split={hf_split!r})…")
    ds = load_dataset(hf_dataset, split=hf_split)
    feats = set(ds.features.keys())
    img_f = image_field or _autodetect_field(feats, _IMAGE_FIELDS)
    fn_f = filename_field or _autodetect_field(feats, _FILENAME_FIELDS)
    if img_f is None or fn_f is None:
        raise SystemExit(
            f"Cannot autodetect image/filename fields. Available: {sorted(feats)}. "
            f"Pass --image_field / --filename_field explicitly."
        )
    print(f"  image_field={img_f!r}  filename_field={fn_f!r}")
    print(f"  HF dataset has {len(ds):,} rows; need {len(wanted)} images")

    saved = 0
    skipped = 0
    missing = wanted.copy()
    try:
        from tqdm import tqdm
        it = tqdm(ds, total=len(ds), desc="scanning HF rows")
    except ImportError:
        it = ds

    for row in it:
        img_id = _stem(row[fn_f])
        if img_id not in wanted:
            continue
        out_path = os.path.join(images_dir, f"{img_id}.jpg")
        if os.path.exists(out_path) and not overwrite:
            skipped += 1
            missing.discard(img_id)
            continue
        try:
            _save_image(row[img_f], out_path)
            saved += 1
            missing.discard(img_id)
        except Exception as exc:                                # noqa: BLE001
            print(f"  [skip] {img_id}: {exc}", file=sys.stderr)
        if len(missing) == 0:
            break

    print(f"\nDownloaded {saved} new, kept {skipped} existing, "
          f"{len(missing)} still missing")
    if missing and len(missing) <= 20:
        print(f"  missing: {sorted(missing)[:20]}")
    elif missing:
        print(f"  missing (first 20): {sorted(missing)[:20]}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data_root", default="data/flickr30k",
                   help="Holds {split}_dict.json; will gain {split}_image_ids.json "
                        "and images/.")
    p.add_argument("--hf_dataset", default="nlphuji/flickr30k")
    p.add_argument("--hf_split", default="test",
                   help="The single HF split that holds all images "
                        "(nlphuji/flickr30k uses 'test' for the full 31K).")
    p.add_argument("--image_field", default=None)
    p.add_argument("--filename_field", default=None)
    p.add_argument("--train_size", type=int, default=10000,
                   help="N keys from train_dict.json to keep as the subset.")
    p.add_argument("--val_size", type=int, default=1000)
    p.add_argument("--test_size", type=int, default=1000,
                   help="Pass 0 to skip test entirely.")
    p.add_argument("--sample", choices=("random", "first"), default="random",
                   help="How to pick the train subset. 'random' (default) matches "
                        "the COCO local layout. 'first' is a strict prefix of the "
                        "full canonical list — useful if you don't want to sync "
                        "the new id file back to LUMI.")
    p.add_argument("--seed", type=int, default=42,
                   help="RNG seed for --sample random.")
    p.add_argument("--ids_only", action="store_true",
                   help="Only write the {split}_image_ids.json files; skip the "
                        "HF dataset download. Useful when the images already "
                        "exist on disk (e.g. you'll rsync them from LUMI).")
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
    wanted: Set[str] = set()
    for split, size in (("train", args.train_size),
                        ("val", args.val_size),
                        ("test", args.test_size)):
        if size <= 0:
            print(f"  {split}: --{split}_size={size}, skipping")
            continue
        # val/test are typically <= full, so they end up "all" anyway;
        # the sample flag really only affects train.
        ids = _carve_ids(data_root, split, size, args.sample, args.seed)
        wanted.update(ids)
    if not wanted:
        print("No splits requested — nothing to download.")
        return

    if args.ids_only:
        print("\n--ids_only set: skipping HF download. Image files are NOT "
              "fetched; only the {split}_image_ids.json files were written.")
        return

    _download(
        images_dir=images_dir, wanted=wanted,
        hf_dataset=args.hf_dataset, hf_split=args.hf_split,
        image_field=args.image_field, filename_field=args.filename_field,
        overwrite=args.overwrite_images,
    )

    on_disk = len([f for f in os.listdir(images_dir) if f.endswith(".jpg")])
    print(f"\n{images_dir} now has {on_disk} .jpg files")


if __name__ == "__main__":
    main()
