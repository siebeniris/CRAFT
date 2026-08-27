"""Copy (or move / symlink) image files listed in one or more *_image_ids.json
into another folder. Pure file-shuffling — no HF, no embeddings.

The use case: on the server you have data/rocov2/images/ holding the full set
of JPEGs, and data/rocov2/{train,val}_image_ids.json now point at a 10K/1K
random subset. This script materialises just that subset under a new folder
you can rsync to your laptop, archive separately, or hand to a labeller.

Usage
-----
    # Default: copy ROCOv2 train + val subset images into images_subset/.
    python -m src.data_prep.copy_images_by_ids \\
        --source data/rocov2/images \\
        --dest data/rocov2/images_subset \\
        --ids data/rocov2/train_image_ids.json data/rocov2/val_image_ids.json

    # Move (rename) instead of copy. Frees source space, irreversible.
    python -m src.data_prep.copy_images_by_ids ... --mode move

    # Hardlink — instant, no extra disk on the same filesystem, but won't
    # survive rsync to a different host.
    python -m src.data_prep.copy_images_by_ids ... --mode hardlink

    # Symlink — needs `rsync --copy-links` (or -L) on the receiver.
    python -m src.data_prep.copy_images_by_ids ... --mode symlink

    # Override extension (default .jpg matches our pipeline's convention).
    python -m src.data_prep.copy_images_by_ids ... --ext .png
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys


def _materialise(src: str, dst: str, mode: str) -> None:
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "move":
        shutil.move(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "symlink":
        # Relative symlink so it can survive moving the parent dir as long
        # as `dst` and `src` keep the same relative offset.
        rel = os.path.relpath(src, os.path.dirname(dst))
        os.symlink(rel, dst)
    else:                                                                   # pragma: no cover
        raise ValueError(f"unknown --mode {mode!r}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", required=True,
                   help="Folder containing {image_id}{ext} files (e.g. data/rocov2/images).")
    p.add_argument("--dest", required=True,
                   help="Destination folder. Created if missing.")
    p.add_argument("--ids", nargs="+", required=True,
                   help="One or more JSON files holding a list of image_ids. "
                        "All ids across all files are unioned (deduped).")
    p.add_argument("--mode", choices=("copy", "move", "symlink", "hardlink"),
                   default="copy",
                   help="How to materialise each file. 'copy' is safest for "
                        "later rsync to another machine; 'move' is fastest "
                        "but destructive at the source; 'hardlink' is instant "
                        "and zero-cost on the same filesystem; 'symlink' "
                        "needs rsync --copy-links on the receiver.")
    p.add_argument("--ext", default=".jpg",
                   help="File extension to append to each id (default .jpg).")
    p.add_argument("--overwrite", action="store_true",
                   help="Replace existing files in --dest; default is to skip "
                        "them (idempotent re-runs).")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.source):
        sys.exit(f"source dir not found: {args.source}")
    os.makedirs(args.dest, exist_ok=True)

    # Union the id lists across all --ids files, preserving order of first
    # appearance (so the dest layout has a deterministic-ish listing).
    seen = set()
    ordered_ids: list[str] = []
    for ids_path in args.ids:
        if not os.path.exists(ids_path):
            sys.exit(f"--ids file not found: {ids_path}")
        ids = [str(x) for x in json.load(open(ids_path))]
        print(f"  {ids_path}: {len(ids)} ids")
        for i in ids:
            if i not in seen:
                seen.add(i)
                ordered_ids.append(i)
    print(f"Union: {len(ordered_ids)} unique ids → {args.dest} (mode={args.mode})")

    n_done = n_skipped = n_missing = 0
    missing: list[str] = []
    try:
        from tqdm import tqdm
        it = tqdm(ordered_ids, desc="materialising")
    except ImportError:
        it = ordered_ids

    for img_id in it:
        src = os.path.join(args.source, f"{img_id}{args.ext}")
        dst = os.path.join(args.dest, f"{img_id}{args.ext}")
        if not os.path.exists(src):
            n_missing += 1
            missing.append(img_id)
            continue
        if os.path.exists(dst) and not args.overwrite:
            n_skipped += 1
            continue
        if args.overwrite and os.path.exists(dst):
            os.remove(dst)
        try:
            _materialise(src, dst, args.mode)
            n_done += 1
        except OSError as exc:
            print(f"  [fail] {img_id}: {exc}", file=sys.stderr)

    print(f"\nDone: {n_done} materialised, {n_skipped} already present, "
          f"{n_missing} missing from source.")
    if missing:
        print(f"  first missing: {missing[:10]}")
        if len(missing) > 10:
            print(f"  ({len(missing) - 10} more not shown)")
        sys.exit(2 if n_missing else 0)


if __name__ == "__main__":
    main()
