"""
Carve out a per-split subset of a prepped dataset into a sibling folder,
ready for rsync'ing to a local machine and running commercial-API
embedding extraction (cohere / gemini / nvidia) without paying for the
full dataset.

The output folder is a self-contained dataset that the same pipeline can
consume — same file layout as the source, just smaller. After extracting
embeddings locally you rsync the resulting `embeds/victim_embeddings/<name>/`
back to LUMI under the FULL dataset's tree; the canonical ID prefix check
in `extract_embeds.py` enforces that the cached order is a prefix of the
canonical list (the subset's first-N IDs are exactly the FULL list's
first-N, so the embeddings drop in cleanly).

Output layout (under --output, default `<source>_subset`):

    images/
        <id1>.jpg
        ...
    train_dict.json          # only the kept ids, same value schema
    train_image_ids.json     # first --train_size ids from the source list
    val_dict.json
    val_image_ids.json
    test_dict.json           # only if --test_size > 0
    test_image_ids.json
    subset_meta.json         # provenance: source, sizes, copy mode

Defaults: train=10000, val=1000, test=500.

Usage
-----
    python -m src.data_prep.make_subset_for_local_extract \\
        --source data/flickr30k \\
        --output data/flickr30k_subset \\
        --train_size 10000 --val_size 1000 --test_size 500

Then on your laptop:
    rsync -avh lumi:/path/to/repo/data/flickr30k_subset/ ./data/flickr30k_subset/
    export COHERE_API_KEY=...
    for s in train val; do
        python -m src.data_prep.extract_embeds \\
            --victim cohere --split $s \\
            --image_dir data/flickr30k_subset/images \\
            --data_root data/flickr30k_subset \\
            --checkpoint_every 100
    done
    rsync -avh ./data/flickr30k_subset/embeds/victim_embeddings/cohere/ \\
                lumi:/path/to/repo/data/flickr30k/embeds/victim_embeddings/cohere/

Note the final rsync target is the FULL dataset's tree — the subset's
first-N ordering is a prefix of the full canonical list, so extract_embeds
on LUMI (or run_pipeline.sh STAGE 3 skip-check) sees the cache as a
partial-prefix and either resumes from there or accepts it as complete
when N matches.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys


def _load_json(path: str):
    if not os.path.exists(path):
        raise SystemExit(f"missing: {path}")
    with open(path) as f:
        return json.load(f)


def _carve_split(src_root: str, dst_root: str, split: str, size: int,
                 dst_images: str, copy_mode: str) -> dict:
    """Copy the first `size` IDs of one split. Returns a per-split summary."""
    dict_src = os.path.join(src_root, f"{split}_dict.json")
    ids_src = os.path.join(src_root, f"{split}_image_ids.json")
    if not (os.path.exists(dict_src) and os.path.exists(ids_src)):
        print(f"  [skip] {split}: missing {dict_src} or {ids_src}")
        return {"skipped": True}

    full_ids = [str(x) for x in _load_json(ids_src)]
    full_dict = _load_json(dict_src)
    keep = full_ids[: size] if size > 0 else full_ids
    print(f"  {split}: source has {len(full_ids)} ids, keeping first {len(keep)}")

    sub_dict = {}
    missing_img = 0
    copied = 0
    for img_id in keep:
        if img_id not in full_dict:
            print(f"    WARNING: id {img_id} in {split}_image_ids.json but missing from {split}_dict.json — dropping")
            continue
        sub_dict[img_id] = full_dict[img_id]
        src_img = os.path.join(src_root, "images", f"{img_id}.jpg")
        dst_img = os.path.join(dst_images, f"{img_id}.jpg")
        if not os.path.exists(src_img):
            missing_img += 1
            continue
        if os.path.exists(dst_img):
            continue                       # already done — idempotent
        if copy_mode == "symlink":
            # Relative symlink so rsync --copy-links resolves correctly.
            rel = os.path.relpath(src_img, dst_images)
            os.symlink(rel, dst_img)
        elif copy_mode == "hardlink":
            os.link(src_img, dst_img)
        else:                              # "copy"
            shutil.copyfile(src_img, dst_img)
        copied += 1

    # Re-derive the kept IDs from what actually has both dict + image.
    final_ids = [i for i in keep if i in sub_dict]

    with open(os.path.join(dst_root, f"{split}_dict.json"), "w") as f:
        json.dump(sub_dict, f, ensure_ascii=False)
    with open(os.path.join(dst_root, f"{split}_image_ids.json"), "w") as f:
        json.dump(final_ids, f, ensure_ascii=False)

    return {
        "requested": int(size),
        "kept": len(final_ids),
        "copied": copied,
        "missing_images": missing_img,
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", required=True,
                   help="Source dataset root (must contain {split}_dict.json + "
                        "{split}_image_ids.json + images/).")
    p.add_argument("--output", default=None,
                   help="Output dataset root. Default: {source}_subset.")
    p.add_argument("--train_size", type=int, default=10000,
                   help="Number of train images to keep (0 = all).")
    p.add_argument("--val_size", type=int, default=1000,
                   help="Number of val images to keep (0 = all).")
    p.add_argument("--test_size", type=int, default=500,
                   help="Number of test images to keep (0 = all; "
                        "negative = skip test entirely).")
    p.add_argument("--copy", choices=("copy", "symlink", "hardlink"),
                   default="copy",
                   help="How to materialise images in the output folder. "
                        "'copy' is default — safest for rsync to a different "
                        "machine. 'hardlink' is instant and uses no extra "
                        "disk on the same filesystem but won't survive rsync. "
                        "'symlink' needs `rsync --copy-links` on the receiver.")
    return p.parse_args()


def main():
    args = parse_args()
    src = args.source.rstrip("/")
    dst = args.output or (src + "_subset")
    print(f"Carving subset:\n  source: {src}\n  output: {dst}\n  copy mode: {args.copy}")
    if not os.path.isdir(src):
        raise SystemExit(f"source not a directory: {src}")
    if not os.path.isdir(os.path.join(src, "images")):
        raise SystemExit(f"source has no images/ subdir at {src}")
    os.makedirs(dst, exist_ok=True)
    dst_images = os.path.join(dst, "images")
    os.makedirs(dst_images, exist_ok=True)

    summary = {}
    for split, size in (("train", args.train_size),
                        ("val",   args.val_size),
                        ("test",  args.test_size)):
        if size < 0:
            print(f"  [skip] {split}: --{split}_size < 0")
            continue
        summary[split] = _carve_split(src, dst, split, size, dst_images, args.copy)

    meta = {
        "source": os.path.abspath(src),
        "output": os.path.abspath(dst),
        "copy_mode": args.copy,
        "splits": summary,
    }
    with open(os.path.join(dst, "subset_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("\nDone. Summary:")
    for k, v in summary.items():
        if v.get("skipped"):
            print(f"  {k:>5}: skipped")
        else:
            print(f"  {k:>5}: kept {v['kept']}/{v['requested']} "
                  f"(copied {v['copied']} images, {v['missing_images']} missing)")
    print(f"\nWrote {os.path.join(dst, 'subset_meta.json')}")
    print(f"\nApprox subset size: {_du(dst)} on disk")
    print(f"\nNext: rsync {dst}/ to your laptop, then run "
          f"`extract_embeds.py --data_root {dst}` with --victim cohere/gemini2/nvidia.")


def _du(path: str) -> str:
    """Best-effort 'du -sh' for the summary footer. Returns a human string
    or '?' on failure (the script's main value isn't blocked by this)."""
    try:
        import subprocess
        out = subprocess.run(["du", "-sh", path], capture_output=True, text=True, check=True)
        return out.stdout.split()[0]
    except Exception:                                                   # noqa: BLE001
        return "?"


if __name__ == "__main__":
    main()
