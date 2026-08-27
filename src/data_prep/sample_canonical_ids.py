"""Randomly subsample {split}_dict.json keys to {split}_image_ids.json.

Standalone, dataset-agnostic helper. No HF download, no image copying — just
rewrites the canonical ID files with a random subset of the dict keys, with a
backup of any previous file to .bak.

Use this after a prep_<dataset>.py run when you want the canonical ID lists
to point at a random subset (matching the COCO local-layout convention)
without re-downloading anything.

Usage
-----
    # CelebA: 10K train, 1K val, 1K test.
    python -m src.data_prep.sample_canonical_ids \\
        --data_root data/celeba \\
        --sizes train=10000,val=1000,test=1000

    # ROCOv2: 10K train, 500 val (no test export by default).
    python -m src.data_prep.sample_canonical_ids \\
        --data_root data/rocov2 \\
        --sizes train=10000,val=500

    # Flickr30K: 10K train, 1K val, 1K test.
    python -m src.data_prep.sample_canonical_ids \\
        --data_root data/flickr30k \\
        --sizes train=10000,val=1000,test=1000

    # Strict-prefix mode (subset is the first N keys, not random):
    python -m src.data_prep.sample_canonical_ids ... --sample first
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from typing import List


def _parse_sizes(spec: str) -> dict[str, int]:
    """Parse 'train=10000,val=1000,test=1000' → {'train': 10000, ...}."""
    out: dict[str, int] = {}
    for piece in spec.split(","):
        piece = piece.strip()
        if not piece:
            continue
        if "=" not in piece:
            raise SystemExit(f"bad --sizes fragment {piece!r}; expected k=v")
        k, v = piece.split("=", 1)
        out[k.strip()] = int(v)
    return out


def _carve_split(data_root: str, split: str, size: int, sample: str, seed: int) -> List[str]:
    dict_path = os.path.join(data_root, f"{split}_dict.json")
    if not os.path.exists(dict_path):
        raise SystemExit(
            f"Missing {dict_path}. Run prep_<dataset>.py first."
        )
    full = json.load(open(dict_path))
    full_ids = list(full.keys())

    if size <= 0 or size >= len(full_ids):
        keep = full_ids
        print(f"  {split}: full has {len(full_ids)} ids; keeping all")
    elif sample == "first":
        keep = full_ids[: size]
        print(f"  {split}: full has {len(full_ids)} ids; keeping first {len(keep)}")
    elif sample == "random":
        rng = random.Random(seed)
        keep = sorted(rng.sample(full_ids, size))
        print(f"  {split}: full has {len(full_ids)} ids; keeping {len(keep)} random (seed={seed})")
    else:                                                                   # pragma: no cover
        raise ValueError(f"unknown sample mode: {sample!r}")

    ids_path = os.path.join(data_root, f"{split}_image_ids.json")
    if os.path.exists(ids_path):
        bak = ids_path + ".bak"
        # Don't clobber an existing .bak — if it's already there, the previous
        # full canonical is preserved; we just refresh the active subset.
        if not os.path.exists(bak):
            shutil.copyfile(ids_path, bak)
            print(f"    backed up existing → {bak}")
        else:
            print(f"    keeping previous .bak at {bak} (not overwriting)")
    with open(ids_path, "w") as f:
        json.dump(keep, f, ensure_ascii=False)
    print(f"    wrote {ids_path}")
    return keep


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data_root", required=True,
                   help="Dataset root holding {split}_dict.json files.")
    p.add_argument("--sizes", required=True,
                   help="Comma-separated split=N pairs, e.g. "
                        "'train=10000,val=1000,test=1000'.")
    p.add_argument("--sample", choices=("random", "first"), default="random",
                   help="random (default) matches the COCO local layout; "
                        "first keeps the natural prep ordering (strict prefix "
                        "of the full canonical list).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    sizes = _parse_sizes(args.sizes)
    if not sizes:
        sys.exit("no --sizes specified")
    print(f"Sampling canonical IDs under {args.data_root}/  "
          f"(sample={args.sample}, seed={args.seed}):")
    for split, n in sizes.items():
        _carve_split(args.data_root, split, n, args.sample, args.seed)


if __name__ == "__main__":
    main()
