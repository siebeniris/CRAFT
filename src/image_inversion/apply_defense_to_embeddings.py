"""
Apply a defense to a victim image-embedding cache (Approach 2).

This script implements the *proper* threat model for the defense ablation:
the defender publishes defended embeddings at the embedding-API boundary,
and the attacker (A2 few-shot alignment + ZeroCLIP refine) sees ONLY those
defended embeddings — both their calibration few-shot pairs (train cache)
and their target embeddings (val / test cache).

Usage
-----
    python -m src.image_inversion.apply_defense_to_embeddings \
        --source_cache data/coco2014captions/embeds/victim_embeddings/clip \
        --defense_spec "spherical_dp:sigma=0.05"

Writes a sibling cache:
    data/coco2014captions/embeds/victim_embeddings/clip_def-sphdp-s0p05/
        train/train.npy
        train/train_image_ids.json   (copied verbatim)
        val/val.npy
        val/val_image_ids.json       (copied verbatim)
        test/test.npy                (if present in source)
        test/test_image_ids.json     (if present in source)
        defense_meta.json

The defended cache is structurally identical to a regular victim cache, so
`compute_image_alignment.py` and `eval_zeroclip_a2.py` can consume it
unchanged via their existing `--new_embeds_dir` flag — fit W on defended
train, evaluate on defended val. No code changes in the downstream pipelines
are required for the consistent threat model.

Consistency guarantees
----------------------
* `nonlinear_bottleneck` uses the same projection matrix P across train /
  val / test (P depends only on spec['seed']). The whole cache is therefore
  produced by one defense parameterization.
* `spherical_dp` draws independent noise per split (seeded by split name +
  --seed), so the attacker cannot exploit correlated noise between
  calibration and target. Re-running with the same --seed reproduces the
  same defended cache bit-for-bit.

Scope: Approach 2 only (victim image-embedding caches). Approach 1's alignment
is not affected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from typing import List

import numpy as np
import torch

from src.image_inversion.defenses import (
    apply_defense,
    defense_spec_str,
    defense_tag,
    parse_defense_spec,
)


def _split_seed(global_seed: int, split: str) -> int:
    """Deterministic per-split noise seed. Combines --seed with the split
    name so train/val/test get independent noise draws under the same run."""
    h = hashlib.sha256(f"{global_seed}:{split}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def _cosine_stats(V: torch.Tensor, V_def: torch.Tensor) -> dict | None:
    """Per-row cosine similarity between the clean and defended embeddings,
    summarized. This is the utility-side knob the LDP analysis is calibrated
    against: for LapMech/PurMech the expected cosine is ~ c/sqrt(1+c^2) with
    c = eps/d, so logging it lets us check the realized degradation against
    theory and place each defense on a privacy--utility curve.

    Returns None when the defense changes dimensionality (e.g.
    nonlinear_bottleneck with keep_dim < d_in), where cosine is undefined."""
    if V.shape[-1] != V_def.shape[-1]:
        return None
    a = torch.nn.functional.normalize(V.float(), dim=-1)
    b = torch.nn.functional.normalize(V_def.float(), dim=-1)
    cos = (a * b).sum(dim=-1)
    q = torch.quantile(cos, torch.tensor([0.10, 0.50, 0.90], dtype=cos.dtype))
    return {
        "mean": float(cos.mean()),
        "std": float(cos.std(unbiased=False)),
        "min": float(cos.min()),
        "max": float(cos.max()),
        "p10": float(q[0]),
        "p50": float(q[1]),
        "p90": float(q[2]),
    }


def _defend_one_split(
    source_dir: str,
    output_dir: str,
    split: str,
    spec: dict,
    seed: int,
) -> dict:
    """Defend a single split's .npy in canonical order. Returns a small
    metadata dict for defense_meta.json."""
    src_npy = os.path.join(source_dir, split, f"{split}.npy")
    src_ids = os.path.join(source_dir, split, f"{split}_image_ids.json")
    if not (os.path.exists(src_npy) and os.path.exists(src_ids)):
        raise FileNotFoundError(
            f"Missing source files for split={split}: {src_npy} or {src_ids}"
        )

    arr = np.load(src_npy).astype(np.float32)
    V = torch.from_numpy(arr)
    print(f"  [{split}] loaded V: shape={tuple(V.shape)} dtype={V.dtype}")

    noise_seed = _split_seed(seed, split)
    V_def = apply_defense(V, spec, noise_seed=noise_seed)
    print(f"  [{split}] defended V: shape={tuple(V_def.shape)} "
          f"(noise_seed={noise_seed})")

    cos_stats = _cosine_stats(V, V_def)
    if cos_stats is not None:
        print(f"  [{split}] cos(clean, defended): "
              f"mean={cos_stats['mean']:.4f} std={cos_stats['std']:.4f} "
              f"[p10={cos_stats['p10']:.4f} p50={cos_stats['p50']:.4f} "
              f"p90={cos_stats['p90']:.4f}]")
    else:
        print(f"  [{split}] cos(clean, defended): n/a "
              f"(dim changed {V.shape[-1]}->{V_def.shape[-1]})")

    out_split = os.path.join(output_dir, split)
    os.makedirs(out_split, exist_ok=True)
    out_npy = os.path.join(out_split, f"{split}.npy")
    out_ids = os.path.join(out_split, f"{split}_image_ids.json")
    np.save(out_npy, V_def.detach().cpu().numpy().astype(np.float32))
    shutil.copyfile(src_ids, out_ids)
    print(f"  [{split}] wrote: {out_npy} + {out_ids}")

    return {
        "split": split,
        "n_rows": int(V_def.shape[0]),
        "d_in": int(V.shape[-1]),
        "d_out": int(V_def.shape[-1]),
        "noise_seed": noise_seed,
        "cosine": cos_stats,
    }


def parse_args():
    p = argparse.ArgumentParser(
        description="Apply a defense to a victim embedding cache "
                    "(Approach 2). Writes a defended sibling cache."
    )
    p.add_argument("--source_cache", type=str, required=True,
                   help="Path to source victim cache, e.g. "
                        "data/coco2014captions/embeds/victim_embeddings/clip. "
                        "Must contain {split}/{split}.npy + "
                        "{split}_image_ids.json for each requested split.")
    p.add_argument("--defense_spec", type=str, required=True,
                   help="Defense spec string. Examples: "
                        "'spherical_dp:sigma=0.05', "
                        "'nonlinear_bottleneck:seed=0', "
                        "'nonlinear_bottleneck:seed=0:keep_dim=384'. "
                        "'none' is rejected — produce a regular cache instead.")
    p.add_argument("--output_cache", type=str, default=None,
                   help="Output cache root. Default: "
                        "{source_cache}_{defense_tag} as a sibling dir.")
    p.add_argument("--splits", type=str, default="train,val,test",
                   help="Comma-separated splits to defend. Missing splits "
                        "in the source are skipped with a warning.")
    p.add_argument("--seed", type=int, default=42,
                   help="Global seed; combined with split name for per-split "
                        "noise. Re-running with the same seed reproduces the "
                        "same defended cache bit-for-bit.")
    p.add_argument("--overwrite", action="store_true",
                   help="If set, overwrite an existing output_cache. Default "
                        "behavior is to refuse if defense_meta.json already "
                        "exists (the cache was already produced).")
    return p.parse_args()


def main():
    args = parse_args()
    spec = parse_defense_spec(args.defense_spec)
    if spec["type"] == "none":
        raise SystemExit(
            "Refusing to 'defend' with --defense_spec=none — that's just a "
            "copy of the source cache. Skip this script entirely if you "
            "want the clean baseline."
        )

    spec_str = defense_spec_str(spec)
    tag = defense_tag(spec)
    if args.output_cache is None:
        args.output_cache = args.source_cache.rstrip("/") + "_" + tag
    os.makedirs(args.output_cache, exist_ok=True)
    meta_path = os.path.join(args.output_cache, "defense_meta.json")
    # Incremental mode: load prior split metadata if present so a partial run
    # (e.g. an earlier invocation that only defended train+val) can be extended
    # to cover a newly-added split like 'valfull' without re-defending the rest.
    # --overwrite still nukes everything and starts fresh.
    prior_splits: List[dict] = []
    if os.path.exists(meta_path) and not args.overwrite:
        try:
            prior_splits = json.load(open(meta_path)).get("splits", []) or []
        except Exception:
            prior_splits = []

    print(f"Defense:  {spec_str}")
    print(f"Source:   {args.source_cache}")
    print(f"Output:   {args.output_cache}")
    print(f"Seed:     {args.seed}")

    requested_splits: List[str] = [s.strip() for s in args.splits.split(",") if s.strip()]
    done = {s["split"]: s for s in prior_splits}
    split_metas: List[dict] = list(prior_splits)
    t0 = time.time()
    for split in requested_splits:
        src_dir = os.path.join(args.source_cache, split)
        if not os.path.isdir(src_dir):
            print(f"  [{split}] not present in source, skipping.")
            continue
        out_npy = os.path.join(args.output_cache, split, f"{split}.npy")
        if not args.overwrite and split in done and os.path.exists(out_npy):
            print(f"  [{split}] defended cache already present, skipping.")
            continue
        meta_for_split = _defend_one_split(
            source_dir=args.source_cache,
            output_dir=args.output_cache,
            split=split,
            spec=spec,
            seed=args.seed,
        )
        # replace any stale prior entry for this split
        split_metas = [m for m in split_metas if m.get("split") != split]
        split_metas.append(meta_for_split)

    meta = {
        "source_cache": os.path.abspath(args.source_cache),
        "defense_spec": spec_str,
        "defense_tag": tag,
        "seed": args.seed,
        "splits": split_metas,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "wall_seconds": round(time.time() - t0, 2),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nWrote defense_meta.json → {meta_path}")
    print(f"Done in {meta['wall_seconds']}s. Defended cache: {args.output_cache}")
    print(
        "\nNext steps (Approach 2, consistent threat model):\n"
        f"  1. Fit W on defended calibration data:\n"
        f"       python -m src.image_inversion.compute_image_alignment \\\n"
        f"           --new_image_model <victim> --base_image_model <base> \\\n"
        f"           --new_embeds_dir {args.output_cache} \\\n"
        f"           --base_embeds_dir <base_cache> \\\n"
        f"           --output_dir outputs/.../W_{tag}/\n"
        f"  2. Evaluate ZeroCLIP refine on defended target:\n"
        f"       python -m src.image_inversion.eval_zeroclip_a2 \\\n"
        f"           --alignment_paths outputs/.../W_{tag}/W_N*.pt \\\n"
        f"           --new_embeds_dir {args.output_cache} \\\n"
        f"           ...\n"
        "  (Do NOT also pass --defense_spec to eval_zeroclip_a2 — the cache\n"
        "   is already defended; double-applying would compound the defense.)"
    )


if __name__ == "__main__":
    main()
