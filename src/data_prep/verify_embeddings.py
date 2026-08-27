"""Sanity-check an extracted victim/attack embedding cache.

Catches the common failure modes:
    1.  npy / json sizes mismatch
    2.  cached IDs ≠ canonical order (row alignment broken)
    3.  wrong shape / dtype
    4.  NaN or Inf values
    5.  zero rows (API returned placeholder)
    6.  rows that are exact duplicates (caching/aliasing bug)
    7.  unit-norm violations (re-normalize-on-save was skipped)
    8.  pairwise-distance distribution too tight or too wide (collapsed
        embeddings or scrambled embeddings)
    9.  image↔text cosine alignment, IF a text encoder is available for the
        cache's provider (currently implemented for the `clip` cache, where
        we can run the corresponding HF CLIP text tower).

Usage:
    # Bare structural + geometric checks
    python -m src.data_prep.verify_embeddings \\
        --cache_dir data/coco2014captions/embeds/victim_embeddings/cohere \\
        --split val

    # Plus image-text alignment check (only meaningful for the `clip` cache,
    # which lives in the same joint space as openai/clip-vit-large-patch14
    # text tower)
    python -m src.data_prep.verify_embeddings \\
        --cache_dir data/coco2014captions/embeds/victim_embeddings/clip \\
        --split val \\
        --check_text_alignment \\
        --clip_model_name openai/clip-vit-large-patch14 \\
        --captions_path data/coco2014captions/val_dict.json
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Tuple

import numpy as np


def _check(label: str, ok: bool, info: str = "") -> bool:
    mark = "✓" if ok else "✗"
    print(f"  [{mark}] {label}{(' — ' + info) if info else ''}")
    return ok


def _structural(npy_path: str, ids_path: str) -> Tuple[bool, np.ndarray, list]:
    if not os.path.exists(npy_path):
        return _check(f"npy exists ({npy_path})", False), None, None
    if not os.path.exists(ids_path):
        return _check(f"ids exists ({ids_path})", False), None, None
    arr = np.load(npy_path)
    ids = [str(x) for x in json.load(open(ids_path))]
    _check("npy file present", True, f"shape={arr.shape}, dtype={arr.dtype}")
    _check("ids file present", True, f"len={len(ids)}")
    same_len = arr.shape[0] == len(ids)
    _check("rows match ids count", same_len, f"{arr.shape[0]} vs {len(ids)}")
    return same_len, arr, ids


def _id_alignment(cache_ids: list, canonical_ids: list) -> bool:
    if len(cache_ids) > len(canonical_ids):
        return _check("id order matches canonical prefix", False,
                      f"cache has {len(cache_ids)} rows but canonical only has {len(canonical_ids)}")
    prefix = canonical_ids[: len(cache_ids)]
    ok = cache_ids == prefix
    if ok:
        return _check("id order matches canonical prefix", True,
                      f"first 3 = {cache_ids[:3]}")
    # Find first mismatch
    diff = next((i for i, (a, b) in enumerate(zip(cache_ids, prefix)) if a != b), -1)
    return _check("id order matches canonical prefix", False,
                  f"first mismatch at row {diff}: cache={cache_ids[diff]} vs canonical={prefix[diff]}")


def _geometric(arr: np.ndarray) -> bool:
    n_failures = 0

    # Dtype + finiteness
    if not _check("dtype is float32", arr.dtype == np.float32, str(arr.dtype)):
        n_failures += 1
    finite = np.isfinite(arr).all()
    if not _check("all values finite", bool(finite),
                  "" if finite else f"NaN/Inf found"):
        n_failures += 1
        return False  # Can't trust further checks

    # No zero rows
    row_nonzero = (arr.any(axis=1)).all()
    n_zero = int((~arr.any(axis=1)).sum())
    if not _check("no zero rows", bool(row_nonzero), f"{n_zero} zero rows"):
        n_failures += 1

    # Unit-norm (we normalize at save time)
    norms = np.linalg.norm(arr, axis=-1)
    norm_min, norm_max = norms.min(), norms.max()
    norm_ok = abs(norm_min - 1.0) < 1e-3 and abs(norm_max - 1.0) < 1e-3
    if not _check("rows are unit-norm", bool(norm_ok),
                  f"min={norm_min:.4f}, max={norm_max:.4f}"):
        n_failures += 1

    # Per-row variance
    row_var = arr.var(axis=1)
    n_constant = int((row_var < 1e-8).sum())
    if not _check("no constant/near-constant rows", n_constant == 0,
                  f"{n_constant} constant rows"):
        n_failures += 1

    # Duplicate rows
    if arr.shape[0] >= 2:
        # Hash each row by truncating to ~8 sig figs to catch near-dups.
        rounded = np.round(arr, 5)
        seen = set()
        dups = 0
        for row in rounded:
            key = row.tobytes()
            if key in seen:
                dups += 1
            else:
                seen.add(key)
        if not _check("no exact duplicate rows", dups == 0, f"{dups} duplicates"):
            n_failures += 1

    # Pairwise-distance distribution: sample ≤256 rows, look at cosine similarity.
    if arr.shape[0] >= 16:
        rng = np.random.default_rng(0)
        n_sample = min(256, arr.shape[0])
        idx = rng.choice(arr.shape[0], size=n_sample, replace=False)
        sub = arr[idx]
        sims = sub @ sub.T
        np.fill_diagonal(sims, np.nan)
        mean_sim = float(np.nanmean(sims))
        # Healthy distribution: mean cosine in roughly [0.05, 0.85]. Outside that
        # band suggests embeddings are too tight (collapsed) or too varied
        # (random / scrambled).
        ok = 0.0 < mean_sim < 0.95
        if not _check(
            "pairwise cosine distribution looks reasonable",
            ok, f"mean cosine = {mean_sim:.4f} on {n_sample}-sample"
        ):
            n_failures += 1

    return n_failures == 0


def _text_alignment(arr: np.ndarray, ids: list, captions: dict,
                    clip_model_name: str, n_sample: int = 64) -> bool:
    """For a CLIP image cache: encode each image's first caption and check
    image-text cosine is meaningfully higher than image-vs-OTHER-caption
    cosine. Only valid when the cache and the text encoder share a joint
    space — i.e. when the cache was made with a CLIP variant.
    """
    try:
        from src.inversion_utils import load_hf_clip_modules
        import torch
        import torch.nn.functional as F
    except Exception as e:
        return _check("text-alignment imports", False, str(e))

    n_sample = min(n_sample, len(ids))
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(ids), size=n_sample, replace=False)

    sample_ids = [ids[i] for i in sample_idx]
    sample_emb = arr[sample_idx]
    sample_captions = []
    for img_id in sample_ids:
        entry = captions.get(img_id) or captions.get(int(img_id) if img_id.isdigit() else img_id)
        cap = (entry.get("caption") if entry else None) or [""]
        sample_captions.append(cap[0] if isinstance(cap, list) else cap)
    if any(not c for c in sample_captions):
        return _check("captions present for sample", False, "missing some")
    _check("text-alignment sample assembled", True, f"{n_sample} (image, caption) pairs")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  loading text encoder: {clip_model_name} ...", flush=True)
    _vit, text_enc, tok, _proc, _vproj, text_proj = load_hf_clip_modules(clip_model_name, device)
    text_enc.eval(); text_proj.eval()
    enc = tok(sample_captions, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out = text_enc(input_ids=enc["input_ids"],
                       attention_mask=enc.get("attention_mask"))
        text_feats = text_proj(out.pooler_output)
        text_feats = F.normalize(text_feats, p=2, dim=-1).cpu().numpy()

    # Cosine of each (image_i, caption_i) vs random non-matching pairs
    diag = (sample_emb * text_feats).sum(axis=-1)                     # (n,)
    cross = sample_emb @ text_feats.T                                 # (n, n)
    np.fill_diagonal(cross, np.nan)
    cross_mean = float(np.nanmean(cross))
    diag_mean = float(diag.mean())
    gap = diag_mean - cross_mean
    return _check(
        "image↔caption cosine > image↔non-matching caption",
        gap > 0.02,
        f"mean diag={diag_mean:.4f}, mean cross={cross_mean:.4f}, "
        f"gap={gap:+.4f} (want > 0.02)"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache_dir", required=True,
                   help="Top-level cache dir, e.g. "
                        "data/coco2014captions/embeds/victim_embeddings/cohere "
                        "(must contain {split}/{split}.npy + {split}_image_ids.json).")
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--canonical_ids_path", default=None,
                   help="Path to canonical {split}_image_ids.json. "
                        "Default: data/coco2014captions/{split}_image_ids.json")
    p.add_argument("--check_text_alignment", action="store_true",
                   help="Enable image-text cosine sanity check (CLIP cache only).")
    p.add_argument("--clip_model_name", default="openai/clip-vit-large-patch14",
                   help="HF CLIP variant for the text-alignment check. Must "
                        "match the variant used to extract the image cache.")
    p.add_argument("--captions_path", default=None,
                   help="Path to {split}_dict.json with captions. "
                        "Default: data/coco2014captions/{split}_dict.json")
    args = p.parse_args()

    if args.canonical_ids_path is None:
        args.canonical_ids_path = f"data/coco2014captions/{args.split}_image_ids.json"
    if args.captions_path is None:
        args.captions_path = f"data/coco2014captions/{args.split}_dict.json"

    npy = os.path.join(args.cache_dir, args.split, f"{args.split}.npy")
    ids = os.path.join(args.cache_dir, args.split, f"{args.split}_image_ids.json")

    print(f"\nVerifying cache: {args.cache_dir}/{args.split}")
    print("=" * 70)

    ok, arr, cache_ids = _structural(npy, ids)
    if not ok:
        print("\nFAIL: structural checks did not pass; aborting.\n")
        return 1

    canonical_ids = [str(x) for x in json.load(open(args.canonical_ids_path))]
    if not _id_alignment(cache_ids, canonical_ids):
        print("\nFAIL: id-alignment check failed; cache rows do not correspond "
              "to canonical IDs in order. Anything downstream that pairs by row "
              "(alignment fit, eval) will produce wrong results.\n")
        return 1

    geom_ok = _geometric(arr)

    text_ok = True
    if args.check_text_alignment:
        if not os.path.exists(args.captions_path):
            text_ok = _check("captions file present", False, args.captions_path)
        else:
            captions = json.load(open(args.captions_path))
            text_ok = _text_alignment(arr, cache_ids, captions, args.clip_model_name)

    print()
    if geom_ok and text_ok:
        print(f"PASS: cache at {args.cache_dir}/{args.split} looks legit.")
        return 0
    print(f"FAIL: cache at {args.cache_dir}/{args.split} has issues; see ✗ marks above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
