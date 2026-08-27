"""
Compute alignment matrix W': new_image → base_image (Approach 2).

Few-shot loop: for each N in --shot_sizes (default 1,10,100,1000,10000):
  1. Take the first N paired train image embeddings.
  2. Fit W' via the normal equation.
  3. Report alignment quality on both N train samples and the full val set.
  4. Save W' to <output_dir>/W_N<n>.pt

Models and embeddings are loaded once; only the solve is repeated per N.
"""

import os
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.image_inversion.dataset import ImageTextDataset, collate_fn
from src.inversion_utils import fit_W_ridge, load_hf_clip_modules, seeded_dataloader_kwargs, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Compute image→image alignment (Approach 2).")
    parser.add_argument("--new_image_model", type=str, required=True,
                        help="The new image encoder name (X side).")
    parser.add_argument("--base_image_model", type=str, required=True,
                        help="The image encoder used to train the base I2T model (Y side).")
    parser.add_argument("--dataset", type=str, default="data/coco2014captions")
    parser.add_argument("--train_token_path", type=str, default=None)
    parser.add_argument("--val_token_path", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--shot_sizes", type=str, default="1,10,100,1000,10000",
                        help="Comma-separated list of N values to loop over.")
    parser.add_argument("--num_val_samples", type=int, default=500,
                        help="Number of val samples to validate W'.")
    parser.add_argument("--lambda_reg", type=float, default=1e-2)
    parser.add_argument("--pair_seed", type=int, default=0,
                        help="Seed for randomly choosing which N calibration "
                             "pairs W is fit on. 0 (default) = legacy behavior "
                             "(first N pairs, no shuffle). >0 shuffles the train "
                             "pool before the first-N slice, so different seeds "
                             "give different few-shot subsets — used to measure "
                             "variance/CI over calibration pairs. Subsets stay "
                             "nested across shot sizes within a seed.")
    parser.add_argument("--output_dir", type=str, default="outputs/image_alignment",
                        help="Directory to save W_N<n>.pt files and summary.")
    parser.add_argument("--batch_size", type=int, default=32)

    # ---- Cache-driven path (canonical ID order) -------------------------------
    # When set, image embeddings come from on-disk caches that were extracted
    # against the canonical {split}_image_ids.json file. Skips on-the-fly CLIP
    # encoding entirely if the cache covers all needed rows. Default unset →
    # original DataLoader-shuffle path runs unchanged.
    parser.add_argument("--new_embeds_dir", type=str, default=None,
                        help="Cache for X side, e.g. "
                             "data/coco2014captions/embeds/victim_embeddings/clip "
                             "(contains {split}/{split}.npy + {split}_image_ids.json).")
    parser.add_argument("--base_embeds_dir", type=str, default=None,
                        help="Cache for Y side, same layout.")
    parser.add_argument("--canonical_ids_dir", type=str, default=None,
                        help="Directory holding {train,val,test}_image_ids.json. "
                             "Default: --dataset.")

    args = parser.parse_args()
    if args.train_token_path is None:
        args.train_token_path = f"{args.dataset}/train_dict.json"
    if args.val_token_path is None:
        args.val_token_path = f"{args.dataset}/val_dict.json"
    if args.image_dir is None:
        args.image_dir = f"{args.dataset}/images"
    if args.canonical_ids_dir is None:
        args.canonical_ids_dir = args.dataset
    return args


def _encode(images, processor, vit, projection, device):
    pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        feats = projection(vit(pixel_values=pixel_values).pooler_output)
    return F.normalize(feats, p=2, dim=1)


def _extract_paired_image_embeddings(loader, new_proc, new_vit, new_proj,
                                      base_proc, base_vit, base_proj,
                                      num_samples, device):
    """Extract (new_image_emb, base_image_emb) pairs."""
    X_list, Y_list = [], []
    n = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extracting embeddings (up to {num_samples})"):
            if n >= num_samples:
                break
            x = _encode(batch["images"], new_proc, new_vit, new_proj, device)
            y = _encode(batch["images"], base_proc, base_vit, base_proj, device)
            X_list.append(x.cpu())
            Y_list.append(y.cpu())
            n += x.shape[0]
    return torch.cat(X_list)[:num_samples], torch.cat(Y_list)[:num_samples]


def _load_cached_embeddings(cache_dir: str, split: str, canonical_ids):
    """Read {cache_dir}/{split}/{split}.npy + {split}_image_ids.json and return
    a (len(canonical_ids), D) tensor in canonical order.

    Raises if the cache is missing entries or has a different ordering.
    """
    npy = os.path.join(cache_dir, split, f"{split}.npy")
    ids_path = os.path.join(cache_dir, split, f"{split}_image_ids.json")
    if not (os.path.exists(npy) and os.path.exists(ids_path)):
        raise FileNotFoundError(
            f"Cache missing at {cache_dir}/{split}/. Run "
            "src.data_prep.extract_victim_embeddings to populate it."
        )
    arr = np.load(npy)
    cached_ids = [str(x) for x in json.load(open(ids_path))]
    canon = [str(x) for x in canonical_ids]

    # Fast path: cache is already in canonical order, take the prefix.
    if cached_ids[: len(canon)] == canon:
        return torch.from_numpy(arr[: len(canon)].astype(np.float32))

    # Slow path: build id-to-row dict and gather. Errors if any id missing.
    id_to_row = {cid: i for i, cid in enumerate(cached_ids)}
    missing = [cid for cid in canon if cid not in id_to_row]
    if missing:
        raise ValueError(
            f"Cache at {cache_dir}/{split}/ is missing {len(missing)} canonical ids "
            f"(first 3 = {missing[:3]}). Re-extract with "
            "src.data_prep.extract_victim_embeddings."
        )
    rows = np.stack([arr[id_to_row[cid]] for cid in canon], axis=0).astype(np.float32)
    return torch.from_numpy(rows)


def _read_canonical_ids(canonical_ids_dir: str, split: str, limit: int = None):
    path = os.path.join(canonical_ids_dir, f"{split}_image_ids.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Canonical ids file not found: {path}")
    ids = [str(x) for x in json.load(open(path))]
    if limit is not None:
        ids = ids[: limit]
    return ids


def _alignment_metrics(X, Y, W):
    """Compute MSE and mean cosine similarity for X @ W vs Y."""
    with torch.no_grad():
        Y_pred = X @ W
        mse = F.mse_loss(Y_pred, Y).item()
        cos = F.cosine_similarity(Y_pred, Y).mean().item()
    return {"mse": round(mse, 6), "cos": round(cos, 4)}


def main():
    args = parse_args()
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    shot_sizes = sorted(int(s) for s in args.shot_sizes.split(","))
    max_n = max(shot_sizes)
    print(f"Shot sizes: {shot_sizes}")

    use_cache = bool(args.new_embeds_dir and args.base_embeds_dir)
    if use_cache:
        # ----- Cache-driven path: canonical-ID order, no image encoders ------
        print(f"Cache mode: new={args.new_embeds_dir}, base={args.base_embeds_dir}")
        train_ids = _read_canonical_ids(args.canonical_ids_dir, "train", limit=max_n)
        val_ids = _read_canonical_ids(args.canonical_ids_dir, "val", limit=args.num_val_samples)
        print(f"Canonical train ids: {len(train_ids)} (first 3 = {train_ids[:3]})")
        print(f"Canonical val ids:   {len(val_ids)} (first 3 = {val_ids[:3]})")

        X_train = _load_cached_embeddings(args.new_embeds_dir, "train", train_ids)
        Y_train = _load_cached_embeddings(args.base_embeds_dir, "train", train_ids)
        X_val = _load_cached_embeddings(args.new_embeds_dir, "val", val_ids)
        Y_val = _load_cached_embeddings(args.base_embeds_dir, "val", val_ids)
        print(f"Train pool: X={X_train.shape}, Y={Y_train.shape}")
        print(f"Val   pool: X={X_val.shape}, Y={Y_val.shape}")
    else:
        # ----- Legacy on-the-fly path (DataLoader-shuffle order) -------------
        if args.new_embeds_dir or args.base_embeds_dir:
            print("WARNING: only one of --new_embeds_dir/--base_embeds_dir set; "
                  "falling back to on-the-fly extraction for both sides. Pass both "
                  "for the cache-driven path.")
        # ---- 1. Load both image encoders (once) ----
        print(f"Loading new image encoder: {args.new_image_model}")
        new_vit, _, _, new_proc, new_proj, _ = load_hf_clip_modules(args.new_image_model, device)
        print(f"Loading base image encoder: {args.base_image_model}")
        base_vit, _, _, base_proc, base_proj, _ = load_hf_clip_modules(args.base_image_model, device)
        for m in [new_vit, new_proj, base_vit, base_proj]:
            for p in m.parameters():
                p.requires_grad = False

        # ---- 2. Extract ALL train embeddings (up to max N) ----
        print(f"\nLoading train data from {args.train_token_path}...")
        train_ds = ImageTextDataset(
            token_data_path=args.train_token_path,
            image_dir=args.image_dir,
            text_type="caption", split="train",
        )
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=4, collate_fn=collate_fn,
            **seeded_dataloader_kwargs(42),
        )
        print(f"Extracting paired image embeddings for up to {max_n} train samples...")
        X_train, Y_train = _extract_paired_image_embeddings(
            train_loader, new_proc, new_vit, new_proj,
            base_proc, base_vit, base_proj,
            max_n, device,
        )
        print(f"Train pool: X={X_train.shape}, Y={Y_train.shape}")

        # ---- 3. Extract VAL embeddings (once) ----
        print(f"\nLoading val data from {args.val_token_path}...")
        val_ds = ImageTextDataset(
            token_data_path=args.val_token_path,
            image_dir=args.image_dir,
            text_type="caption", split="val",
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=4, collate_fn=collate_fn,
            **seeded_dataloader_kwargs(42),
        )
        print(f"Extracting paired image embeddings for up to {args.num_val_samples} val samples...")
        X_val, Y_val = _extract_paired_image_embeddings(
            val_loader, new_proc, new_vit, new_proj,
            base_proc, base_vit, base_proj,
            args.num_val_samples, device,
        )
        print(f"Val pool: X={X_val.shape}, Y={Y_val.shape}")

    # ---- 4. Loop over shot sizes ----
    os.makedirs(args.output_dir, exist_ok=True)
    all_results = {}

    # Optional: shuffle the train pool so the first-N slice becomes a random
    # calibration subset (seed-specific). Applied once, to the full pool, so
    # subsets remain nested across shot sizes within a seed.
    if args.pair_seed:
        g = torch.Generator().manual_seed(args.pair_seed)
        perm = torch.randperm(X_train.shape[0], generator=g)
        X_train = X_train[perm]
        Y_train = Y_train[perm]
        print(f"[pair_seed={args.pair_seed}] shuffled {X_train.shape[0]} train "
              f"pairs before the first-N slice.")

    for N in shot_sizes:
        actual_n = min(N, X_train.shape[0])
        print(f"\n{'='*60}")
        print(f"  N = {N}  (actual {actual_n} samples)")
        print(f"{'='*60}")

        X_sub = X_train[:actual_n]
        Y_sub = Y_train[:actual_n]

        W = fit_W_ridge(X_sub, Y_sub, args.lambda_reg)

        train_m = _alignment_metrics(X_sub, Y_sub, W)
        val_m = _alignment_metrics(X_val, Y_val, W)
        print(f"  Train — MSE: {train_m['mse']:.6f}, cos: {train_m['cos']:.4f}")
        print(f"  Val   — MSE: {val_m['mse']:.6f}, cos: {val_m['cos']:.4f}")

        # Save W for this N
        save_path = os.path.join(args.output_dir, f"W_N{actual_n}.pt")
        torch.save({
            "W": W,
            "new_image_model": args.new_image_model,
            "base_image_model": args.base_image_model,
            "num_train_samples": actual_n,
            "num_val_samples": int(X_val.shape[0]),
            "lambda_reg": args.lambda_reg,
            "train_metrics": train_m,
            "val_metrics": val_m,
            "id_order": "canonical" if use_cache else "dataloader_shuffle_seed42",
            "new_embeds_dir": args.new_embeds_dir,
            "base_embeds_dir": args.base_embeds_dir,
        }, save_path)
        print(f"  Saved → {save_path}")

        all_results[actual_n] = {"train": train_m, "val": val_m}

    # ---- 5. Save summary ----
    summary_path = os.path.join(args.output_dir, "alignment_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Pretty-print
    print(f"\n{'N':>8} | {'Train cos':>10} | {'Val cos':>10} | {'Train MSE':>10} | {'Val MSE':>10}")
    print("-" * 58)
    for N in sorted(all_results.keys()):
        t, v = all_results[N]["train"], all_results[N]["val"]
        print(f"{N:>8} | {t['cos']:>10.4f} | {v['cos']:>10.4f} | {t['mse']:>10.6f} | {v['mse']:>10.6f}")

    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
