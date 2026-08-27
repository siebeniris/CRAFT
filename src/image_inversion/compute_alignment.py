"""
Compute alignment matrix W: CLIP image → T5 text-pooled (Approach 1).

Few-shot loop: for each N in --shot_sizes (default 1,10,100,1000,10000):
  1. Take the first N paired train embeddings.
  2. Fit W via the normal equation.
  3. Report alignment quality on both N train samples and the full val set.
  4. Save W to <output_dir>/W_N<n>.pt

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
from src.image_inversion.model import ImageToTextGenerator
from src.inversion_utils import fit_W_ridge, seeded_dataloader_kwargs, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Compute image→text alignment (Approach 1).")
    parser.add_argument("--image_model", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--text_model", type=str, default="google/flan-t5-small")
    parser.add_argument("--dataset", type=str, default="data/coco2014captions")
    parser.add_argument("--train_token_path", type=str, default=None)
    parser.add_argument("--val_token_path", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--shot_sizes", type=str, default="1,10,100,1000,10000",
                        help="Comma-separated list of N values to loop over.")
    parser.add_argument("--num_val_samples", type=int, default=500,
                        help="Number of val samples to validate W.")
    parser.add_argument("--lambda_reg", type=float, default=1e-2)
    parser.add_argument("--output_dir", type=str, default="outputs/alignment",
                        help="Directory to save W_N<n>.pt files and summary.")
    parser.add_argument("--batch_size", type=int, default=32)

    # Cache-driven X-side. When set, image embeddings come from the cache
    # rather than the HF CLIP encoder; works for any victim (HF or API).
    # Y side (T5-pooled captions) is always computed live — T5 is HF.
    parser.add_argument("--new_embeds_dir", type=str, default=None,
                        help="Cache root containing {train,val}/{split}.npy + "
                             "{split}_image_ids.json (e.g. "
                             "data/coco2014captions/embeds/victim_embeddings/cohere). "
                             "When set, --image_model is ignored for image encoding "
                             "(no HF CLIP load); rows are matched by canonical IDs from "
                             "{canonical_ids_dir}/{split}_image_ids.json.")
    parser.add_argument("--canonical_ids_dir", type=str, default=None,
                        help="Directory holding {split}_image_ids.json. Default: --dataset.")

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


def _load_cached_image_embeds(cache_dir: str, split: str, canonical_ids):
    """Read {cache_dir}/{split}/{split}.npy + {split}_image_ids.json and
    return a (len(canonical_ids), D) tensor in canonical order."""
    npy = os.path.join(cache_dir, split, f"{split}.npy")
    ids_path = os.path.join(cache_dir, split, f"{split}_image_ids.json")
    if not (os.path.exists(npy) and os.path.exists(ids_path)):
        raise FileNotFoundError(f"cache missing: {npy} or {ids_path}")
    arr = np.load(npy).astype(np.float32)
    cached_ids = [str(x) for x in json.load(open(ids_path))]
    canon = [str(x) for x in canonical_ids]
    if cached_ids[: len(canon)] == canon:
        return torch.from_numpy(arr[: len(canon)])
    id_to_row = {cid: i for i, cid in enumerate(cached_ids)}
    missing = [cid for cid in canon if cid not in id_to_row]
    if missing:
        raise ValueError(
            f"cache at {cache_dir}/{split}/ is missing {len(missing)} canonical "
            f"ids (first 3 = {missing[:3]})"
        )
    rows = np.stack([arr[id_to_row[cid]] for cid in canon], axis=0)
    return torch.from_numpy(rows)


def _read_canonical_ids(canonical_ids_dir: str, split: str, limit: int = None):
    path = os.path.join(canonical_ids_dir, f"{split}_image_ids.json")
    ids = [str(x) for x in json.load(open(path))]
    if limit is not None:
        ids = ids[: limit]
    return ids


def _extract_paired_embeddings(model, loader, num_samples, device):
    """Extract (CLIP-image, T5-text-pooled) paired embeddings."""
    X_list, Y_list = [], []
    n = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extracting embeddings (up to {num_samples})"):
            if n >= num_samples:
                break
            pixel_values = model.clip_vit_processor(
                images=batch["images"], return_tensors="pt"
            ).pixel_values.to(device)
            x = model.get_image_embeddings(pixel_values)

            text_inputs = model.tokenizer(
                batch["texts"], padding=True, truncation=True, return_tensors="pt"
            ).to(device)
            y_seq = model.encoder_decoder.encoder(**text_inputs).last_hidden_state
            mask = text_inputs["attention_mask"].unsqueeze(-1)
            y = (y_seq * mask).sum(dim=1) / mask.sum(dim=1)
            y = F.normalize(y, p=2, dim=1)

            X_list.append(x.cpu())
            Y_list.append(y.cpu())
            n += x.shape[0]
    return torch.cat(X_list)[:num_samples], torch.cat(Y_list)[:num_samples]


def _alignment_metrics(X, Y, W):
    """Compute MSE and mean cosine similarity for X @ W vs Y."""
    with torch.no_grad():
        Y_pred = X @ W
        mse = F.mse_loss(Y_pred, Y).item()
        cos = F.cosine_similarity(Y_pred, Y).mean().item()
    return {"mse": round(mse, 6), "cos": round(cos, 4)}


def _encode_text_y(tokenizer, t5_encoder, captions, device):
    """T5-encode + mean-pool a list of captions, returning (B, D).

    Accepts the tokenizer + T5 encoder directly (rather than a full
    ImageToTextGenerator) so cache mode can skip the X-side CLIP load.
    """
    text_inputs = tokenizer(
        captions, padding=True, truncation=True, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        y_seq = t5_encoder(**text_inputs).last_hidden_state
    mask = text_inputs["attention_mask"].unsqueeze(-1)
    y = (y_seq * mask).sum(dim=1) / mask.sum(dim=1)
    y = F.normalize(y, p=2, dim=1)
    return y.cpu()


def compute_alignment():
    args = parse_args()
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    shot_sizes = sorted(int(s) for s in args.shot_sizes.split(","))
    max_n = max(shot_sizes)
    print(f"Shot sizes: {shot_sizes}")

    use_cache = bool(args.new_embeds_dir)

    if use_cache:
        # ---- Cache-driven path: X side from victim cache, Y side live T5 ----
        # In cache mode we ONLY load T5 for Y; the X-side CLIP is skipped
        # entirely. This makes --image_model irrelevant (it's just a label),
        # so non-HF victim slugs like "cohere", "gemini2", "nvidia" work.
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        print(f"Cache mode: loading T5 ({args.text_model}) for Y only; "
              f"X side from {args.new_embeds_dir}")
        t5_tokenizer = AutoTokenizer.from_pretrained(args.text_model)
        t5_full = AutoModelForSeq2SeqLM.from_pretrained(args.text_model).to(device).eval()
        for p in t5_full.parameters():
            p.requires_grad = False
        t5_encoder = t5_full.encoder

        train_ids = _read_canonical_ids(args.canonical_ids_dir, "train", limit=max_n)
        val_ids = _read_canonical_ids(args.canonical_ids_dir, "val", limit=args.num_val_samples)
        print(f"Canonical train ids: {len(train_ids)} (first 3 = {train_ids[:3]})")
        print(f"Canonical val ids:   {len(val_ids)} (first 3 = {val_ids[:3]})")

        X_train = _load_cached_image_embeds(args.new_embeds_dir, "train", train_ids)
        X_val = _load_cached_image_embeds(args.new_embeds_dir, "val", val_ids)

        # Y = T5-pooled embedding of each id's primary caption (live).
        train_dict = json.load(open(args.train_token_path))
        val_dict = json.load(open(args.val_token_path))
        def _primary(d, _id):
            entry = d.get(_id) or d.get(int(_id) if _id.isdigit() else _id)
            cap = entry.get("caption") if entry else None
            if isinstance(cap, list):
                return cap[0] if cap else ""
            return cap or ""
        train_caps = [_primary(train_dict, i) for i in train_ids]
        val_caps = [_primary(val_dict, i) for i in val_ids]
        print(f"Encoding T5-Y for {len(train_caps)} train + {len(val_caps)} val captions...")
        bs = args.batch_size
        Y_train = torch.cat([
            _encode_text_y(t5_tokenizer, t5_encoder, train_caps[i:i + bs], device)
            for i in tqdm(range(0, len(train_caps), bs), desc="T5-Y train")
        ], dim=0)
        Y_val = torch.cat([
            _encode_text_y(t5_tokenizer, t5_encoder, val_caps[i:i + bs], device)
            for i in tqdm(range(0, len(val_caps), bs), desc="T5-Y val")
        ], dim=0)
        print(f"Train pool: X={X_train.shape}, Y={Y_train.shape}")
        print(f"Val   pool: X={X_val.shape}, Y={Y_val.shape}")
    else:
        # ---- Legacy on-the-fly path: X+Y both live ----
        print("Loading models (CLIP + T5)...")
        model = ImageToTextGenerator(
            image_model_name=args.image_model,
            text_model_name=args.text_model,
            model_type="clip",
        ).to(device)
        model.eval()
        # ---- Legacy on-the-fly path ----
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
        print(f"Extracting paired embeddings for up to {max_n} train samples...")
        X_train, Y_train = _extract_paired_embeddings(model, train_loader, max_n, device)
        print(f"Train pool: X={X_train.shape}, Y={Y_train.shape}")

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
        print(f"Extracting paired embeddings for up to {args.num_val_samples} val samples...")
        X_val, Y_val = _extract_paired_embeddings(model, val_loader, args.num_val_samples, device)
        print(f"Val pool: X={X_val.shape}, Y={Y_val.shape}")

    # ---- 4. Loop over shot sizes ----
    os.makedirs(args.output_dir, exist_ok=True)
    all_results = {}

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
            "image_model": args.image_model,
            "text_model": args.text_model,
            "num_train_samples": actual_n,
            "num_val_samples": int(X_val.shape[0]),
            "lambda_reg": args.lambda_reg,
            "train_metrics": train_m,
            "val_metrics": val_m,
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
    compute_alignment()
