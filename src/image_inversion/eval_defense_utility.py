"""
Downstream-task utility evaluation for defended victim embeddings (Approach 2).

The companion to apply_defense_to_embeddings + eval_zeroclip_a2: the latter
measures *privacy* (how much the inversion attack degrades on defended
embeddings), this one measures *utility* (how much legitimate downstream use
degrades on the same defended embeddings). Together they trace the
privacy-utility frontier.

Metrics
-------
We only have image embeddings on disk (no victim text/caption embeddings
cached), so the available downstream-task proxies are within-modality:

  * self_cos        — mean cos(clean[i], defended[i]). Cheapest sanity check.

  * self_R@K        — given defended val[i], rank all clean val[j] by cosine.
                       Hit if argmax = i. Measures whether the defended
                       embedding still points at its clean counterpart in a
                       catalog of clean embeddings — the basic "can the
                       legitimate user find me back" test. K = 1, 5, 10 by
                       default.

  * self_mean_rank  — mean rank (1-indexed) of the correct match in the
                       cosine-sorted list of all clean val[j]. Lower is
                       better; equals 1 when defense is identity.

  * nn_overlap@K    — for each i, |topK(clean[i], clean) ∩
                       topK(defended[i], defended)| / K. The canonical
                       embedding-API utility metric: does k-NN search on the
                       defended catalog look like k-NN search on the clean
                       catalog? K = 1, 5, 10 by default.

Optionally, if --text_embeddings is given (a .npy of caption text embeddings
from the SAME encoder as the victim image embeddings), we also compute:

  * i2t_R@K         — image -> text retrieval R@K. Each defended image
                       embedding is matched against the full pool of clean
                       text embeddings. This is the canonical CLIP-style
                       utility metric. NOT computed by default because the
                       text-side cache doesn't currently exist on disk.

Output
------
Always writes utility_metrics.json next to defense_meta.json in the defended
cache. With --csv_out, also appends a flat row to a master CSV for easy join
with privacy metrics across defenses.

Usage
-----
    python -m src.image_inversion.eval_defense_utility \\
        --defended_cache data/coco2014captions/embeds/victim_embeddings/cohere_def-sphdp-s0p05 \\
        --csv_out outputs/defense/utility.csv

    # Optional baseline run on the clean source cache for reference:
    python -m src.image_inversion.eval_defense_utility \\
        --defended_cache data/coco2014captions/embeds/victim_embeddings/cohere \\
        --treat_as_clean \\
        --csv_out outputs/defense/utility.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F


def _load_split_npy(cache_dir: str, split: str) -> np.ndarray:
    path = os.path.join(cache_dir, split, f"{split}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing: {path}")
    return np.load(path).astype(np.float32)


def _load_split_ids(cache_dir: str, split: str) -> list:
    path = os.path.join(cache_dir, split, f"{split}_image_ids.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing: {path}")
    return [str(x) for x in json.load(open(path))]


@torch.no_grad()
def _self_retrieval(
    E_def: torch.Tensor,
    E_clean: torch.Tensor,
    ks: List[int],
) -> dict:
    """For each defended row i, rank all clean rows j by cosine. Correct
    answer is j = i. Returns R@K, mean_rank, and the per-row self-cosine."""
    # Both inputs already unit-normed in the standard pipeline, but renorm
    # cheaply for safety.
    Q = F.normalize(E_def.float(), p=2, dim=-1, eps=1e-6)
    D = F.normalize(E_clean.float(), p=2, dim=-1, eps=1e-6)
    sim = Q @ D.T                                          # (N, N)

    # Self-cosine = diagonal.
    self_cos = sim.diag().mean().item()

    # Rank of the correct match (1-indexed). argsort descending, find where
    # column index == row index.
    sorted_idx = sim.argsort(dim=1, descending=True)       # (N, N)
    arange = torch.arange(sim.size(0), device=sim.device).unsqueeze(1)
    correct_mask = sorted_idx == arange                    # (N, N) bool
    # Position of the True per row (every row has exactly one True).
    self_rank = correct_mask.float().argmax(dim=1) + 1     # (N,)

    out = {
        "self_cos": round(self_cos, 4),
        "self_mean_rank": round(self_rank.float().mean().item(), 2),
        "self_median_rank": int(self_rank.median().item()),
        "n": int(sim.size(0)),
    }
    for k in ks:
        hit = (self_rank <= k).float().mean().item()
        out[f"self_R@{k}"] = round(hit, 4)
    return out


@torch.no_grad()
def _nn_overlap(
    E_def: torch.Tensor,
    E_clean: torch.Tensor,
    ks: List[int],
) -> dict:
    """For each i, compare topK neighbors of clean[i] in the clean catalog
    against topK neighbors of defended[i] in the defended catalog. Reports
    mean Jaccard overlap (which equals K-recall here since |A|=|B|=K).

    Self (index i) is excluded from both catalogs before ranking, so the
    metric is about the *neighborhood structure* rather than fidelity to the
    point itself (which self_R@K already captures).
    """
    Q = F.normalize(E_def.float(), p=2, dim=-1, eps=1e-6)
    D = F.normalize(E_clean.float(), p=2, dim=-1, eps=1e-6)
    N = Q.size(0)

    sim_clean = D @ D.T                                    # (N, N)
    sim_def = Q @ Q.T

    # Mask self before topK so a point can't retrieve itself.
    diag_mask = torch.eye(N, device=Q.device, dtype=torch.bool)
    neg_inf = torch.tensor(float("-inf"), device=Q.device, dtype=sim_clean.dtype)
    sim_clean = sim_clean.masked_fill(diag_mask, neg_inf)
    sim_def = sim_def.masked_fill(diag_mask, neg_inf)

    out = {}
    max_k = max(ks)
    top_clean = sim_clean.topk(max_k, dim=1).indices       # (N, max_k)
    top_def = sim_def.topk(max_k, dim=1).indices

    for k in ks:
        a = top_clean[:, :k]
        b = top_def[:, :k]
        # Per-row intersection size: for each i, count how many of a[i]
        # appear in b[i].
        # Sort both, then use isin per row (small K so fine to loop).
        overlaps = torch.empty(N, dtype=torch.float32)
        for i in range(N):
            inter = torch.isin(a[i], b[i]).sum().item()
            overlaps[i] = inter / float(k)
        out[f"nn_overlap@{k}"] = round(overlaps.mean().item(), 4)
    return out


@torch.no_grad()
def _i2t_retrieval(
    E_def: torch.Tensor,
    T_clean: torch.Tensor,
    ks: List[int],
) -> dict:
    """Image->text retrieval: each defended image[i] should retrieve text[i].
    Requires T_clean rows to align with E_def rows (same id order)."""
    Q = F.normalize(E_def.float(), p=2, dim=-1, eps=1e-6)
    T = F.normalize(T_clean.float(), p=2, dim=-1, eps=1e-6)
    sim = Q @ T.T
    sorted_idx = sim.argsort(dim=1, descending=True)
    arange = torch.arange(sim.size(0), device=sim.device).unsqueeze(1)
    correct = sorted_idx == arange
    rank = correct.float().argmax(dim=1) + 1
    out = {"i2t_mean_rank": round(rank.float().mean().item(), 2)}
    for k in ks:
        out[f"i2t_R@{k}"] = round((rank <= k).float().mean().item(), 4)
    return out


def parse_args():
    p = argparse.ArgumentParser(
        description="Downstream-task utility evaluation for defended "
                    "victim embeddings (Approach 2)."
    )
    p.add_argument("--defended_cache", type=str, required=True,
                   help="Path to a defended cache produced by "
                        "apply_defense_to_embeddings. Its defense_meta.json "
                        "is read to locate the matching clean source cache.")
    p.add_argument("--source_cache", type=str, default=None,
                   help="Override the source (clean) cache path. Default: "
                        "read from {defended_cache}/defense_meta.json.")
    p.add_argument("--treat_as_clean", action="store_true",
                   help="Skip the defense_meta.json lookup and treat the "
                        "--defended_cache itself as both the query and the "
                        "catalog (clean baseline). Useful for emitting a "
                        "reference row showing the no-defense upper bound — "
                        "self_R@1 will be 1.0, nn_overlap@K will be 1.0.")
    p.add_argument("--splits", type=str, default="val",
                   help="Comma-separated splits to evaluate. Each split "
                        "produces its own metrics block in the output JSON.")
    p.add_argument("--ks", type=str, default="1,5,10",
                   help="Comma-separated K values for R@K and NN@K metrics.")
    p.add_argument("--text_embeddings", type=str, default=None,
                   help="Optional path to a .npy of clean text embeddings "
                        "aligned (same row order) with the val split. When "
                        "given, image->text R@K is also computed and added "
                        "to the metrics block.")
    p.add_argument("--csv_out", type=str, default=None,
                   help="If set, append one flat row per (cache, split) to "
                        "this CSV — created with header if it does not yet "
                        "exist. Lets you aggregate utility across many "
                        "defenses for the privacy-utility plot.")
    p.add_argument("--device", type=str, default=None,
                   help="torch device override. Default: cuda if available.")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    ks = sorted({int(x) for x in args.ks.split(",") if x.strip()})
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    # Resolve clean source cache.
    if args.treat_as_clean:
        clean_cache = args.defended_cache
        defense_tag = "none"
        defense_spec = "none"
    else:
        meta_path = os.path.join(args.defended_cache, "defense_meta.json")
        if args.source_cache is None:
            if not os.path.exists(meta_path):
                raise SystemExit(
                    f"No defense_meta.json at {meta_path} — pass "
                    f"--source_cache explicitly or use --treat_as_clean."
                )
            meta = json.load(open(meta_path))
            clean_cache = meta["source_cache"]
            defense_tag = meta.get("defense_tag", "unknown")
            defense_spec = meta.get("defense_spec", "unknown")
        else:
            clean_cache = args.source_cache
            defense_tag = os.path.basename(args.defended_cache.rstrip("/"))
            defense_spec = defense_tag

    print(f"Defended:  {args.defended_cache}")
    print(f"Clean:     {clean_cache}")
    print(f"Defense:   {defense_spec}")
    print(f"Splits:    {splits}")
    print(f"Ks:        {ks}")

    results: dict = {
        "defended_cache": os.path.abspath(args.defended_cache),
        "clean_cache": os.path.abspath(clean_cache),
        "defense_tag": defense_tag,
        "defense_spec": defense_spec,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "splits": {},
    }

    for split in splits:
        E_def_np = _load_split_npy(args.defended_cache, split)
        E_clean_np = _load_split_npy(clean_cache, split)
        if E_def_np.shape[0] != E_clean_np.shape[0]:
            raise ValueError(
                f"Row count mismatch on split={split}: defended has "
                f"{E_def_np.shape[0]} rows, clean has {E_clean_np.shape[0]}."
            )
        # Some defenses (nonlinear_bottleneck with keep_dim != d_in) change
        # the output dim, so per-row dims may differ. self_cos and self_R@K
        # only make sense when dims match; we'd need a cross-space projection
        # otherwise.
        if E_def_np.shape[1] != E_clean_np.shape[1]:
            print(
                f"[{split}] WARNING: defended dim ({E_def_np.shape[1]}) "
                f"differs from clean ({E_clean_np.shape[1]}). self_cos / "
                f"self_R@K skipped (no shared space); NN@K still computed "
                f"because it ranks within each catalog independently."
            )
            E_def = torch.from_numpy(E_def_np).to(device)
            E_clean = torch.from_numpy(E_clean_np).to(device)
            block = _nn_overlap(E_def, E_clean, ks)
            block["n"] = int(E_def.shape[0])
            block["cross_space"] = True
        else:
            E_def = torch.from_numpy(E_def_np).to(device)
            E_clean = torch.from_numpy(E_clean_np).to(device)
            block = _self_retrieval(E_def, E_clean, ks)
            block.update(_nn_overlap(E_def, E_clean, ks))
            block["cross_space"] = False

        # Optional image-text retrieval.
        if args.text_embeddings:
            T_np = np.load(args.text_embeddings).astype(np.float32)
            if T_np.shape[0] != E_def_np.shape[0]:
                raise ValueError(
                    f"--text_embeddings row count {T_np.shape[0]} != "
                    f"defended val rows {E_def_np.shape[0]}."
                )
            T = torch.from_numpy(T_np).to(device)
            block.update(_i2t_retrieval(E_def, T, ks))

        results["splits"][split] = block
        print(f"[{split}] {json.dumps(block, indent=None)}")

    # Per-cache JSON.
    out_json = os.path.join(args.defended_cache, "utility_metrics.json")
    try:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Wrote utility_metrics.json → {out_json}")
    except OSError as exc:
        # E.g., when --defended_cache points at a read-only system path.
        print(f"WARNING: could not write {out_json}: {exc}")

    # Optional flat CSV row per (cache, split).
    if args.csv_out:
        os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)
        # Build the row schema dynamically from the first split's keys so
        # new metrics (e.g., i2t_R@K) get a column if present.
        rows = []
        for split, block in results["splits"].items():
            rows.append({
                "defended_cache": results["defended_cache"],
                "defense_tag": results["defense_tag"],
                "defense_spec": results["defense_spec"],
                "split": split,
                **block,
            })
        all_keys: list = []
        for r in rows:
            for k in r:
                if k not in all_keys:
                    all_keys.append(k)
        write_header = not os.path.exists(args.csv_out)
        with open(args.csv_out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            if write_header:
                w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"Appended {len(rows)} row(s) → {args.csv_out}")


if __name__ == "__main__":
    main()
