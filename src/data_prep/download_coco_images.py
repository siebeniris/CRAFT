"""Download COCO2014 images for the canonical {train,val,test} ID lists.

Reads image URLs from data/coco2014captions/{split}_dict.json (each entry has
a `coco_url` field) and the canonical ID order from
data/coco2014captions/{split}_image_ids.json (so we only download what we
actually use). Writes JPEGs into a FLAT directory (data/coco2014captions/images/)
named `{image_id}.jpg` — same convention as the rest of this repo's tooling
(extract_victim_embeddings.py, ImageTextDataset).

Behavior:
    - Skip files that already exist on disk.
    - Parallel downloads via ThreadPoolExecutor (default 16 workers).
    - Per-image retry with exponential backoff.
    - On Ctrl-C: stop submitting new tasks, return what's been finished.
    - Idempotent: re-running is safe and only fetches the still-missing images.

Usage:
    # All three splits in one call, default concurrency.
    python -m src.data_prep.download_coco_images

    # Just train, more workers, retry harder.
    python -m src.data_prep.download_coco_images --splits train --concurrency 32 --retries 5

    # Custom paths (for nocaps or other datasets that share the json layout).
    python -m src.data_prep.download_coco_images \\
        --data_root data/nocaps \\
        --image_dir data/nocaps/images \\
        --splits val test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import urllib.request
import urllib.error
from tqdm import tqdm


def _download_one(url: str, out_path: str, retries: int, timeout: float) -> Tuple[str, bool, str]:
    """Download a single image with exponential backoff. Atomic via .tmp+rename.

    Returns (out_path, success, error_message_or_empty).
    """
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return (out_path, True, "")

    tmp = out_path + ".tmp"
    last_err = ""
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "FewShotImageInversion/coco-fetch (research)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if not data:
                raise IOError("empty response body")
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, out_path)
            return (out_path, True, "")
        except (urllib.error.URLError, urllib.error.HTTPError, IOError, TimeoutError) as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < retries:
                time.sleep(0.5 * (2 ** attempt))   # 0.5, 1, 2, 4, ...
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return (out_path, False, last_err)


def _load_split(data_root: str, split: str) -> List[Tuple[str, str]]:
    """Return [(image_id, url), ...] for the canonical-order subset of `split`.

    Only IDs present in {split}_image_ids.json are returned, in that order.
    URLs come from {split}_dict.json's coco_url field.
    """
    ids_path = os.path.join(data_root, f"{split}_image_ids.json")
    dict_path = os.path.join(data_root, f"{split}_dict.json")
    if not os.path.exists(ids_path):
        raise FileNotFoundError(f"Canonical ids file not found: {ids_path}")
    if not os.path.exists(dict_path):
        raise FileNotFoundError(f"Dict file not found: {dict_path}")

    canonical_ids = [str(x) for x in json.load(open(ids_path))]
    dct = json.load(open(dict_path))
    pairs = []
    missing_url = []
    missing_dict = []
    for img_id in canonical_ids:
        entry = dct.get(img_id) or dct.get(int(img_id) if img_id.isdigit() else img_id)
        if entry is None:
            missing_dict.append(img_id)
            continue
        url = entry.get("coco_url")
        if not url:
            missing_url.append(img_id)
            continue
        pairs.append((img_id, url))
    if missing_dict:
        print(f"  {split}: {len(missing_dict)} ids in canonical list have no entry in "
              f"{split}_dict.json (first 3 = {missing_dict[:3]})", file=sys.stderr)
    if missing_url:
        print(f"  {split}: {len(missing_url)} dict entries have no coco_url field "
              f"(first 3 = {missing_url[:3]})", file=sys.stderr)
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/coco2014captions",
                   help="Holds {split}_dict.json + {split}_image_ids.json.")
    p.add_argument("--image_dir", default=None,
                   help="Where to put the .jpg files. Default: {data_root}/images "
                        "(FLAT layout used by ImageTextDataset and extract_victim_embeddings).")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                   choices=["train", "val", "test"])
    p.add_argument("--concurrency", type=int, default=16,
                   help="Number of parallel downloads.")
    p.add_argument("--retries", type=int, default=3,
                   help="Per-image retries with exponential backoff.")
    p.add_argument("--timeout", type=float, default=30.0,
                   help="Per-request timeout in seconds.")
    p.add_argument("--limit", type=int, default=0,
                   help="Cap downloads per split (0 = full canonical list). "
                        "Useful for smoke tests.")
    args = p.parse_args()

    if args.image_dir is None:
        args.image_dir = os.path.join(args.data_root, "images")
    Path(args.image_dir).mkdir(parents=True, exist_ok=True)

    print(f"Image directory: {args.image_dir}", flush=True)

    # Aggregate the work list across all requested splits, deduplicated by id.
    # (train/val/test ID sets are disjoint in COCO, but defensive anyway.)
    all_jobs: List[Tuple[str, str, str]] = []   # (id, url, out_path)
    seen_ids: set = set()
    for split in args.splits:
        pairs = _load_split(args.data_root, split)
        if args.limit > 0:
            pairs = pairs[: args.limit]
        n_in = len(pairs)
        n_skipped_existing = 0
        n_added = 0
        for img_id, url in pairs:
            if img_id in seen_ids:
                continue
            seen_ids.add(img_id)
            out_path = os.path.join(args.image_dir, f"{img_id}.jpg")
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                n_skipped_existing += 1
                continue
            all_jobs.append((img_id, url, out_path))
            n_added += 1
        print(f"  {split}: {n_in} canonical ids, {n_skipped_existing} already on disk, "
              f"{n_added} queued for download", flush=True)

    if not all_jobs:
        print("\nNothing to download — every canonical image is already on disk.", flush=True)
        return

    print(f"\nDownloading {len(all_jobs)} images with {args.concurrency} workers…", flush=True)
    n_ok = 0
    n_fail = 0
    failures: List[Tuple[str, str]] = []
    pbar = tqdm(total=len(all_jobs), desc="downloading")
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(_download_one, url, out, args.retries, args.timeout): (img_id, url, out)
            for img_id, url, out in all_jobs
        }
        try:
            for fut in as_completed(futures):
                img_id, url, out = futures[fut]
                _, ok, err = fut.result()
                if ok:
                    n_ok += 1
                else:
                    n_fail += 1
                    failures.append((img_id, err))
                pbar.update(1)
        except KeyboardInterrupt:
            print("\nInterrupted — cancelling remaining tasks.", flush=True)
            for f in futures:
                f.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
    pbar.close()

    print(f"\nDownloaded ok: {n_ok}", flush=True)
    print(f"Failed:        {n_fail}", flush=True)
    if failures:
        # Persist a failure log so a follow-up run can be targeted.
        fail_log = os.path.join(args.image_dir, "_download_failures.json")
        with open(fail_log, "w") as f:
            json.dump(failures, f, indent=2)
        print(f"  failure log → {fail_log}", flush=True)
        print("  first 5 failures:", flush=True)
        for img_id, err in failures[:5]:
            print(f"    {img_id}: {err}", flush=True)


if __name__ == "__main__":
    main()
