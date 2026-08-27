"""Commercial-victim TEXT-embedding extractor — canonical-ID-driven, resumable.

Sibling to extract_embeds.py. Whereas extract_embeds.py runs the image side
of each victim, this script runs the text side: for every canonical image
ID, encodes its captions (from {split}_dict.json) with the same commercial
encoder and caches the results so run_defense_pipeline can compute utility
(caption retrieval, classification) in VICTIM joint space without calling
an HF text tower it doesn't have.

Output:
    data/<ds>/embeds/victim_embeddings/<victim>/text/{split}/
        ├── {split}.npy                   (N_captions, D) float32, L2-normalized
        └── {split}_caption_map.json      [[img_id_str, cap_idx_int], ...]

Row ordering: canonical image-id order × captions_per_image. With
--captions_per_image 5 and an image having 3 captions, only 3 rows land for
that image — the map records the cap_idx so downstream can rebuild per-image
groupings.

Resumability: cache prefix check + checkpoint every N captions.

Examples:
    python -m src.data_prep.extract_text_embeds --victim cohere --split val \\
        --data_root data/coco2014captions --captions_per_image 5
    python -m src.data_prep.extract_text_embeds --victim gemini2 --split train \\
        --data_root data/flickr30k --captions_per_image 5 --limit 1000
    python -m src.data_prep.extract_text_embeds --victim nvidia --split val \\
        --data_root data/rocov2 --captions_per_image 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import requests
from tqdm import tqdm

try:
    from dotenv import load_dotenv
    _loaded = load_dotenv(".env", override=False)
    if not _loaded:
        _repo_root_env = Path(__file__).resolve().parents[2] / ".env"
        if _repo_root_env.exists():
            load_dotenv(_repo_root_env, override=False)
except ImportError:
    pass


_COHERE_KEY_NAMES = ("COHERE_API_KEY", "cohere_prod_api")
_OPENROUTER_KEY_NAMES = ("OPENROUTER_API_KEY", "openrouter_api")
_OPENROUTER_MODELS = {
    "gemini2": "google/gemini-embedding-2-preview",
    "nvidia":  "nvidia/llama-nemotron-embed-vl-1b-v2:free",
}
_OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/embeddings"


def _resolve_env(*names: str, default: str = None):
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return default


# ----- IO helpers (mirror extract_embeds._atomic_save / _persist) -----------
def _atomic_save(out_path: str, arr: np.ndarray) -> None:
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, out_path)


def _atomic_save_json(out_path: str, obj) -> None:
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, out_path)


def _checkpoint_paths(cache_dir: str, split: str):
    return (
        os.path.join(cache_dir, f"{split}.npy"),
        os.path.join(cache_dir, f"{split}_caption_map.json"),
    )


def _load_existing(cache_dir: str, split: str):
    npy, map_path = _checkpoint_paths(cache_dir, split)
    if os.path.exists(npy) and os.path.exists(map_path):
        arr = np.load(npy)
        existing_map = [tuple(x) for x in json.load(open(map_path))]
        return list(arr), existing_map
    return [], []


def _persist(cache_dir: str, split: str, embeds_list, cap_map):
    arr = np.asarray(embeds_list, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-8)
    npy, map_path = _checkpoint_paths(cache_dir, split)
    _atomic_save(npy, arr)
    _atomic_save_json(map_path, [list(x) for x in cap_map])


# ----- Rate limiting --------------------------------------------------------
class RateLimiter:
    def __init__(self, max_requests: int, time_window: float = 60.0):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests: deque = deque()

    def wait_if_needed(self):
        now = time.time()
        while self.requests and self.requests[0] < now - self.time_window:
            self.requests.popleft()
        if len(self.requests) >= self.max_requests:
            sleep_time = self.requests[0] + self.time_window - now
            if sleep_time > 0:
                time.sleep(sleep_time + 0.1)
            self.requests.popleft()
        self.requests.append(time.time())


# ----- Text extractors ------------------------------------------------------
def _build_cohere_text_extractor(model_name: str = "embed-v4.0",
                                 rate_per_min: int = 40,
                                 max_retries: int = 6,
                                 batch_size: int = 96) -> Callable:
    """Cohere text-embedding extractor. embed-v4.0 supports text via
    input_type='search_document'. Batches up to ~96 texts per call.
    """
    import cohere
    from cohere.errors import TooManyRequestsError
    api_key = _resolve_env(*_COHERE_KEY_NAMES)
    if not api_key:
        raise RuntimeError(
            f"Cohere API key not found. Set one of {_COHERE_KEY_NAMES} in env or .env."
        )
    print(f"[cohere-text] api key resolved (len={len(api_key)}), "
          f"rate={rate_per_min}/min, batch={batch_size}", flush=True)
    client = cohere.ClientV2(api_key=api_key)
    rate = RateLimiter(max_requests=rate_per_min, time_window=60)

    def encode(texts: List[str]) -> np.ndarray:
        out_chunks: List[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            for attempt in range(max_retries + 1):
                rate.wait_if_needed()
                try:
                    resp = client.embed(
                        model=model_name, input_type="search_document",
                        embedding_types=["float"], texts=chunk,
                    )
                    out_chunks.append(np.asarray(resp.embeddings.float_, dtype=np.float32))
                    break
                except TooManyRequestsError:
                    if attempt >= max_retries:
                        raise
                    wait = min(60.0, 5.0 * (2 ** attempt))
                    tqdm.write(
                        f"  [cohere-text 429] waiting {wait:.0f}s before retry "
                        f"({attempt + 1}/{max_retries})", file=sys.stderr,
                    )
                    time.sleep(wait)
                except Exception as e:
                    if attempt >= max_retries:
                        raise
                    wait = min(30.0, 2.0 * (2 ** attempt))
                    tqdm.write(
                        f"  [cohere-text err] {type(e).__name__}: {e}; retrying in "
                        f"{wait:.0f}s ({attempt + 1}/{max_retries})", file=sys.stderr,
                    )
                    time.sleep(wait)
        return np.concatenate(out_chunks, axis=0) if out_chunks else np.zeros((0, 1), dtype=np.float32)
    return encode


def _build_openrouter_text_extractor(model_id: str, rate_per_min: int = 60,
                                     timeout: float = 60.0,
                                     max_retries: int = 6) -> Callable:
    """OpenRouter text extractor. Same /embeddings endpoint as the image
    side but `content` is a text block instead of image_url. One text per
    request to match the image side's rate-limiter semantics.
    """
    api_key = _resolve_env(*_OPENROUTER_KEY_NAMES)
    if not api_key:
        raise RuntimeError(
            f"OpenRouter API key not found. Set one of {_OPENROUTER_KEY_NAMES} "
            "in env or .env."
        )
    print(f"[openrouter-text] model={model_id}, rate={rate_per_min}/min, "
          f"max_retries={max_retries}, key resolved (len={len(api_key)})", flush=True)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    rate = RateLimiter(max_requests=rate_per_min, time_window=60)

    def _one(text: str) -> np.ndarray:
        body = {
            "model": model_id,
            "input": [{
                "content": [
                    {"type": "text", "text": text}
                ]
            }],
            "encoding_format": "float",
        }
        for attempt in range(max_retries + 1):
            rate.wait_if_needed()
            try:
                r = requests.post(_OPENROUTER_ENDPOINT, headers=headers,
                                  json=body, timeout=timeout)
            except (requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout) as e:
                if attempt >= max_retries:
                    raise RuntimeError(f"openrouter connection failed: {e}")
                wait = min(30.0, 2.0 * (2 ** attempt))
                tqdm.write(
                    f"  [openrouter-text net err] {type(e).__name__}; retry in "
                    f"{wait:.0f}s ({attempt + 1}/{max_retries})", file=sys.stderr,
                )
                time.sleep(wait)
                continue

            if r.status_code == 429 or 500 <= r.status_code < 600:
                if attempt >= max_retries:
                    raise RuntimeError(
                        f"openrouter http {r.status_code} after {max_retries} retries: "
                        f"{r.text[:400]}"
                    )
                hint = r.headers.get("Retry-After")
                wait = float(hint) if hint and hint.isdigit() else min(60.0, 5.0 * (2 ** attempt))
                tqdm.write(
                    f"  [openrouter-text {r.status_code}] waiting {wait:.0f}s before retry "
                    f"({attempt + 1}/{max_retries})", file=sys.stderr,
                )
                time.sleep(wait)
                continue

            if r.status_code != 200:
                raise RuntimeError(f"openrouter http {r.status_code}: {r.text[:400]}")

            data = r.json()
            if "error" in data and not data.get("data"):
                err = data["error"]
                err_code = err.get("code") if isinstance(err, dict) else None
                err_msg_lower = str(err).lower()
                is_transient = (
                    (isinstance(err_code, int) and (err_code == 429 or 500 <= err_code < 600))
                    or any(kw in err_msg_lower for kw in (
                        "timeout", "service unavailable", "internal server",
                        "bad gateway", "gateway", "rate limit",
                    ))
                )
                if is_transient and attempt < max_retries:
                    wait = min(60.0, 5.0 * (2 ** attempt))
                    tqdm.write(
                        f"  [openrouter-text payload {err_code}] waiting {wait:.0f}s before retry "
                        f"({attempt + 1}/{max_retries}): {err_msg_lower[:120]}",
                        file=sys.stderr,
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"openrouter error payload: {err}")
            try:
                emb = data["data"][0]["embedding"]
            except (KeyError, IndexError, TypeError) as e:
                raise RuntimeError(f"openrouter unexpected response: {str(data)[:400]}") from e
            return np.asarray(emb, dtype=np.float32)

        raise RuntimeError("unreachable")

    def encode(texts: List[str]) -> np.ndarray:
        return np.stack([_one(t) for t in texts], axis=0)
    return encode


def build_text_extractor(victim: str, cohere_rate: int = 40,
                         openrouter_rate: int = 60, batch_size: int = 96):
    """Return (encode, batched) where encode(List[str]) → (N, D) np.float32."""
    if victim == "cohere":
        return _build_cohere_text_extractor(rate_per_min=cohere_rate,
                                            batch_size=batch_size), True
    if victim in _OPENROUTER_MODELS:
        return _build_openrouter_text_extractor(
            _OPENROUTER_MODELS[victim], rate_per_min=openrouter_rate,
        ), False
    raise ValueError(
        f"unknown victim {victim!r} for text extraction. Valid options: "
        f"cohere, {', '.join(_OPENROUTER_MODELS)}"
    )


# ----- Driver ---------------------------------------------------------------
def _expand_captions(canonical_ids: List[str], val_dict: dict,
                     captions_per_image: int) -> List[Tuple[str, int, str]]:
    """Returns [(img_id, cap_idx, caption_text), ...] in canonical order.
    Filters out missing IDs and empty captions. Caps each image to
    captions_per_image entries (use 0 / negative for all)."""
    out: List[Tuple[str, int, str]] = []
    cap_limit = captions_per_image if captions_per_image > 0 else 10**9
    for img_id in canonical_ids:
        entry = val_dict.get(str(img_id)) or val_dict.get(img_id)
        if entry is None:
            continue
        caps = entry.get("caption") or entry.get("captions") or []
        if isinstance(caps, str):
            caps = [caps]
        for cap_idx, cap in enumerate(caps[:cap_limit]):
            if cap:
                out.append((str(img_id), cap_idx, str(cap)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    valid = ["cohere"] + list(_OPENROUTER_MODELS)
    p.add_argument("--victim", required=True, choices=valid)
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--data_root", default="data/coco2014captions",
                   help="Root containing {split}_image_ids.json and {split}_dict.json.")
    p.add_argument("--emb_root", default=None,
                   help="Output cache root. Default: {data_root}/embeds/victim_embeddings.")
    p.add_argument("--cache_subdir", default=None,
                   help="Subdir name under emb_root. Default: --victim.")
    p.add_argument("--captions_per_image", type=int, default=5,
                   help="Captions to encode per image. Default 5 (COCO/Flickr30K/"
                        "NoCaps). Use 1 for single-caption datasets (ROCOv2). "
                        "0/negative = all captions.")
    p.add_argument("--cohere_rate", type=int, default=40)
    p.add_argument("--cohere_batch", type=int, default=96,
                   help="Cohere texts per request.")
    p.add_argument("--openrouter_rate", type=int, default=60)
    p.add_argument("--checkpoint_every", type=int, default=200,
                   help="Persist after this many newly-encoded captions.")
    p.add_argument("--limit", type=int, default=0,
                   help="Process at most this many canonical IMAGE ids (0 = full).")
    args = p.parse_args()

    if args.emb_root is None:
        args.emb_root = os.path.join(args.data_root, "embeds", "victim_embeddings")
    if args.cache_subdir is None:
        args.cache_subdir = args.victim

    ids_path = os.path.join(args.data_root, f"{args.split}_image_ids.json")
    dict_path = os.path.join(args.data_root, f"{args.split}_dict.json")
    for p_ in (ids_path, dict_path):
        if not os.path.exists(p_):
            sys.exit(f"FATAL: required file missing: {p_}")

    canonical_ids = [str(x) for x in json.load(open(ids_path))]
    if args.limit > 0:
        canonical_ids = canonical_ids[: args.limit]
    val_dict = json.load(open(dict_path))
    targets = _expand_captions(canonical_ids, val_dict, args.captions_per_image)
    print(f"Canonical {args.split}: {len(canonical_ids)} image ids → "
          f"{len(targets)} captions (cap_per_img={args.captions_per_image})", flush=True)
    if not targets:
        sys.exit("FATAL: no captions to encode (empty val_dict or canonical list).")

    cache_dir = os.path.join(args.emb_root, args.cache_subdir, "text", args.split)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    embeds_list, existing_map = _load_existing(cache_dir, args.split)

    # Resume sanity: existing cache must be a prefix of targets' (id, cap_idx).
    target_keys = [(t[0], t[1]) for t in targets]
    if existing_map:
        prefix = target_keys[: len(existing_map)]
        if existing_map != prefix:
            sys.exit(
                f"\nFATAL: existing {args.split} text cache is NOT a prefix of the "
                f"canonical (image-id, cap_idx) order.\n"
                f"  cache[0..3]   = {existing_map[:3]}\n"
                f"  target[0..3] = {target_keys[:3]}\n"
                "Delete the existing cache and re-run."
            )
        cached_dim = embeds_list[0].shape[-1] if embeds_list else None
        print(f"✓ Resuming from {len(existing_map)} cached captions "
              f"(dim={cached_dim})", flush=True)

    todo = targets[len(existing_map):]
    print(f"To extract: {len(todo)} captions → {cache_dir}", flush=True)
    if not todo:
        print("Nothing to do; cache is complete.", flush=True)
        return

    encode, batched = build_text_extractor(
        args.victim, cohere_rate=args.cohere_rate,
        openrouter_rate=args.openrouter_rate,
        batch_size=args.cohere_batch,
    )
    bs = args.cohere_batch if batched else 1

    pbar = tqdm(total=len(todo), desc=f"{args.victim}/{args.split}-text")
    last_checkpoint = len(embeds_list)
    expected_dim = embeds_list[0].shape[-1] if embeds_list else None
    first_logged = False
    cap_map = list(existing_map)
    try:
        i = 0
        while i < len(todo):
            batch = todo[i: i + bs]
            texts = [b[2] for b in batch]
            try:
                feats = encode(texts)
            except Exception as e:
                print(f"\nBatch failed at i={i} (first id={batch[0][0]}, "
                      f"cap_idx={batch[0][1]}): {e}", flush=True)
                if len(embeds_list) > last_checkpoint:
                    _persist(cache_dir, args.split, embeds_list, cap_map)
                raise

            batch_dim = int(feats.shape[-1])
            if expected_dim is None:
                expected_dim = batch_dim
            if batch_dim != expected_dim:
                if len(embeds_list) > last_checkpoint:
                    _persist(cache_dir, args.split, embeds_list, cap_map)
                raise RuntimeError(
                    f"dim mismatch at batch i={i}: expected D={expected_dim}, "
                    f"got D={batch_dim}."
                )
            if not first_logged:
                tqdm.write(
                    f"  [{args.victim}/{args.split}-text] embedding dim = {expected_dim}",
                    file=sys.stderr,
                )
                first_logged = True

            for j, v in enumerate(feats):
                embeds_list.append(np.asarray(v, dtype=np.float32))
                cap_map.append((batch[j][0], batch[j][1]))
            i += len(batch)
            pbar.update(len(batch))

            if len(embeds_list) - last_checkpoint >= args.checkpoint_every:
                _persist(cache_dir, args.split, embeds_list, cap_map)
                last_checkpoint = len(embeds_list)
                tqdm.write(f"  checkpoint @ {len(embeds_list)} captions", file=sys.stderr)
    finally:
        pbar.close()

    _persist(cache_dir, args.split, embeds_list, cap_map)
    npy, map_path = _checkpoint_paths(cache_dir, args.split)
    final_dim = embeds_list[0].shape[-1] if embeds_list else 0
    print(f"\n✓ Wrote {npy} (rows={len(embeds_list)}, dim={final_dim})", flush=True)
    print(f"✓ Wrote {map_path}", flush=True)


if __name__ == "__main__":
    main()
