"""Unified victim-embedding extractor — canonical-ID-driven, resumable, multi-provider.

Drives all supported encoders against a fixed canonical image-ID order and
writes results to:

    data/coco2014captions/embeds/victim_embeddings/{victim}/{split}/
        ├── {split}.npy             (N, D) float32, L2-normalized
        └── {split}_image_ids.json  same order as data/coco2014captions/{split}_image_ids.json

Canonical ID source (placed at the top level of the data dir):
    data/coco2014captions/{train,val,test}_image_ids.json

This guarantees row-aligned embeddings across all victims for a given split,
so the alignment fit and eval can pair rows by index without rebuilding any
id-to-row dict.

Supported victims:
    clip        — openai/clip-vit-large-patch14, HuggingFace local. Use
                  --clip_model_name openai/clip-vit-base-patch32 to extract
                  the attack/Y-side cache.
    nomic       — nomic-ai/nomic-embed-vision-v1.5, HuggingFace local.
    cohere      — Cohere embed-v4.0, direct Cohere API. Needs COHERE_API_KEY
                  (or `cohere_api` / `cohere_prod_api`) in env or .env.
    gemini2     — google/gemini-embedding-2-preview via OpenRouter.
    nvidia      — nvidia/llama-nemotron-embed-vl-1b-v2 via OpenRouter.

OpenRouter providers (gemini2, nvidia) need OPENROUTER_API_KEY (or
`openrouter_api`) in env or .env. The .env file is auto-loaded at startup.

Resumability:
    Cache written every --checkpoint_every successfully-encoded ids; resume
    from the most recent partial cache on restart. Critical for the API-based
    backends that hit rate limits or 5xx mid-run.

Examples:
    # Local HF (fast on a GPU)
    python -m src.data_prep.extract_embeds --victim clip --split train \\
        --image_dir data/coco2014captions/images
    python -m src.data_prep.extract_embeds --victim nomic --split val \\
        --image_dir data/coco2014captions/images

    # Attack-side cache (CLIP-base-patch32) — same script, different output dir
    python -m src.data_prep.extract_embeds --victim clip --split train \\
        --image_dir data/coco2014captions/images \\
        --clip_model_name openai/clip-vit-base-patch32 \\
        --emb_root data/coco2014captions/embeds/attack_embeddings \\
        --cache_subdir openai_clip-vit-base-patch32

    # API-based (.env auto-loads keys)
    python -m src.data_prep.extract_embeds --victim cohere  --split val \\
        --image_dir data/coco2014captions/images
    python -m src.data_prep.extract_embeds --victim gemini2 --split val \\
        --image_dir data/coco2014captions/images
    python -m src.data_prep.extract_embeds --victim nvidia  --split val \\
        --image_dir data/coco2014captions/images
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Callable, List

import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# Auto-load .env so API keys / GCP project populate os.environ before any
# extractor reads them. Look in cwd first, then repo root.
try:
    from dotenv import load_dotenv
    _loaded = load_dotenv(".env", override=False)
    if not _loaded:
        _repo_root_env = Path(__file__).resolve().parents[2] / ".env"
        if _repo_root_env.exists():
            load_dotenv(_repo_root_env, override=False)
except ImportError:
    pass


# Recognised key names. UPPER_CASE preferred but lowercase variants from
# the ranker repo's .env are accepted so we don't force a rename.
_COHERE_KEY_NAMES = ("COHERE_API_KEY", "cohere_prod_api")
_OPENROUTER_KEY_NAMES = ("OPENROUTER_API_KEY", "openrouter_api" )

# OpenRouter model slugs for the multimodal-embedding endpoints we use.
# `victim` flag → OpenRouter model id. Add entries here to expose more
# OpenRouter-hosted embedders.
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


# ---------------------------------------------------------------- io helpers
def _canonical_ids_path(data_root: str, split: str) -> str:
    return os.path.join(data_root, f"{split}_image_ids.json")


def _cache_dir(emb_root: str, victim: str, split: str) -> str:
    return os.path.join(emb_root, victim, split)


def _atomic_save(out_path: str, arr: np.ndarray) -> None:
    """np.save auto-appends '.npy' if the path doesn't end with it. Pass an
    open file handle to bypass that behavior so our '.tmp' suffix actually
    sticks; otherwise the rename would fail."""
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
        os.path.join(cache_dir, f"{split}_image_ids.json"),
    )


def _load_existing(cache_dir: str, split: str):
    """Returns (existing_embeddings_list, existing_ids_list) for resume."""
    npy, ids = _checkpoint_paths(cache_dir, split)
    if os.path.exists(npy) and os.path.exists(ids):
        arr = np.load(npy)
        existing_ids = [str(x) for x in json.load(open(ids))]
        return list(arr), existing_ids
    return [], []


def _persist(cache_dir: str, split: str, embeds_list, ids_list):
    arr = np.asarray(embeds_list, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-8)
    npy, ids = _checkpoint_paths(cache_dir, split)
    _atomic_save(npy, arr)
    _atomic_save_json(ids, ids_list)


# ------------------------------------------------------------- rate limiting
class RateLimiter:
    """Token-bucket rate limiter for API calls."""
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


# -------------------------------------------------------------- extractors
def _build_clip_extractor(model_name: str, device: str) -> Callable:
    from src.inversion_utils import load_hf_clip_modules
    vit, _, _, processor, projection, _ = load_hf_clip_modules(model_name, device)
    vit.eval(); projection.eval()
    for p in vit.parameters(): p.requires_grad = False
    for p in projection.parameters(): p.requires_grad = False
    print(f"[clip] loaded {model_name}", flush=True)

    @torch.no_grad()
    def encode(image_paths: List[str]) -> np.ndarray:
        imgs = [Image.open(p).convert("RGB") for p in image_paths]
        pv = processor(images=imgs, return_tensors="pt").pixel_values.to(device)
        feats = projection(vit(pixel_values=pv).pooler_output)
        feats = F.normalize(feats, p=2, dim=-1)
        return feats.cpu().numpy()
    return encode


def _build_nomic_extractor(device: str) -> Callable:
    # Nomic uses _tied_weights_keys (legacy API) + trust_remote_code.
    from transformers import AutoImageProcessor, AutoModel
    import transformers.modeling_utils as _mu

    _orig = getattr(_mu.PreTrainedModel, "mark_tied_weights_as_initialized", None)
    if _orig is not None:
        def _safe(self, loading_info):
            try: _orig(self, loading_info)
            except AttributeError: pass
        _mu.PreTrainedModel.mark_tied_weights_as_initialized = _safe
    try:
        processor = AutoImageProcessor.from_pretrained("nomic-ai/nomic-embed-vision-v1.5")
        model = AutoModel.from_pretrained("nomic-ai/nomic-embed-vision-v1.5", trust_remote_code=True)
    finally:
        if _orig is not None:
            _mu.PreTrainedModel.mark_tied_weights_as_initialized = _orig
    model = model.to(device).eval()
    for p in model.parameters(): p.requires_grad = False
    print("[nomic] loaded nomic-ai/nomic-embed-vision-v1.5", flush=True)

    @torch.no_grad()
    def encode(image_paths: List[str]) -> np.ndarray:
        imgs = [Image.open(p).convert("RGB") for p in image_paths]
        inputs = processor(imgs, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = model(**inputs).last_hidden_state[:, 0]
        out = F.normalize(out, p=2, dim=-1)
        return out.cpu().numpy()
    return encode


def _build_cohere_extractor(model_name: str = "embed-v4.0",
                             rate_per_min: int = 40,
                             max_retries: int = 6) -> Callable:
    """Cohere extractor: one image per call, rate-limited, retries 429s.

    Default rate (40/min) matches Cohere's Trial tier. Bump to 1000+ if you
    have a Production key.
    """
    import cohere
    from cohere.errors import TooManyRequestsError
    api_key = _resolve_env(*_COHERE_KEY_NAMES)
    if not api_key:
        raise RuntimeError(
            f"Cohere API key not found. Set one of {_COHERE_KEY_NAMES} as an env "
            "var or in .env (auto-loaded at startup)."
        )
    print(f"[cohere] api key resolved (len={len(api_key)}), rate={rate_per_min}/min, "
          f"max_retries={max_retries}", flush=True)
    client = cohere.ClientV2(api_key=api_key)
    rate = RateLimiter(max_requests=rate_per_min, time_window=60)

    def _one(image_path: str) -> np.ndarray:
        with open(image_path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode("utf-8")
        data_url = f"data:image/jpeg;base64,{b64}"
        for attempt in range(max_retries + 1):
            rate.wait_if_needed()
            try:
                resp = client.embed(
                    model=model_name, input_type="image",
                    embedding_types=["float"], images=[data_url],
                )
                return np.asarray(resp.embeddings.float_, dtype=np.float32).squeeze(0)
            except TooManyRequestsError as e:
                if attempt >= max_retries:
                    raise
                wait = min(60.0, 5.0 * (2 ** attempt))   # 5,10,20,40,60,60
                tqdm.write(
                    f"  [cohere 429] waiting {wait:.0f}s before retry "
                    f"({attempt + 1}/{max_retries})", file=sys.stderr,
                )
                time.sleep(wait)
            except Exception as e:
                # Other transient errors (5xx, network): smaller backoff.
                if attempt >= max_retries:
                    raise
                wait = min(30.0, 2.0 * (2 ** attempt))
                tqdm.write(
                    f"  [cohere err] {type(e).__name__}: {e}; retrying in "
                    f"{wait:.0f}s ({attempt + 1}/{max_retries})", file=sys.stderr,
                )
                time.sleep(wait)
        raise RuntimeError("unreachable")

    def encode(image_paths: List[str]) -> np.ndarray:
        return np.stack([_one(p) for p in image_paths], axis=0)
    return encode


def _build_openrouter_extractor(model_id: str, rate_per_min: int = 60,
                                 timeout: float = 60.0,
                                 max_retries: int = 6) -> Callable:
    """OpenRouter image-embedding extractor: POST one image per request,
    rate-limited, retries 429/5xx. Used for gemini2 and nvidia.

    Body shape (OpenAI-vision compatible — OpenRouter passes through):
        {
          "model": "<openrouter-model-id>",
          "input": [{"content": [{"type": "image_url",
                                  "image_url": {"url": "data:image/jpeg;base64,..."}}]}],
          "encoding_format": "float"
        }
    Response: data[0].embedding is the float vector.
    """
    api_key = _resolve_env(*_OPENROUTER_KEY_NAMES)
    if not api_key:
        raise RuntimeError(
            f"OpenRouter API key not found. Set one of {_OPENROUTER_KEY_NAMES} as "
            "an env var or in .env (auto-loaded at startup)."
        )
    print(f"[openrouter] model={model_id}, rate={rate_per_min}/min, "
          f"max_retries={max_retries}, key resolved (len={len(api_key)})", flush=True)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    rate = RateLimiter(max_requests=rate_per_min, time_window=60)

    def _one(image_path: str) -> np.ndarray:
        with open(image_path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode("utf-8")
        data_url = f"data:image/jpeg;base64,{b64}"
        body = {
            "model": model_id,
            "input": [{
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}}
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
                    f"  [openrouter net err] {type(e).__name__}; retry in "
                    f"{wait:.0f}s ({attempt + 1}/{max_retries})", file=sys.stderr,
                )
                time.sleep(wait)
                continue

            # Retry on 429 (rate limit) and 5xx (transient server error).
            if r.status_code == 429 or 500 <= r.status_code < 600:
                if attempt >= max_retries:
                    raise RuntimeError(
                        f"openrouter http {r.status_code} after {max_retries} retries: "
                        f"{r.text[:400]}"
                    )
                # Honor Retry-After if provided; else backoff.
                hint = r.headers.get("Retry-After")
                wait = float(hint) if hint and hint.isdigit() else min(60.0, 5.0 * (2 ** attempt))
                tqdm.write(
                    f"  [openrouter {r.status_code}] waiting {wait:.0f}s before retry "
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
                # Detect transient errors that come back as 200-OK-with-error-payload
                # (OpenRouter wrapping a downstream provider 502/503/504 etc.).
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
                        f"  [openrouter payload {err_code}] waiting {wait:.0f}s before retry "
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

    def encode(image_paths: List[str]) -> np.ndarray:
        return np.stack([_one(p) for p in image_paths], axis=0)
    return encode


def build_extractor(victim: str, device: str,
                    clip_model_name: str = "openai/clip-vit-large-patch14",
                    cohere_rate: int = 100, openrouter_rate: int = 60):
    """Return (encode, single_image_per_call) tuple.

    encode(image_paths: List[str]) → (B, D) np.float32

    `single_image_per_call`: if True, the inner batch should always be 1
    (the API takes one image per request). HF backends can batch; API
    backends iterate inside.
    """
    if victim == "clip":
        return _build_clip_extractor(clip_model_name, device), False
    if victim == "nomic":
        return _build_nomic_extractor(device), False
    if victim == "cohere":
        return _build_cohere_extractor(rate_per_min=cohere_rate), True
    if victim in _OPENROUTER_MODELS:
        return _build_openrouter_extractor(_OPENROUTER_MODELS[victim],
                                            rate_per_min=openrouter_rate), True
    raise ValueError(
        f"unknown victim: {victim!r}. Valid options: "
        f"clip, nomic, cohere, {', '.join(_OPENROUTER_MODELS)}"
    )


# ----------------------------------------------------------------- driver
def main():
    p = argparse.ArgumentParser(description=__doc__)
    valid = ["clip", "nomic", "cohere"] + list(_OPENROUTER_MODELS)
    p.add_argument("--victim", required=True, choices=valid)
    p.add_argument("--split", required=True,
                   help="Split name. Drives the canonical ID file "
                        "{data_root}/{split}_image_ids.json and the cache path "
                        "{split}/{split}.npy. Usually train/val/test, but any "
                        "name works (e.g. 'trainfull' for a full-train cache).")
    p.add_argument("--image_dir", required=True,
                   help="Directory with {image_id}.jpg files (FLAT layout).")
    p.add_argument("--data_root", default="data/coco2014captions",
                   help="Root containing {split}_image_ids.json.")
    p.add_argument("--emb_root", default=None,
                   help="Output cache root. Default: {data_root}/embeds/victim_embeddings. "
                        "Override (e.g. {data_root}/embeds/attack_embeddings) when "
                        "extracting the Y-side cache.")
    p.add_argument("--cache_subdir", default=None,
                   help="Subdir name under emb_root. Default: --victim. "
                        "Set to e.g. 'openai_clip-vit-base-patch32' for the attack cache.")
    p.add_argument("--clip_model_name", default="openai/clip-vit-large-patch14",
                   help="HF CLIP variant when --victim=clip.")
    p.add_argument("--batch_size", type=int, default=16,
                   help="Images per encoder call (HF only; API backends always do 1).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cohere_rate", type=int, default=40,
                   help="Cohere requests/min (default 40 = Trial tier; bump to "
                        "1000+ for Production keys).")
    p.add_argument("--openrouter_rate", type=int, default=60,
                   help="OpenRouter requests/min (default 60, raise if your tier allows).")
    p.add_argument("--checkpoint_every", type=int, default=100)
    p.add_argument("--limit", type=int, default=0,
                   help="Process at most this many ids (0 = full canonical list). "
                        "Useful for smoke tests.")
    args = p.parse_args()

    if args.emb_root is None:
        args.emb_root = os.path.join(args.data_root, "embeds", "victim_embeddings")
    if args.cache_subdir is None:
        args.cache_subdir = args.victim

    canonical_ids = json.load(open(_canonical_ids_path(args.data_root, args.split)))
    canonical_ids = [str(x) for x in canonical_ids]
    if args.limit > 0:
        canonical_ids = canonical_ids[: args.limit]
    print(f"Canonical {args.split} list: {len(canonical_ids)} ids "
          f"(first 3 = {canonical_ids[:3]})", flush=True)

    cache_dir = _cache_dir(args.emb_root, args.cache_subdir, args.split)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    embeds_list, existing_ids = _load_existing(cache_dir, args.split)
    existing_set = set(existing_ids)
    if existing_ids:
        prefix = canonical_ids[: len(existing_ids)]
        if existing_ids != prefix:
            sys.exit(
                f"\nFATAL: existing {args.split} cache is NOT a prefix of the canonical order.\n"
                f"  cache[0..3]   = {existing_ids[:3]}\n"
                f"  canonical[0..3] = {canonical_ids[:3]}\n"
                "Delete the existing cache and re-run, or fix the canonical file."
            )
        cached_dim = embeds_list[0].shape[-1] if embeds_list else None
        print(f"✓ Resuming from {len(existing_ids)} cached embeddings "
              f"(dim={cached_dim})", flush=True)

    todo = [i for i in canonical_ids if i not in existing_set]
    print(f"To extract: {len(todo)} ids → {cache_dir}", flush=True)
    if not todo:
        print("Nothing to do; cache is complete.", flush=True)
        return

    encode, single_image = build_extractor(
        args.victim, args.device,
        clip_model_name=args.clip_model_name,
        cohere_rate=args.cohere_rate,
        openrouter_rate=args.openrouter_rate,
    )
    bs = 1 if single_image else args.batch_size

    pbar = tqdm(total=len(todo), desc=f"{args.victim}/{args.split}")
    i = 0
    last_checkpoint = len(embeds_list)
    expected_dim = embeds_list[0].shape[-1] if embeds_list else None
    first_logged = False
    try:
        while i < len(todo):
            batch_ids = todo[i: i + bs]
            paths = [os.path.join(args.image_dir, f"{img_id}.jpg") for img_id in batch_ids]
            try:
                feats = encode(paths)
            except Exception as e:
                print(f"\nBatch failed at i={i} (ids[0]={batch_ids[0]}): {e}", flush=True)
                if len(embeds_list) > last_checkpoint:
                    canon_ids_so_far = canonical_ids[: len(embeds_list)]
                    _persist(cache_dir, args.split, embeds_list, canon_ids_so_far)
                raise

            # Dimension sanity: every batch must match the first one (and any
            # cached prefix). Mismatch = provider returned the wrong vector
            # shape (truncated, error placeholder, etc.) — abort loud rather
            # than silently writing a corrupted cache.
            batch_dim = int(feats.shape[-1])
            if expected_dim is None:
                expected_dim = batch_dim
            if batch_dim != expected_dim:
                if len(embeds_list) > last_checkpoint:
                    canon_ids_so_far = canonical_ids[: len(embeds_list)]
                    _persist(cache_dir, args.split, embeds_list, canon_ids_so_far)
                raise RuntimeError(
                    f"dim mismatch at batch i={i} (ids[0]={batch_ids[0]}): "
                    f"expected D={expected_dim}, got D={batch_dim}. "
                    "Provider may be returning truncated or error-placeholder vectors."
                )
            if not first_logged:
                tqdm.write(
                    f"  [{args.victim}/{args.split}] embedding dim = {expected_dim}",
                    file=sys.stderr,
                )
                first_logged = True

            for v in feats:
                embeds_list.append(np.asarray(v, dtype=np.float32))
            i += len(batch_ids)
            pbar.update(len(batch_ids))

            if len(embeds_list) - last_checkpoint >= args.checkpoint_every:
                canon_ids_so_far = canonical_ids[: len(embeds_list)]
                _persist(cache_dir, args.split, embeds_list, canon_ids_so_far)
                last_checkpoint = len(embeds_list)
                tqdm.write(f"  checkpoint @ {len(embeds_list)} ids", file=sys.stderr)
    finally:
        pbar.close()

    _persist(cache_dir, args.split, embeds_list, canonical_ids[: len(embeds_list)])
    npy, ids = _checkpoint_paths(cache_dir, args.split)
    final_dim = embeds_list[0].shape[-1] if embeds_list else 0
    print(f"\n✓ Wrote {npy} (rows={len(embeds_list)}, dim={final_dim})", flush=True)
    print(f"✓ Wrote {ids}", flush=True)


if __name__ == "__main__":
    main()
