"""Post-hoc semantic-metric rescorer for existing eval runs.

Walks a root directory looking for `metrics_*.json` files; for each, locates
the matching `predictions_*.json`, computes additional metrics, and writes
the new fields BACK into `metrics_*.json` (preserving everything else).

Idempotent: skips a (metric, file) pair if the field already exists. Use
--force to overwrite.

Metrics added:
  bertscore_f_multiref / bertscore_p_multiref / bertscore_r_multiref
        BERT-embedding cosine F1/P/R, max over references per example.
  cider_multiref
        TF-IDF n-gram CIDEr (1..4-grams averaged, scaled ×10). Standard
        CIDEr (not CIDEr-D — we drop the sigma length penalty).
  clipscore
        cos(CLIP_text(pred), V_attack). Reference-free. Requires
        --attack_embeds_dir + image_id field in records (added 2026-05-11
        by eval_aligned.py — older runs lack it and skip this metric).
  bertscore_f_oracle / cider_oracle
        Same metrics applied to the topk-oracle picks (best-by-ROUGE-L)
        when --include_oracle. Useful for comparing reranker quality
        against the same upper bound the ROUGE oracle defines.

Why: BLEU/ROUGE measure n-gram overlap which can reward lexically-aligned
but semantically-poorer candidates over content-correct ones. BERTScore +
CIDEr + CLIPScore give a semantic perspective. See docs/TODO.md for the
motivating observation.

Usage:
  python -m src.image_inversion.rescore_predictions \\
      --root outputs/multicaption/ablations_v2_attack_rerank
  # Add CLIPScore:
  python -m src.image_inversion.rescore_predictions \\
      --root outputs/multicaption \\
      --attack_embeds_dir data/coco2014captions/embeds/attack_embeddings/openai_clip-vit-base-patch32
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# =============================================================================
# Metric: BERTScore (multi-ref via max-over-refs F1)
# =============================================================================
def bertscore_multiref(
    preds: List[str],
    refs_list: List[List[str]],
    *,
    model_type: str = "bert-base-uncased",
    device: str = "cuda",
    batch_size: int = 64,
) -> Dict[str, List[float]]:
    """Compute BERTScore P/R/F1 per example as the MAX over multiple refs.

    Returns dict with three N-length lists.
    """
    try:
        from bert_score import score as bert_score
    except ImportError as e:
        raise ImportError(
            "bertscore_multiref requires `pip install bert_score`. "
            "On LUMI: install into the per-user PYTHONPATH extras dir."
        ) from e

    flat_preds: List[str] = []
    flat_refs: List[str] = []
    boundaries: List[int] = [0]
    for i, refs in enumerate(refs_list):
        if not refs:
            boundaries.append(boundaries[-1])
            continue
        for r in refs:
            flat_preds.append(preds[i] if preds[i] else " ")
            flat_refs.append(r if r else " ")
        boundaries.append(len(flat_preds))

    if not flat_preds:
        N = len(preds)
        return {"f": [0.0] * N, "p": [0.0] * N, "r": [0.0] * N}

    P, R, F = bert_score(
        flat_preds, flat_refs,
        model_type=model_type, device=device,
        verbose=False, batch_size=batch_size,
    )
    P = P.cpu().numpy()
    R = R.cpu().numpy()
    F = F.cpu().numpy()

    out_p, out_r, out_f = [], [], []
    for i in range(len(refs_list)):
        s, e = boundaries[i], boundaries[i + 1]
        if s == e:
            out_p.append(0.0)
            out_r.append(0.0)
            out_f.append(0.0)
        else:
            # Max F1 over refs; report P/R at that argmax (not the maxes of P/R
            # separately) so the triplet is internally consistent.
            j = int(F[s:e].argmax()) + s
            out_p.append(float(P[j]))
            out_r.append(float(R[j]))
            out_f.append(float(F[j]))
    return {"p": out_p, "r": out_r, "f": out_f}


# =============================================================================
# Metric: CIDEr (multi-ref, in-process — no pycocoevalcap dependency)
# =============================================================================
def _tokenize_simple(s: str) -> List[str]:
    """Lower-case + whitespace tokenize. CIDEr is robust to this approximation."""
    return s.lower().strip().split()


def _ngram_counts(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def cider_multiref(
    preds: List[str],
    refs_list: List[List[str]],
    *,
    n_max: int = 4,
    sigma: float = 6.0,
) -> List[float]:
    """Vanilla CIDEr (n=1..4 averaged, scaled ×10). Optional length-penalty
    sigma (CIDEr-D variant); set sigma=0 to disable.

    Document frequency is computed over the union of all reference captions
    in the dataset, then IDF = log(N / df).
    """
    pred_toks = [_tokenize_simple(p) for p in preds]
    refs_toks = [[_tokenize_simple(r) for r in refs] for refs in refs_list]
    N = max(1, len(preds))

    # Document frequency per n-gram length, computed over all references.
    df_per_n: List[Counter] = []
    for n in range(1, n_max + 1):
        df = Counter()
        for refs in refs_toks:
            for r in refs:
                for g in set(_ngram_counts(r, n).keys()):
                    df[g] += 1
        df_per_n.append(df)

    def _idf(g: tuple, df: Counter) -> float:
        return math.log(N / max(1, df.get(g, 1)))

    def _weighted_vec(tokens: List[str], n: int) -> Tuple[Dict[tuple, float], float, int]:
        counts = _ngram_counts(tokens, n)
        df = df_per_n[n - 1]
        v: Dict[tuple, float] = {}
        norm = 0.0
        for g, c in counts.items():
            w = c * _idf(g, df)
            v[g] = w
            norm += w * w
        return v, math.sqrt(norm), len(tokens)

    scores: List[float] = []
    for i in range(len(preds)):
        per_n: List[float] = []
        for n in range(1, n_max + 1):
            v_pred, np_norm, len_pred = _weighted_vec(pred_toks[i], n)
            if np_norm == 0 or not refs_toks[i]:
                per_n.append(0.0)
                continue
            sims: List[float] = []
            for r in refs_toks[i]:
                v_ref, nr_norm, len_ref = _weighted_vec(r, n)
                if nr_norm == 0:
                    sims.append(0.0)
                    continue
                dot = 0.0
                for g, w in v_pred.items():
                    if g in v_ref:
                        dot += w * v_ref[g]
                sim = dot / (np_norm * nr_norm)
                if sigma > 0:
                    delta = abs(len_pred - len_ref)
                    sim *= math.exp(-(delta ** 2) / (2 * sigma * sigma))
                sims.append(sim)
            per_n.append(sum(sims) / len(sims))
        scores.append(10.0 * sum(per_n) / len(per_n))
    return scores


# =============================================================================
# Metric: CLIPScore (reference-free; requires V_attack cache + image_id)
# =============================================================================
class _CLIPTextScorer:
    """Lazy CLIP text encoder + V_attack cache for CLIPScore."""

    def __init__(
        self,
        attack_embeds_dir: str,
        *,
        cache_split: str = "val",
        base_image_model: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None,
    ):
        from transformers import CLIPModel, CLIPTokenizer
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        npy = os.path.join(attack_embeds_dir, cache_split, f"{cache_split}.npy")
        ids = os.path.join(attack_embeds_dir, cache_split, f"{cache_split}_image_ids.json")
        if not (os.path.exists(npy) and os.path.exists(ids)):
            raise FileNotFoundError(
                f"attack_embeds_dir missing: {npy} or {ids}"
            )
        arr = np.load(npy).astype("float32")
        arr = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
        with open(ids) as f:
            cids = [str(x) for x in json.load(f)]
        self._v_attack = torch.from_numpy(arr).to(device)
        self._id_to_row = {cid: i for i, cid in enumerate(cids)}

        clip = CLIPModel.from_pretrained(base_image_model).to(device).eval()
        self._tokenizer = CLIPTokenizer.from_pretrained(base_image_model)
        self._text_model = clip.text_model
        self._text_projection = clip.text_projection

    @torch.no_grad()
    def score(self, preds: List[str], image_ids: List[Optional[str]],
              *, batch_size: int = 128) -> List[float]:
        """cos(CLIP_text(pred), V_attack[image_id]) per example.

        Returns NaN for examples with missing image_id or missing cache row.
        """
        out: List[float] = [float("nan")] * len(preds)
        # Group examples that have valid rows.
        valid_idx = [
            i for i, cid in enumerate(image_ids)
            if cid is not None and str(cid) in self._id_to_row
        ]
        if not valid_idx:
            return out
        for s in range(0, len(valid_idx), batch_size):
            chunk = valid_idx[s:s + batch_size]
            texts = [preds[i] if preds[i] else " " for i in chunk]
            rows = [self._id_to_row[str(image_ids[i])] for i in chunk]
            tokens = self._tokenizer(
                texts, padding=True, truncation=True,
                max_length=77, return_tensors="pt",
            ).to(self.device)
            out_pool = self._text_model(**tokens).pooler_output
            txt_emb = self._text_projection(out_pool).float()
            txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            v = self._v_attack[rows]
            sims = (txt_emb * v).sum(-1).cpu().tolist()
            for k, j in enumerate(chunk):
                out[j] = float(sims[k])
        return out


# =============================================================================
# Walk: locate metrics_*.json + matching predictions_*.json
# =============================================================================
def _find_pairs(root: str) -> List[Tuple[str, str]]:
    """Return list of (metrics_path, predictions_path) pairs found under root."""
    pairs: List[Tuple[str, str]] = []
    for metrics_path in glob.glob(os.path.join(root, "**", "metrics_*.json"), recursive=True):
        fn = os.path.basename(metrics_path)
        # metrics_<suffix>.json → predictions_<suffix>.json
        suffix = fn[len("metrics_"):-len(".json")]
        pred_path = os.path.join(os.path.dirname(metrics_path), f"predictions_{suffix}.json")
        if os.path.exists(pred_path):
            pairs.append((metrics_path, pred_path))
    return pairs


# =============================================================================
# Per-cell rescore
# =============================================================================
def _rescore_cell(
    metrics_path: str,
    pred_path: str,
    *,
    do_bertscore: bool,
    do_cider: bool,
    clip_scorer: Optional[_CLIPTextScorer],
    include_oracle: bool,
    force: bool,
    bertscore_model: str,
    device: str,
) -> Dict[str, str]:
    """Compute & merge new metrics into the metrics_*.json file. Returns
    a dict of {field: 'computed'|'skipped'|'na'} for logging."""
    with open(metrics_path) as f:
        metrics = json.load(f)
    with open(pred_path) as f:
        records = json.load(f)

    log: Dict[str, str] = {}

    # Records may be a list of dicts (new schema) or a list of strings (older
    # schema where only the pred text was saved). String-only records can
    # still get rescored if the corresponding metrics file carries multi-ref
    # data, but lacking that we'll skip the cell with a clear log message.
    if not isinstance(records, list) or not records:
        return {"error": f"empty / non-list predictions: type={type(records).__name__}"}
    if isinstance(records[0], str):
        return {"error": "string-only predictions schema (no refs/topk) — skipping"}
    if not isinstance(records[0], dict):
        return {"error": f"unsupported record type {type(records[0]).__name__}"}

    preds = [r.get("pred", "") for r in records]
    refs_list = [r.get("references", []) or [] for r in records]
    image_ids = [r.get("image_id") for r in records]
    topk = [r.get("topk", []) or [] for r in records]
    oracle_indices = metrics.get("oracle_indices")  # not usually saved; fallback below
    # Multi-ref refs may be missing (e.g. old single-ref runs). If absent,
    # treat each example's single ref as a one-element multi-ref list so the
    # metrics still compute meaningfully.
    if not any(refs_list):
        refs_list = [[r.get("ref", "")] for r in records]

    # ------- BERTScore (multi-ref) ----------------------------------------
    if do_bertscore:
        if not force and "bertscore_f_multiref" in metrics:
            log["bertscore"] = "skipped (already present)"
        else:
            try:
                bs = bertscore_multiref(
                    preds, refs_list,
                    model_type=bertscore_model, device=device,
                )
                metrics["bertscore_f_multiref"] = round(float(np.mean(bs["f"])), 4)
                metrics["bertscore_p_multiref"] = round(float(np.mean(bs["p"])), 4)
                metrics["bertscore_r_multiref"] = round(float(np.mean(bs["r"])), 4)
                metrics["bertscore_model"] = bertscore_model
                log["bertscore"] = f"f={metrics['bertscore_f_multiref']:.4f}"
            except Exception as e:
                log["bertscore"] = f"ERROR: {type(e).__name__}: {e}"

    # ------- CIDEr (multi-ref) --------------------------------------------
    if do_cider:
        if not force and "cider_multiref" in metrics:
            log["cider"] = "skipped (already present)"
        else:
            try:
                cs = cider_multiref(preds, refs_list)
                metrics["cider_multiref"] = round(float(np.mean(cs)), 4)
                log["cider"] = f"{metrics['cider_multiref']:.4f}"
            except Exception as e:
                log["cider"] = f"ERROR: {type(e).__name__}: {e}"

    # ------- CLIPScore (ref-free; requires image_id + V_attack cache) -----
    if clip_scorer is not None:
        if not force and "clipscore" in metrics:
            log["clipscore"] = "skipped (already present)"
        elif not any(cid is not None for cid in image_ids):
            log["clipscore"] = "na (no image_ids in predictions file; re-run eval to capture)"
        else:
            try:
                cs = clip_scorer.score(preds, image_ids)
                cs_arr = np.array([x for x in cs if not math.isnan(x)], dtype="float64")
                if len(cs_arr) > 0:
                    metrics["clipscore"] = round(float(cs_arr.mean()), 4)
                    metrics["clipscore_n_covered"] = int(len(cs_arr))
                    log["clipscore"] = f"{metrics['clipscore']:.4f} (n={len(cs_arr)}/{len(preds)})"
                else:
                    log["clipscore"] = "na (no covered image_ids)"
            except Exception as e:
                log["clipscore"] = f"ERROR: {type(e).__name__}: {e}"

    # ------- Oracle@K rescoring (semantic-metric version) -----------------
    if include_oracle and topk and any(t for t in topk):
        # Build "oracle" predictions = best of K under EACH new metric
        # (different metrics may pick different oracles). For now we compute
        # only the "oracle@K under metric X" — i.e., max over K's metric.
        # That's the upper bound when picking from the K-beam pool with the
        # new metric as the scoring function.
        if do_bertscore and (force or "bertscore_f_oracle" not in metrics):
            try:
                per_image_f: List[float] = []
                for cands, refs in zip(topk, refs_list):
                    if not cands or not refs:
                        per_image_f.append(0.0)
                        continue
                    bs = bertscore_multiref(
                        cands, [refs] * len(cands),
                        model_type=bertscore_model, device=device,
                    )
                    per_image_f.append(float(max(bs["f"])))
                metrics["bertscore_f_oracle"] = round(float(np.mean(per_image_f)), 4)
                log["bertscore_oracle"] = f"f={metrics['bertscore_f_oracle']:.4f}"
            except Exception as e:
                log["bertscore_oracle"] = f"ERROR: {type(e).__name__}: {e}"

        if do_cider and (force or "cider_oracle" not in metrics):
            try:
                per_image: List[float] = []
                for cands, refs in zip(topk, refs_list):
                    if not cands or not refs:
                        per_image.append(0.0)
                        continue
                    cs = cider_multiref(cands, [refs] * len(cands))
                    per_image.append(float(max(cs)))
                metrics["cider_oracle"] = round(float(np.mean(per_image)), 4)
                log["cider_oracle"] = f"{metrics['cider_oracle']:.4f}"
            except Exception as e:
                log["cider_oracle"] = f"ERROR: {type(e).__name__}: {e}"

    # Atomic write.
    tmp = metrics_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(metrics, f, indent=2)
    os.replace(tmp, metrics_path)
    return log


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=str, required=True,
                   help="Root directory to walk for metrics_*.json files.")
    p.add_argument("--skip_bertscore", action="store_true",
                   help="Don't compute BERTScore (skips bert_score import).")
    p.add_argument("--skip_cider", action="store_true",
                   help="Don't compute CIDEr.")
    p.add_argument("--attack_embeds_dir", type=str, default=None,
                   help="Attack-side embedding cache root. Required for CLIPScore. "
                        "Layout: <dir>/<cache_split>/<cache_split>.npy + .json. "
                        "Without this, CLIPScore is skipped.")
    p.add_argument("--cache_split", type=str, default="val")
    p.add_argument("--base_image_model", type=str, default="openai/clip-vit-base-patch32",
                   help="CLIP model whose text tower scores candidates for CLIPScore.")
    p.add_argument("--bertscore_model", type=str, default="bert-base-uncased",
                   help="bert_score model_type. bert-base-uncased is the most "
                        "compatible default; roberta-large is the standard "
                        "in BERTScore papers but can hit transformers lazy-import "
                        "errors depending on installed deps.")
    p.add_argument("--include_oracle", action="store_true",
                   help="Also rescore the topk-oracle (max-metric pick from K-beam pool). "
                        "More expensive — runs metrics K times per cell. Adds "
                        "bertscore_f_oracle / cider_oracle fields.")
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing metric fields instead of skipping.")
    p.add_argument("--limit", type=int, default=None,
                   help="Process at most N cells (for smoke-testing).")
    p.add_argument("--device", type=str, default=None,
                   help="Override device (default: cuda if available, else cpu).")
    return p.parse_args()


def main():
    import sys as _sys
    try:
        _sys.stdout.reconfigure(line_buffering=True)
        _sys.stderr.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> rescore_predictions: device={device}", flush=True)

    pairs = _find_pairs(args.root)
    print(f">>> found {len(pairs)} (metrics, predictions) pairs under {args.root}", flush=True)
    if args.limit:
        pairs = pairs[: args.limit]
        print(f">>> limiting to {len(pairs)} (per --limit)", flush=True)

    do_bertscore = not args.skip_bertscore
    do_cider = not args.skip_cider

    # Lazy CLIP scorer (only loaded if --attack_embeds_dir given).
    clip_scorer: Optional[_CLIPTextScorer] = None
    if args.attack_embeds_dir:
        print(f">>> loading CLIP scorer from {args.attack_embeds_dir} "
              f"(split={args.cache_split}) ...", flush=True)
        clip_scorer = _CLIPTextScorer(
            args.attack_embeds_dir,
            cache_split=args.cache_split,
            base_image_model=args.base_image_model,
            device=device,
        )

    n_ok = 0
    n_err = 0
    for i, (m_path, p_path) in enumerate(pairs):
        t0 = time.time()
        rel = os.path.relpath(m_path, args.root)
        try:
            log = _rescore_cell(
                m_path, p_path,
                do_bertscore=do_bertscore,
                do_cider=do_cider,
                clip_scorer=clip_scorer,
                include_oracle=args.include_oracle,
                force=args.force,
                bertscore_model=args.bertscore_model,
                device=device,
            )
        except Exception as e:
            n_err += 1
            print(f"[{i + 1:>3}/{len(pairs)}]  ERROR  {rel}  "
                  f"{type(e).__name__}: {e}", flush=True)
            continue
        wall = time.time() - t0
        log_str = "  ".join(f"{k}={v}" for k, v in log.items()) or "(nothing to do)"
        print(f"[{i + 1:>3}/{len(pairs)}]  {wall:5.1f}s  {rel}  {log_str}", flush=True)
        n_ok += 1

    print(f"\nDone. Rescored {n_ok}/{len(pairs)} cells under {args.root}"
          f" ({n_err} errors).", flush=True)


if __name__ == "__main__":
    main()
