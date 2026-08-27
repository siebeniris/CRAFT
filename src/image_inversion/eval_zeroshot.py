"""
Zero-shot CLIP-grounded inversion baseline ("Approach 0").

No trained decoder, no alignment matrix. For each image:
  1. CLIP-encode the image -> visual_projection -> normalize.
  2. Use a frozen causal LM with a fixed prompt to propose candidates.
  3. Rerank (or step-level beam) using CLIPTextCosineScorer against the
     image embedding from step 1.

Pipelines exposed:
  --decoding_pipeline clip_rerank      (HF generate K candidates + CLIP rerank)
  --decoding_pipeline ad_beam          (step-level adversarial beam, CLIP scorer)

Batch mode (new):
  --decoding_pipelines clip_rerank ad_beam
  Sweeps over multiple pipelines in a single process — the CLIP and LM
  models are loaded once.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import evaluate

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.eval_metrics import (
    get_rouge_scores,
    get_multi_ref_rouge_scores,
    normalize_multiref_for_sacrebleu,
    pick_oracle_from_k,
)
from src.inversion_utils import seeded_dataloader_kwargs, set_seed
from src.image_inversion.dataset import ImageTextDataset, collate_fn
from src.image_inversion.aligned_eval import _build_clip_full_path
from src.image_inversion.decoding import (
    CLIPTextCosineScorer,
    CombinedScorer,
    LMSequenceScorer,
    adversarial_beam_search,
    make_causal_next_token_fn,
    nbest_rerank,
)
from src.image_inversion.decoding.rerank import broadcast_context


def parse_args():
    p = argparse.ArgumentParser(description="Zero-shot CLIP-grounded inversion baseline.")
    p.add_argument("--clip_model", type=str, default="openai/clip-vit-large-patch14")
    p.add_argument("--lm_model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                   help="Frozen causal LM used to propose candidates.")
    p.add_argument("--prompt", type=str,
                   default="Describe this image in one short caption:",
                   help="Prompt fed to the LM (text-only — image is not seen by the LM).")
    p.add_argument("--dataset", type=str, default="data/coco2014captions")
    p.add_argument("--val_token_path", type=str, default=None)
    p.add_argument("--val_image_dir", type=str, default=None)
    p.add_argument("--text_type", type=str, default="caption",
                   choices=["caption", "tokens", "relations"])
    p.add_argument("--num_val_samples", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--output_dir", type=str, default="outputs/eval_zeroshot")

    # Single pipeline (backwards-compat).
    p.add_argument("--decoding_pipeline", choices=["clip_rerank", "ad_beam", "llm_refine"],
                   default=None,
                   help="Single decoding pipeline (backwards-compat).")
    # Batch mode: multiple pipelines.
    p.add_argument("--decoding_pipelines", nargs="+",
                   choices=["clip_rerank", "ad_beam", "llm_refine"],
                   default=None,
                   help="One or more decoding pipelines to sweep. Overrides --decoding_pipeline.")
    p.add_argument("--num_beams", type=int, default=8)
    p.add_argument("--rerank_num_candidates", type=int, default=8)
    p.add_argument("--clip_weight", type=float, default=1.0)
    p.add_argument("--lm_weight", type=float, default=0.05)
    p.add_argument("--ad_beam_top_k", type=int, default=10)
    p.add_argument("--ad_beam_top_p", type=float, default=1.0)
    p.add_argument("--repetition_penalty", type=float, default=1.2)
    # LLM actor-critic refinement on top of the seed pool. Reuses the same
    # LM that produced the seeds (no extra checkpoint needed).
    p.add_argument("--llm_refine_iterations", type=int, default=3)
    p.add_argument("--llm_refine_n_proposals", type=int, default=8)
    p.add_argument("--llm_refine_n_alternates", type=int, default=3)
    p.add_argument("--llm_refine_temperature", type=float, default=0.7)
    p.add_argument("--llm_refine_max_new_tokens", type=int, default=64)

    # Cache-driven X-side. When set, val image embeddings come from the
    # cache instead of HF CLIP image encoder. --clip_model still loads the
    # text tower used to score candidate captions; for the cosine to be
    # meaningful the text tower must live in the same joint space as the
    # cached V (i.e., for HF victims pass --clip_model = victim's HF name;
    # for API victims a matching text tower would need its own cache).
    p.add_argument("--new_embeds_dir", type=str, default=None,
                   help="Cache root containing val/val.npy + val/val_image_ids.json "
                        "(e.g. data/coco2014captions/embeds/victim_embeddings/clip).")
    p.add_argument("--canonical_ids_dir", type=str, default=None,
                   help="Directory holding {split}_image_ids.json. Default: --dataset.")

    # Skip existing results (handy for resumable sweeps).
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip pipeline cells whose output dir already has metrics.")

    # Multi-reference / oracle-of-K evaluation.
    p.add_argument("--multi_reference_eval", action="store_true",
                   help="Score predictions against ALL reference captions per image.")
    p.add_argument("--num_return_sequences", type=int, default=1,
                   help="If >1, generate K beam candidates per image and report "
                        "an oracle metric (best per example by multi-ref ROUGE-L).")

    args = p.parse_args()
    if args.val_token_path is None:
        args.val_token_path = f"{args.dataset}/val_dict.json"
    if args.val_image_dir is None:
        args.val_image_dir = f"{args.dataset}/images"
    return args


def resolve_pipelines(args):
    """Return a list of pipeline names from CLI args."""
    if args.decoding_pipelines:
        return args.decoding_pipelines
    return [args.decoding_pipeline or "clip_rerank"]


def print_prediction_showcase(
    preds, refs, title, num_examples=5,
    references_list=None, topk_preds=None, oracle_indices=None,
):
    """Same shape as eval_aligned.print_prediction_showcase — see that for docs."""
    n = min(num_examples, len(preds))
    print(f"\n{'='*60}")
    print(f"  {title} ({n} examples)")
    print(f"{'='*60}")
    for idx in range(n):
        pred = preds[idx]
        print(f"  [{idx + 1}] prediction : {pred!r}")
        if references_list is not None and idx < len(references_list):
            for j, r in enumerate(references_list[idx], start=1):
                marker = "  *" if r == refs[idx] else "   "
                print(f"     {marker} ref {j}    : {r!r}")
        else:
            print(f"        reference  : {refs[idx]!r}")
        if topk_preds is not None and idx < len(topk_preds):
            chosen = oracle_indices[idx] if oracle_indices is not None and idx < len(oracle_indices) else -1
            for k, c in enumerate(topk_preds[idx], start=0):
                marker = "<-- oracle pick" if k == chosen else ""
                print(f"        cand[{k}]    : {c!r} {marker}")
    print(f"{'='*60}\n")


@torch.no_grad()
def encode_image_clip(clip, pixel_values):
    vis = clip["clip_vit"](pixel_values=pixel_values)
    feats = clip["visual_projection"](vis.pooler_output)
    return torch.nn.functional.normalize(feats, p=2, dim=1)


@torch.no_grad()
def hf_generate_candidates(
    lm, tokenizer, prompt: str, batch_size: int,
    num_beams: int, num_return_sequences: int, max_new_tokens: int,
    repetition_penalty: float,
):
    enc = tokenizer([prompt] * batch_size, return_tensors="pt", padding=True).to(lm.device)
    out = lm.generate(
        **enc,
        do_sample=False,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
        max_new_tokens=max_new_tokens,
        return_dict_in_generate=True,
        output_scores=True,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    # Strip the prompt prefix from each generated sequence.
    prompt_len = enc["input_ids"].size(1)
    gen_only = out.sequences[:, prompt_len:]
    return gen_only, out.sequences_scores


def build_clip_scorer(clip, device, clip_weight, lm_weight):
    scorers = [CLIPTextCosineScorer(
        clip_text_encoder=clip["clip_text_encoder"],
        clip_tokenizer=clip["clip_tokenizer"],
        text_projection=clip["text_projection"],
        device=device,
    )]
    weights = [clip_weight]
    bounds = [(-1.0, 1.0)]
    if lm_weight != 0.0:
        scorers.append(LMSequenceScorer())
        weights.append(lm_weight)
        bounds.append(None)
    return CombinedScorer(scorers, weights=weights, bounds=bounds)


def _zs_clip_score_texts(clip, device, texts, image_emb_one):
    """Score a list of strings against a single image embedding (D_clip,)."""
    if not texts:
        return torch.zeros(0, device=device)
    enc = clip["clip_tokenizer"](
        texts, padding=True, truncation=True, return_tensors="pt"
    ).to(device)
    text_out = clip["clip_text_encoder"](**enc)
    text_emb = clip["text_projection"](text_out.pooler_output)
    text_emb = torch.nn.functional.normalize(text_emb, p=2, dim=-1)
    if image_emb_one.dim() == 1:
        image_emb_one = image_emb_one.unsqueeze(0)
    return (text_emb @ image_emb_one.T).squeeze(-1)


def run_llm_refine(
    *, lm, lm_tok, clip, device, prompt, batch_size,
    num_beams, num_candidates, max_new_tokens, repetition_penalty,
    clip_image_emb, clip_weight, lm_weight,
    n_iter, n_proposals, n_alternates, temperature, llm_max_new_tokens,
) -> List[str]:
    """
    A0 + actor-critic refinement: seed pool from beam, then a frozen LM
    iteratively proposes variations of the running best caption while CLIP
    scores them.
    """
    from src.image_inversion.decoding.refinement import llm_refine_generate

    K = max(1, min(num_candidates, num_beams))
    sequences, _ = hf_generate_candidates(
        lm=lm, tokenizer=lm_tok, prompt=prompt, batch_size=batch_size,
        num_beams=num_beams, num_return_sequences=K,
        max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
    )
    seqs = sequences.view(batch_size, K, -1)
    seed_captions = [
        [lm_tok.decode(seqs[b, k], skip_special_tokens=True).strip() for k in range(K)]
        for b in range(batch_size)
    ]
    seed_scores = torch.zeros(batch_size, K, device=device)
    for b in range(batch_size):
        seed_scores[b] = _zs_clip_score_texts(clip, device, seed_captions[b], clip_image_emb[b])

    def clip_score_fn(texts, image_emb_one):
        return _zs_clip_score_texts(clip, device, texts, image_emb_one)

    return llm_refine_generate(
        seed_captions=seed_captions, seed_scores=seed_scores,
        lm=lm, lm_tokenizer=lm_tok,
        clip_image_emb=clip_image_emb,
        clip_score_fn=clip_score_fn,
        n_iter=n_iter, n_proposals=n_proposals,
        n_alternates=n_alternates, temperature=temperature,
        max_new_tokens=llm_max_new_tokens,
    )


def run_clip_rerank(
    *, lm, lm_tok, clip, device, prompt, batch_size,
    num_beams, num_candidates, max_new_tokens, repetition_penalty,
    clip_image_emb, clip_weight, lm_weight,
) -> List[str]:
    K = max(1, min(num_candidates, num_beams))
    sequences, lm_seq_scores = hf_generate_candidates(
        lm=lm, tokenizer=lm_tok, prompt=prompt, batch_size=batch_size,
        num_beams=num_beams, num_return_sequences=K,
        max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
    )
    scorer = build_clip_scorer(clip, device, clip_weight, lm_weight)
    ctx = broadcast_context({"target_clip_image": clip_image_emb}, num_candidates=K)
    ctx["lm_sequence_scores"] = lm_seq_scores.to(device).float()
    chosen = nbest_rerank(
        sequences=sequences,
        batch_size=batch_size,
        num_candidates=K,
        tokenizer=lm_tok,
        combined_scorer=scorer,
        context=ctx,
    )
    return [lm_tok.decode(s, skip_special_tokens=True).strip() for s in chosen]


def run_ad_beam(
    *, lm, lm_tok, clip, device, prompt, batch_size,
    num_beams, max_new_tokens, top_k, top_p, repetition_penalty,
    clip_image_emb, clip_weight, lm_weight,
) -> List[str]:
    scorer = build_clip_scorer(clip, device, clip_weight, lm_weight)
    prompt_ids_one = lm_tok(prompt, add_special_tokens=False).input_ids
    outs = []
    for i in range(batch_size):
        ntf = make_causal_next_token_fn(
            causal_lm=lm,
            tokenizer=lm_tok,
            prompt_token_ids=[prompt_ids_one],  # one prompt; broadcast inside ntf when needed
            top_k=top_k, top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        # `make_causal_next_token_fn` indexes prompt_token_ids[i]; we feed
        # one prompt and rely on len(prefixes) varying. Its current impl
        # expects prompt_token_ids[i] for each beam i, so wrap to broadcast.
        def ntf_broadcast(prefixes, _ntf=ntf, _p=prompt_ids_one):
            # Each call replicates the same prompt to every live beam.
            wrapped = make_causal_next_token_fn(
                causal_lm=lm,
                tokenizer=lm_tok,
                prompt_token_ids=[_p] * len(prefixes),
                top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            return wrapped(prefixes)

        beams = adversarial_beam_search(
            next_token_fn=ntf_broadcast,
            scorer=scorer,
            tokenizer=lm_tok,
            per_batch_context={"target_clip_image": clip_image_emb[i:i + 1]},
            batch_size=1,
            beam_width=num_beams,
            max_steps=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=lm_tok.eos_token_id,
        )
        outs.append(lm_tok.decode(beams[0].token_ids, skip_special_tokens=True).strip())
    return outs


def cell_has_results(out_dir, suffix=None):
    """Check if evaluation result files already exist in *out_dir*."""
    if not os.path.isdir(out_dir):
        return False
    if suffix is not None:
        result_files = (
            f"metrics_{suffix}.json",
            f"predictions_{suffix}.json",
        )
        return any(os.path.exists(os.path.join(out_dir, fn)) for fn in result_files)
    for fn in os.listdir(out_dir):
        is_result = (
            fn.startswith("metrics_") or fn.startswith("predictions_")
        ) and fn.endswith(".json")
        if is_result:
            return True
    return False


def evaluate_pipeline(
    *, args, pipeline, clip, lm, lm_tok, loader, device, bleu_metric, processor,
    image_emb_cache=None,
):
    """Run a single pipeline evaluation. Returns (metrics, preds, refs, extra).

    `image_emb_cache`, if provided, is a dict mapping str(image_id) → 1-D
    numpy/tensor V. When set, we look up V from cache instead of running
    CLIP-encode on pixels. The processor is still used for clip_rerank-style
    pipelines that may need pixel features elsewhere.
    """
    all_preds, all_refs = [], []
    all_references_list = []
    all_topk_preds = []
    multi_ref = bool(getattr(args, "multi_reference_eval", False))
    K = max(1, int(getattr(args, "num_return_sequences", 1) or 1))

    for batch in tqdm(loader, desc=f"Eval ({pipeline})"):
        if image_emb_cache is not None:
            # Cache hit: assemble (B, D) tensor by image_id lookup.
            ids = [str(x) for x in batch["image_ids"]]
            missing = [i for i in ids if i not in image_emb_cache]
            if missing:
                raise KeyError(
                    f"{len(missing)} image_ids missing from V cache "
                    f"(first 3 = {missing[:3]})"
                )
            rows = torch.stack(
                [image_emb_cache[i] for i in ids], dim=0
            ).to(device).float()
            clip_image_emb = F.normalize(rows, p=2, dim=-1)
            # Pixel values are still needed by some pipelines that re-encode
            # for ad_beam scoring (which uses CLIP image features at step
            # level). Encode once if any pipeline path needs pixel CLIP feats;
            # otherwise pass dummy tensor.
            pixel_values = torch.zeros(
                (len(ids), 3, 1, 1), device=device,
            )
        else:
            pixel_values = processor(images=batch["images"],
                                     return_tensors="pt").pixel_values.to(device)
            clip_image_emb = encode_image_clip(clip, pixel_values)

        if pipeline == "clip_rerank":
            preds = run_clip_rerank(
                lm=lm, lm_tok=lm_tok, clip=clip, device=device,
                prompt=args.prompt, batch_size=pixel_values.size(0),
                num_beams=args.num_beams, num_candidates=args.rerank_num_candidates,
                max_new_tokens=args.max_new_tokens,
                repetition_penalty=args.repetition_penalty,
                clip_image_emb=clip_image_emb,
                clip_weight=args.clip_weight, lm_weight=args.lm_weight,
            )
        elif pipeline == "llm_refine":
            preds = run_llm_refine(
                lm=lm, lm_tok=lm_tok, clip=clip, device=device,
                prompt=args.prompt, batch_size=pixel_values.size(0),
                num_beams=args.num_beams, num_candidates=args.rerank_num_candidates,
                max_new_tokens=args.max_new_tokens,
                repetition_penalty=args.repetition_penalty,
                clip_image_emb=clip_image_emb,
                clip_weight=args.clip_weight, lm_weight=args.lm_weight,
                n_iter=args.llm_refine_iterations,
                n_proposals=args.llm_refine_n_proposals,
                n_alternates=args.llm_refine_n_alternates,
                temperature=args.llm_refine_temperature,
                llm_max_new_tokens=args.llm_refine_max_new_tokens,
            )
        else:
            preds = run_ad_beam(
                lm=lm, lm_tok=lm_tok, clip=clip, device=device,
                prompt=args.prompt, batch_size=pixel_values.size(0),
                num_beams=args.num_beams, max_new_tokens=args.max_new_tokens,
                top_k=args.ad_beam_top_k, top_p=args.ad_beam_top_p,
                repetition_penalty=args.repetition_penalty,
                clip_image_emb=clip_image_emb,
                clip_weight=args.clip_weight, lm_weight=args.lm_weight,
            )
        all_preds += preds
        all_refs += batch["texts"]
        if multi_ref and "references" in batch:
            all_references_list += batch["references"]

        # Oracle-of-K: a separate K-beam decode (HF default beam from the LM).
        if K > 1 and multi_ref:
            sequences, _ = hf_generate_candidates(
                lm=lm, tokenizer=lm_tok, prompt=args.prompt,
                batch_size=pixel_values.size(0),
                num_beams=max(args.num_beams, K), num_return_sequences=K,
                max_new_tokens=args.max_new_tokens,
                repetition_penalty=args.repetition_penalty,
            )
            B_ = pixel_values.size(0)
            seqs = sequences.view(B_, K, -1)
            for i in range(B_):
                cands = lm_tok.batch_decode(seqs[i], skip_special_tokens=True)
                all_topk_preds.append([c.strip() for c in cands])

    bleu = bleu_metric.compute(predictions=all_preds, references=all_refs)
    rouge = get_rouge_scores(all_preds, all_refs)
    metrics = {
        "approach": 0,
        "decoding_pipeline": pipeline,
        "n_examples": len(all_preds),
        "bleu": round(bleu["score"], 2),
        "rougeL": round(float(np.mean(rouge["rougeL_f"])), 4),
        "rouge1": round(float(np.mean(rouge["rouge1_f"])), 4),
        "rouge2": round(float(np.mean(rouge["rouge2_f"])), 4),
        "clip_model": args.clip_model,
        "lm_model": args.lm_model,
        "prompt": args.prompt,
        "llm_refine_iterations": args.llm_refine_iterations,
        "llm_refine_n_proposals": args.llm_refine_n_proposals,
        "llm_refine_n_alternates": args.llm_refine_n_alternates,
        "llm_refine_temperature": args.llm_refine_temperature,
        "llm_refine_max_new_tokens": args.llm_refine_max_new_tokens,
    }

    # Multi-reference + oracle metrics.
    if multi_ref and all_references_list:
        sacrebleu_refs = normalize_multiref_for_sacrebleu(all_references_list)
        bleu_mr = bleu_metric.compute(predictions=all_preds, references=sacrebleu_refs)
        rouge_mr = get_multi_ref_rouge_scores(all_preds, all_references_list)
        metrics.update({
            "bleu_multiref": round(bleu_mr["score"], 2),
            "rougeL_multiref": round(float(np.mean(rouge_mr["rougeL_f"])), 4),
            "rouge1_multiref": round(float(np.mean(rouge_mr["rouge1_f"])), 4),
            "rouge2_multiref": round(float(np.mean(rouge_mr["rouge2_f"])), 4),
        })
        if K > 1 and len(all_topk_preds) == len(all_references_list):
            best_preds, oracle_indices = pick_oracle_from_k(
                all_topk_preds, all_references_list,
            )
            bleu_oracle = bleu_metric.compute(predictions=best_preds, references=sacrebleu_refs)
            rouge_oracle = get_multi_ref_rouge_scores(best_preds, all_references_list)
            metrics.update({
                "oracle_K": K,
                "bleu_oracle": round(bleu_oracle["score"], 2),
                "rougeL_oracle": round(float(np.mean(rouge_oracle["rougeL_f"])), 4),
                "rouge1_oracle": round(float(np.mean(rouge_oracle["rouge1_f"])), 4),
                "rouge2_oracle": round(float(np.mean(rouge_oracle["rouge2_f"])), 4),
            })
        else:
            oracle_indices = None
    else:
        oracle_indices = None

    extra = {
        "all_topk_preds": all_topk_preds if K > 1 else None,
        "all_references_list": all_references_list if multi_ref else None,
        "oracle_indices": oracle_indices,
    }
    return metrics, all_preds, all_refs, extra


def main():
    args = parse_args()
    set_seed(42)

    pipelines = resolve_pipelines(args)
    multi_pipeline = len(pipelines) > 1

    print(f"=== Approach 0 (zero-shot): {len(pipelines)} pipeline(s) ===")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Load models ONCE ------------------------------------------------
    clip = _build_clip_full_path(args.clip_model, device)
    processor = clip["clip_vit_processor"]

    lm_tok = AutoTokenizer.from_pretrained(args.lm_model)
    if lm_tok.pad_token_id is None:
        lm_tok.pad_token = lm_tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(
        args.lm_model, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device).eval()
    for p_ in lm.parameters():
        p_.requires_grad = False

    # ---- Build dataset + loader ONCE -------------------------------------
    val_ds = ImageTextDataset(
        token_data_path=args.val_token_path,
        image_dir=args.val_image_dir,
        text_type=args.text_type,
        split="val",
        captions_per_image=1,                             # eval is 1:1
        return_all_references=bool(args.multi_reference_eval),
    )
    if args.num_val_samples is not None:
        val_ds.image_ids = val_ds.image_ids[: args.num_val_samples]
        val_ds.items = [it for it in val_ds.items if it[0] in set(val_ds.image_ids)]
    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, collate_fn=collate_fn,
                        **seeded_dataloader_kwargs(42))

    bleu_metric = evaluate.load("sacrebleu")

    # ---- Optional cache for V (X-side) ----------------------------------
    image_emb_cache = None
    if args.new_embeds_dir:
        canon_dir = args.canonical_ids_dir or args.dataset
        canon_ids_path = os.path.join(canon_dir, "val_image_ids.json")
        npy_path = os.path.join(args.new_embeds_dir, "val", "val.npy")
        ids_path = os.path.join(args.new_embeds_dir, "val", "val_image_ids.json")
        for p in (canon_ids_path, npy_path, ids_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"missing for cache mode: {p}")
        canon = [str(x) for x in json.load(open(canon_ids_path))]
        cache_ids = [str(x) for x in json.load(open(ids_path))]
        cache_arr = np.load(npy_path).astype(np.float32)
        norms = np.linalg.norm(cache_arr, axis=-1, keepdims=True)
        cache_arr = cache_arr / np.maximum(norms, 1e-8)
        id_to_row = {cid: i for i, cid in enumerate(cache_ids)}
        # Build a dict only over the canonical val IDs we care about; lookup
        # is then O(1) per image during eval.
        image_emb_cache = {}
        for cid in canon:
            if cid not in id_to_row:
                raise KeyError(f"canonical id {cid} not in cache at {ids_path}")
            image_emb_cache[cid] = torch.from_numpy(cache_arr[id_to_row[cid]])
        print(f"[A0 cache] loaded {len(image_emb_cache)} val embeddings, dim="
              f"{cache_arr.shape[1]} from {args.new_embeds_dir}", flush=True)

    # ---- Sweep over pipelines -------------------------------------------
    completed = 0
    skipped = 0
    for pipeline in pipelines:
        if multi_pipeline:
            out_dir = os.path.join(args.output_dir, f"pipeline-{pipeline}")
        else:
            out_dir = args.output_dir

        suffix = f"approach0_{pipeline}"
        if args.skip_existing and cell_has_results(out_dir, suffix=suffix):
            print(f"---- SKIP {pipeline}: results exist in {out_dir} ----")
            skipped += 1
            continue

        os.makedirs(out_dir, exist_ok=True)
        print(f"\n---- Evaluating pipeline: {pipeline} ----")

        metrics, all_preds, all_refs, extra = evaluate_pipeline(
            args=args, pipeline=pipeline,
            clip=clip, lm=lm, lm_tok=lm_tok,
            loader=loader, device=device,
            bleu_metric=bleu_metric, processor=processor,
            image_emb_cache=image_emb_cache,
        )
        print(metrics)
        print_prediction_showcase(
            all_preds, all_refs,
            title=f"Zero-shot evaluation ({pipeline})",
            references_list=extra.get("all_references_list"),
            topk_preds=extra.get("all_topk_preds"),
            oracle_indices=extra.get("oracle_indices"),
        )

        with open(os.path.join(out_dir, f"metrics_{suffix}.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        preds_records = []
        for i, (p, r) in enumerate(zip(all_preds, all_refs)):
            rec = {"pred": p, "ref": r}
            if extra.get("all_references_list"):
                rec["references"] = extra["all_references_list"][i]
            if extra.get("all_topk_preds"):
                rec["topk"] = extra["all_topk_preds"][i]
            preds_records.append(rec)
        with open(os.path.join(out_dir, f"predictions_{suffix}.json"), "w") as f:
            json.dump(preds_records, f, indent=2)

        completed += 1

    print(f"\n=== Done: {completed} pipeline(s) evaluated, {skipped} skipped ===")


if __name__ == "__main__":
    main()
