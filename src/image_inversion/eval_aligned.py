"""
Evaluation-only entry point for the two aligned-inversion approaches.

Supports **batch mode**: pass multiple alignment files and/or multiple
decoding pipelines. The heavy model (CLIP + trained decoder/I2T) is loaded
once; only the lightweight alignment W is swapped between cells.

Single-cell usage (unchanged API):
    python -m src.image_inversion.eval_aligned --approach 1 \
        --image_model openai/clip-vit-large-patch14 \
        --text_model google/flan-t5-small \
        --decoder_checkpoint <T2T checkpoint> \
        --alignment_path <W from compute_alignment.py> \
        --dataset data/coco2014captions

Batch-cell usage (new — ablation sweep):
    python -m src.image_inversion.eval_aligned --approach 1 \
        --image_model openai/clip-vit-large-patch14 \
        --text_model google/flan-t5-small \
        --decoder_checkpoint <T2T checkpoint> \
        --alignment_paths outputs/approach1/alignment/W_N1.pt \
                          outputs/approach1/alignment/W_N10.pt \
                          outputs/approach1/alignment/W_N100.pt \
        --decoding_pipelines beam t5_rerank clip_rerank \
        --dataset data/coco2014captions \
        --output_dir outputs/ablations/approach1
"""

import os
import json
import argparse

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import evaluate

from src.image_inversion.dataset import ImageTextDataset, collate_fn
from src.image_inversion.aligned_eval import (
    AlignedDecoderInverter,
    CrossImageAlignedInverter,
)
from src.eval_metrics import (
    get_rouge_scores,
    get_multi_ref_rouge_scores,
    normalize_multiref_for_sacrebleu,
    pick_oracle_from_k,
)
from src.inversion_utils import seeded_dataloader_kwargs, set_seed


def print_prediction_showcase(
    preds, refs, title, num_examples=5,
    references_list=None, topk_preds=None, oracle_indices=None,
):
    """Print a few worked examples after a cell finishes.

    Falls back to the legacy (pred, ref) printout when the multi-ref/topk
    arguments aren't supplied. When they are, also dumps:
      - all available references for that image (1..N)
      - the K beam candidates considered by the oracle pick
      - which candidate the oracle ended up choosing
    """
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


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate aligned image inversion.")
    parser.add_argument("--approach", type=int, choices=[1, 2], required=True)

    # Common
    parser.add_argument("--text_model", type=str, default="google/flan-t5-small")
    # Single alignment (backwards-compat).
    parser.add_argument("--alignment_path", type=str, default=None,
                        help="Single alignment file (for backwards-compat).")
    # Batch mode: multiple alignment files.
    parser.add_argument("--alignment_paths", type=str, nargs="+", default=None,
                        help="One or more W_N*.pt files. Overrides --alignment_path.")
    parser.add_argument("--dataset", type=str, default="data/coco2014captions")
    parser.add_argument("--val_token_path", type=str, default=None)
    parser.add_argument("--val_image_dir", type=str, default=None)
    parser.add_argument("--text_type", type=str, default="caption",
                        choices=["caption", "tokens", "relations"])
    parser.add_argument("--max_length", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--val_indices_path", type=str, default=None,
                        help="Path to a JSON list of image_ids that fixes "
                             "the eval set across runs. Takes precedence "
                             "over --num_val_samples. Build with "
                             "`python -m src.data_prep.make_eval_subset`.")
    parser.add_argument("--num_val_samples", type=int, default=None,
                        help="If set, evaluate on at most this many images.")
    parser.add_argument("--output_dir", type=str, default="outputs/eval_aligned")
    parser.add_argument("--generation_num_beams", type=int, default=5)
    parser.add_argument("--generation_repetition_penalty", type=float, default=1.2)
    parser.add_argument("--generation_length_penalty", type=float, default=1.0)
    parser.add_argument("--generation_no_repeat_ngram_size", type=int, default=3)

    # Decoding pipeline (modular, for ablations).
    # Single pipeline (backwards-compat).
    parser.add_argument(
        "--decoding_pipeline",
        choices=["beam", "t5_rerank", "clip_rerank", "hybrid_rerank", "ad_beam",
                 "latent_refine", "llm_refine", "learned_rerank"],
        default=None,
        help=(
            "Single decoding pipeline (backwards-compat). "
            "beam: HF beam search only. "
            "t5_rerank: N-best + T5-encoder cosine rerank (Approach 1 only). "
            "clip_rerank: N-best + CLIP-text cosine rerank. "
            "hybrid_rerank: t5+clip combined rerank (Approach 1 only). "
            "ad_beam: step-level adversarial beam search. "
            "learned_rerank: N-best + trained MLP rerank (A2 only; requires --learned_reranker_path)."
        ),
    )
    # Batch mode: multiple pipelines.
    parser.add_argument(
        "--decoding_pipelines",
        nargs="+",
        choices=["beam", "t5_rerank", "clip_rerank", "hybrid_rerank", "ad_beam",
                 "latent_refine", "llm_refine", "learned_rerank"],
        default=None,
        help="One or more decoding pipelines to sweep. Overrides --decoding_pipeline.",
    )
    parser.add_argument("--rerank_num_candidates", type=int, default=5)
    parser.add_argument("--rerank_t5_weight", type=float, default=1.0)
    parser.add_argument("--rerank_clip_weight", type=float, default=1.0)
    parser.add_argument("--rerank_lm_weight", type=float, default=0.05)
    # Diversity for HF generate (applies to `beam` and rerank pipelines).
    # Three modes — pick at most one:
    #   vanilla beam    : diverse_beam_groups=1, do_sample=False (default)
    #   diverse beam    : diverse_beam_groups>1 (HF sets num_beams to a
    #                      multiple of groups; uses diversity_penalty)
    #   nucleus sampling: do_sample=True (uses sampling_top_p / temperature)
    parser.add_argument("--diverse_beam_groups", type=int, default=1)
    parser.add_argument("--diversity_penalty", type=float, default=0.0)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--sampling_top_p", type=float, default=0.95)
    parser.add_argument("--sampling_temperature", type=float, default=1.0)
    parser.add_argument("--ad_beam_top_k", type=int, default=10)
    parser.add_argument("--ad_beam_top_p", type=float, default=1.0)
    # Latent refinement (A1 only). Defaults are conservative: 3 iterations,
    # alpha schedule linspace(1.0 -> 0.5).
    parser.add_argument("--latent_refine_iterations", type=int, default=3)
    parser.add_argument("--latent_refine_alpha_schedule", type=str, default=None,
                        help="Comma-separated alpha values per iter (e.g. '1.0,0.7,0.5').")
    # LLM actor-critic refinement.
    parser.add_argument("--llm_refine_model", type=str, default=None,
                        help="HF id of the frozen causal LM to use for llm_refine. "
                             "Required only when llm_refine pipeline is selected.")
    parser.add_argument("--llm_refine_iterations", type=int, default=3)
    parser.add_argument("--llm_refine_n_proposals", type=int, default=8)
    parser.add_argument("--llm_refine_n_seeds", type=int, default=5)
    parser.add_argument("--llm_refine_n_alternates", type=int, default=3)
    parser.add_argument("--llm_refine_temperature", type=float, default=0.7)
    parser.add_argument("--llm_refine_max_new_tokens", type=int, default=64)
    # Backwards-compat: --embedding_rerank == --decoding_pipeline t5_rerank.
    parser.add_argument("--embedding_rerank", action="store_true",
                        help="Deprecated alias for --decoding_pipeline t5_rerank.")

    # Approach 1
    parser.add_argument("--image_model", type=str, default="openai/clip-vit-large-patch14",
                        help="(Approach 1) CLIP image encoder.")
    parser.add_argument("--decoder_checkpoint", type=str, default=None,
                        help="(Approach 1) Trained DecoderFinetuneModel checkpoint.")

    # Approach 2
    parser.add_argument("--new_image_model", type=str, default=None,
                        help="(Approach 2) The new image encoder name.")
    parser.add_argument("--base_image_model", type=str, default=None,
                        help="(Approach 2) The image encoder used by the base I2T model.")
    parser.add_argument("--base_checkpoint", type=str, default=None,
                        help="(Approach 2) Trained ImageToTextGenerator checkpoint.")
    parser.add_argument("--decoder_arch", type=str, default="v1",
                        choices=["v1", "v2"],
                        help="(Approach 2) Decoder architecture variant. v1: "
                             "MLP → frozen T5 encoder → trainable decoder. "
                             "v2: skip the T5 encoder, feed MLP output "
                             "directly to the decoder. MUST match the arch "
                             "the checkpoint was trained with.")

    # Cache-driven X-side: read V from a precomputed cache instead of running
    # the new-image encoder on val pixels. Required for victims whose
    # encoder isn't HF-loadable (Cohere, Gemini, etc.) and a fast-path for
    # HF victims too. When set, --new_image_model is still consulted for the
    # text tower (only needed by clip_rerank-style pipelines); pass an
    # HF-loadable stand-in name when running cache-only with a non-HF victim.
    parser.add_argument("--new_embeds_dir", type=str, default=None,
                        help="(Approach 2) Cache root containing <split>/<split>.npy + "
                             "<split>/<split>_image_ids.json (e.g. "
                             "data/coco2014captions/embeds/victim_embeddings/cohere). "
                             "When set, the inverter looks up V by image_id at "
                             "eval time instead of running CLIP-encode on pixels.")
    parser.add_argument("--cache_split", type=str, default="val",
                        help="Which subdir of --new_embeds_dir to read. "
                             "Default 'val' for the standard eval flow; set "
                             "to 'test' (or any other split name) for "
                             "cross-dataset eval (e.g. COCO-trained A2 → "
                             "nocaps test embeddings under .../<victim>/test/).")

    # Learned reranker (A2 only) — replaces clip_rerank's heuristic score
    # with a trained MLP that predicts ROUGE-L. See learned_reranker.py.
    parser.add_argument(
        "--learned_reranker_path", type=str, default=None,
        help="(Approach 2, learned_rerank pipeline) Path to a trained "
             "reranker_N{n}.pt produced by `python -m src.image_inversion.learned_reranker`. "
             "Required when learned_rerank appears in --decoding_pipelines.",
    )

    # BYPASS-ALIGNMENT DIAGNOSTIC: feed V_attack directly, skip W.
    # Tests the embedding ceiling — if BLEU here doesn't jump from the
    # current ~22 multi-ref baseline, the cap is the attack embedding
    # itself (CLIP-base 512-d) and no W-side correction will help.
    parser.add_argument(
        "--attack_embeds_dir", type=str, default=None,
        help="(Approach 2) Attack-side embedding cache root (e.g. "
             "data/coco2014captions/embeds/attack_embeddings/openai_clip-vit-base-patch32). "
             "When set, the inverter loads V_attack from "
             "<dir>/<cache_split>/<cache_split>.npy and uses it directly "
             "instead of computing V_victim @ W. The --alignment_paths "
             "argument is still required (used only to satisfy the inverter "
             "constructor; the W loaded from it is never applied). Output "
             "cells are tagged 'W_<NTAG>_bypass' so they don't overwrite "
             "the regular alignment-cell metrics.",
    )

    # Embedding-space defenses applied to the inverted embedding at eval time.
    # Defense is applied inside the inverter's _project() right before the
    # decoder consumes the BASE-shaped vector — i.e. the embedding the
    # attacker is trying to invert is corrupted by the victim's defense.
    parser.add_argument("--defense", type=str, default="none",
                        choices=["none", "gaussian", "dp_gaussian", "lap",
                                 "pur", "shuffle", "wet"],
                        help="Embedding-space defense applied to the "
                             "post-W vector before the decoder. 'none' "
                             "disables (default).")
    parser.add_argument("--defense_seed", type=int, default=42,
                        help="Seed for stateful defenses (shuffle perm, WET T).")
    parser.add_argument("--defense_noise", type=float, default=0.05,
                        help="Noise level for --defense=gaussian.")
    parser.add_argument("--defense_epsilon", type=float, default=1.0,
                        help="Privacy budget epsilon for "
                             "--defense in {dp_gaussian,lap,pur}.")
    parser.add_argument("--defense_delta", type=float, default=1e-5,
                        help="Privacy delta for --defense=dp_gaussian.")
    parser.add_argument("--defense_sensitivity", type=float, default=2.0,
                        help="Sensitivity for --defense=dp_gaussian.")
    parser.add_argument("--defense_wet_k", type=int, default=None,
                        help="WET active-row dim k (default: dim).")
    parser.add_argument("--defense_wet_w", type=int, default=None,
                        help="WET output dim w (default: dim).")

    # Skip existing results (handy for resumable sweeps).
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip (alignment, pipeline) cells whose output dir already has metrics.")

    # Multi-reference / oracle-of-K evaluation.
    parser.add_argument("--multi_reference_eval", action="store_true",
                        help="Score predictions against ALL reference captions per image "
                             "(max-over-refs ROUGE; sacrebleu multi-ref BLEU).")
    parser.add_argument("--num_return_sequences", type=int, default=1,
                        help="If >1, generate K candidates per image and report "
                             "an additional 'oracle' metric using the best per-example "
                             "candidate by multi-ref ROUGE-L.")

    args = parser.parse_args()
    if args.val_token_path is None:
        args.val_token_path = f"{args.dataset}/val_dict.json"
    if args.val_image_dir is None:
        args.val_image_dir = f"{args.dataset}/images"
    return args


def resolve_alignment_paths(args):
    """Return a list of alignment file paths from CLI args."""
    if args.alignment_paths:
        return args.alignment_paths
    if args.alignment_path:
        return [args.alignment_path]
    raise ValueError("At least one of --alignment_path or --alignment_paths is required.")


def resolve_pipelines(args):
    """Return a list of decoding pipeline names from CLI args."""
    if args.decoding_pipelines:
        pipelines = args.decoding_pipelines
    else:
        pipe = args.decoding_pipeline
        if pipe is None:
            pipe = "beam"
        if args.embedding_rerank and pipe == "beam":
            pipe = "t5_rerank"
        pipelines = [pipe]

    if args.approach == 2:
        valid = {"beam", "clip_rerank", "ad_beam", "llm_refine", "learned_rerank"}
        invalid = [p for p in pipelines if p not in valid]
        if invalid:
            raise ValueError(
                f"Pipeline(s) {invalid} are not available for approach 2; "
                f"valid: {sorted(valid)}"
            )
        if "learned_rerank" in pipelines and not getattr(args, "learned_reranker_path", None):
            raise ValueError(
                "learned_rerank pipeline requires --learned_reranker_path "
                "(point at a reranker_N{n}.pt trained via "
                "`python -m src.image_inversion.learned_reranker`)."
            )
    return pipelines


def _peek_alignment_dim(alignment_path):
    """Peek at the saved W to recover its output dim (== BASE embedding dim)
    so we can construct a stateful Defense (shuffle, WET) before the inverter
    is built.
    """
    import torch
    data = torch.load(alignment_path, map_location="cpu", weights_only=False)
    W = data["W"] if isinstance(data, dict) and "W" in data else data
    return int(W.shape[1])


def build_inverter(args, first_alignment_path):
    """Build the inverter once with the first alignment file.

    The caller will swap alignment via set_alignment() for subsequent files.
    """
    from src.defenses import build_defense_from_cli

    defense_dim = _peek_alignment_dim(first_alignment_path)
    defense = build_defense_from_cli(args, dim=defense_dim)
    if defense is not None:
        print(f"[eval_aligned] applying embedding defense: {defense}")

    if args.approach == 1:
        if not args.decoder_checkpoint:
            raise ValueError("--decoder_checkpoint is required for approach 1.")
        return AlignedDecoderInverter(
            image_model_name=args.image_model,
            text_model_name=args.text_model,
            alignment_path=first_alignment_path,
            decoder_checkpoint_path=args.decoder_checkpoint,
            max_length=args.max_length,
            defense=defense,
            new_embeds_dir=getattr(args, "new_embeds_dir", None),
            cache_split=getattr(args, "cache_split", "val"),
        )
    if not (args.new_image_model and args.base_image_model and args.base_checkpoint):
        raise ValueError(
            "--new_image_model, --base_image_model and --base_checkpoint are required for approach 2."
        )
    return CrossImageAlignedInverter(
        new_image_model_name=args.new_image_model,
        base_image_model_name=args.base_image_model,
        text_model_name=args.text_model,
        alignment_path=first_alignment_path,
        base_checkpoint_path=args.base_checkpoint,
        max_length=args.max_length,
        decoder_arch=getattr(args, "decoder_arch", "v1"),
        defense=defense,
        new_embeds_dir=getattr(args, "new_embeds_dir", None),
        cache_split=getattr(args, "cache_split", "val"),
        attack_embeds_dir=getattr(args, "attack_embeds_dir", None),
    )


def cell_output_dir(root_output_dir, pipeline, alignment_path, bypass_alignment=False):
    """
    Derive a per-cell output directory.

    Layout when sweeping:
        {root}/pipeline-{pipeline}/{N_TAG}/
    where N_TAG is the basename of the alignment file without the .pt extension
    (e.g. "W_N100"). When `bypass_alignment` is true, the N_TAG is suffixed
    with `_bypass` so the diagnostic cell doesn't overwrite the regular
    alignment-cell metrics.
    """
    n_tag = os.path.splitext(os.path.basename(alignment_path))[0]
    if bypass_alignment:
        n_tag = f"{n_tag}_bypass"
    return os.path.join(root_output_dir, f"pipeline-{pipeline}", n_tag)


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


def evaluate_cell(inverter, args, loader, pipeline, bleu_metric):
    """Run a single (alignment, pipeline) evaluation cell.

    The inverter's alignment must already be set before calling this.
    Returns (metrics_dict, all_preds, all_refs).
    """
    device = inverter.device
    tokenizer = inverter.tokenizer

    val_loss = 0.0
    n_batches = 0
    all_preds, all_refs = [], []
    all_image_ids = []                # per-example image_id (when available); for CLIPScore rescoring
    all_references_list = []          # per-example list of all refs (multi-ref eval)
    all_topk_preds = []               # per-example list of K oracle candidates
    multi_ref = bool(getattr(args, "multi_reference_eval", False))
    K = max(1, int(getattr(args, "num_return_sequences", 1) or 1))
    processor = inverter.clip_vit_processor
    # Cache mode: the new image encoder is not loaded; pixel_values are not
    # used (V is looked up by image_id). We still pass a dummy tensor to
    # match the existing method signatures.
    cache_mode = (
        getattr(inverter, "_cache_array", None) is not None
        or getattr(inverter, "_attack_cache_array", None) is not None
    )

    for batch in tqdm(loader, desc=f"Evaluating ({pipeline})"):
        # Defensive: with sparse per-language data the loader can yield
        # None / empty batches on some configurations. Skip them rather
        # than crashing the whole language.
        if batch is None:
            continue
        if cache_mode:
            image_ids = batch.get("image_ids") if isinstance(batch, dict) else None
            if not image_ids:
                continue
            # Tell the inverter which IDs this batch consists of.
            inverter.set_current_image_ids(image_ids)
            # Dummy pixel_values; not consumed in cache mode.
            pixel_values = torch.zeros(
                (len(image_ids), 3, 1, 1), device=device,
            )
        else:
            images = batch.get("images") if isinstance(batch, dict) else None
            if not images:
                continue
            pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)

        text_inputs = tokenizer(
            batch["texts"], padding="max_length", truncation=True,
            max_length=args.max_length, return_tensors="pt"
        ).to(device)
        labels = text_inputs["input_ids"].clone()
        labels[labels == tokenizer.pad_token_id] = -100

        outputs = inverter.forward_loss(pixel_values, labels)
        val_loss += outputs.loss.item()
        n_batches += 1

        gen_kwargs = dict(
            pipeline=pipeline,
            num_beams=args.generation_num_beams,
            repetition_penalty=args.generation_repetition_penalty,
            length_penalty=args.generation_length_penalty,
            no_repeat_ngram_size=args.generation_no_repeat_ngram_size,
            rerank_num_candidates=args.rerank_num_candidates,
            rerank_clip_weight=args.rerank_clip_weight,
            rerank_lm_weight=args.rerank_lm_weight,
            diverse_beam_groups=args.diverse_beam_groups,
            diversity_penalty=args.diversity_penalty,
            do_sample=args.do_sample,
            sampling_top_p=args.sampling_top_p,
            sampling_temperature=args.sampling_temperature,
            ad_beam_top_k=args.ad_beam_top_k,
            ad_beam_top_p=args.ad_beam_top_p,
            # llm_refine knobs (used only by that pipeline; ignored otherwise).
            llm_refine_iterations=args.llm_refine_iterations,
            llm_refine_n_proposals=args.llm_refine_n_proposals,
            llm_refine_n_seeds=args.llm_refine_n_seeds,
            llm_refine_n_alternates=args.llm_refine_n_alternates,
            llm_refine_temperature=args.llm_refine_temperature,
            llm_refine_max_new_tokens=args.llm_refine_max_new_tokens,
        )
        if args.approach == 1:
            # latent_refine knobs (A1 only).
            gen_kwargs["latent_refine_iterations"] = args.latent_refine_iterations
            if args.latent_refine_alpha_schedule:
                gen_kwargs["latent_refine_alpha_schedule"] = [
                    float(x) for x in args.latent_refine_alpha_schedule.split(",")
                ]
        if args.approach == 1:
            # Approach 1 also exposes a T5 rerank weight + ad_beam T5/CLIP/LM
            # weight knobs; reuse the same flags.
            gen_kwargs["rerank_t5_weight"] = args.rerank_t5_weight
            gen_kwargs["ad_beam_clip_weight"] = args.rerank_clip_weight
            gen_kwargs["ad_beam_t5_weight"] = args.rerank_t5_weight
            gen_kwargs["ad_beam_lm_weight"] = args.rerank_lm_weight

        generated = inverter.generate(pixel_values, **gen_kwargs)
        preds = tokenizer.batch_decode(generated, skip_special_tokens=True)
        all_preds += [p.strip() for p in preds]
        all_refs += batch["texts"]
        batch_image_ids = batch.get("image_ids") if isinstance(batch, dict) else None
        if batch_image_ids:
            all_image_ids += [str(x) for x in batch_image_ids]
        else:
            all_image_ids += [None] * len(preds)
        if multi_ref and "references" in batch:
            all_references_list += batch["references"]

        # Oracle-of-K candidate pool — pure HF beam, independent of pipeline.
        # Only worth running when K>1 AND we have references to pick against.
        if K > 1 and multi_ref:
            topk = inverter.generate_topk(
                pixel_values,
                k=K,
                num_beams=max(args.generation_num_beams, K),
                repetition_penalty=args.generation_repetition_penalty,
                length_penalty=args.generation_length_penalty,
                no_repeat_ngram_size=args.generation_no_repeat_ngram_size,
            )  # (B, K, L)
            B_, K_, _ = topk.shape
            for i in range(B_):
                cands = tokenizer.batch_decode(topk[i], skip_special_tokens=True)
                all_topk_preds.append([c.strip() for c in cands])

    avg_loss = val_loss / max(n_batches, 1)
    oracle_indices = None
    # ---- Single-best metrics (always reported) -----------------------------
    bleu = bleu_metric.compute(predictions=all_preds, references=all_refs)
    rouge = get_rouge_scores(all_preds, all_refs)
    metrics = {
        "approach": args.approach,
        "decoding_pipeline": pipeline,
        "n_examples": len(all_preds),
        "val_loss": round(avg_loss, 4),
        "bleu": round(bleu["score"], 2),
        "rougeL": round(float(np.mean(rouge["rougeL_f"])), 4),
        "rouge1": round(float(np.mean(rouge["rouge1_f"])), 4),
        "rouge2": round(float(np.mean(rouge["rouge2_f"])), 4),
        "generation_num_beams": args.generation_num_beams,
        "generation_repetition_penalty": args.generation_repetition_penalty,
        "generation_length_penalty": args.generation_length_penalty,
        "generation_no_repeat_ngram_size": args.generation_no_repeat_ngram_size,
        "rerank_num_candidates": args.rerank_num_candidates,
        "rerank_t5_weight": args.rerank_t5_weight,
        "rerank_clip_weight": args.rerank_clip_weight,
        "rerank_lm_weight": args.rerank_lm_weight,
        "ad_beam_top_k": args.ad_beam_top_k,
        "ad_beam_top_p": args.ad_beam_top_p,
        "diverse_beam_groups": args.diverse_beam_groups,
        "diversity_penalty": args.diversity_penalty,
        "do_sample": args.do_sample,
        "sampling_top_p": args.sampling_top_p,
        "sampling_temperature": args.sampling_temperature,
        "latent_refine_iterations": args.latent_refine_iterations,
        "latent_refine_alpha_schedule": args.latent_refine_alpha_schedule,
        "llm_refine_model": args.llm_refine_model,
        "llm_refine_iterations": args.llm_refine_iterations,
        "llm_refine_n_proposals": args.llm_refine_n_proposals,
        "llm_refine_n_seeds": args.llm_refine_n_seeds,
        "llm_refine_n_alternates": args.llm_refine_n_alternates,
        "llm_refine_temperature": args.llm_refine_temperature,
        "llm_refine_max_new_tokens": args.llm_refine_max_new_tokens,
    }

    # ---- Multi-reference (max-over-refs) metrics ---------------------------
    # When the val dataset returns all references, compute multi-ref BLEU
    # (sacrebleu native, list-of-lists) and multi-ref ROUGE (max F over refs).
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

        # ---- Oracle-of-K (only meaningful when K>1) ------------------------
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

    extra = {
        "all_topk_preds": all_topk_preds if K > 1 else None,
        "all_references_list": all_references_list if multi_ref else None,
        "oracle_indices": (oracle_indices if multi_ref and K > 1 else None),
        "all_image_ids": all_image_ids if any(x is not None for x in all_image_ids) else None,
    }
    return metrics, all_preds, all_refs, extra


def main():
    args = parse_args()
    set_seed(42)

    alignment_paths = resolve_alignment_paths(args)
    pipelines = resolve_pipelines(args)

    n_cells = len(alignment_paths) * len(pipelines)
    multi_cell = n_cells > 1

    print(f"=== Approach {args.approach}: {len(alignment_paths)} alignment(s) × "
          f"{len(pipelines)} pipeline(s) = {n_cells} cell(s) ===")

    # ---- Build model ONCE ------------------------------------------------
    inverter = build_inverter(args, alignment_paths[0])
    inverter.eval()
    device = inverter.device
    processor = inverter.clip_vit_processor
    tokenizer = inverter.tokenizer

    # ---- Lazy-load the actor LM if any cell needs llm_refine -------------
    if "llm_refine" in pipelines:
        if not args.llm_refine_model:
            raise ValueError(
                "--llm_refine_model is required when 'llm_refine' is in --decoding_pipelines"
            )
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"Loading actor LM for llm_refine: {args.llm_refine_model}")
        lm_tok = AutoTokenizer.from_pretrained(args.llm_refine_model)
        if lm_tok.pad_token_id is None:
            lm_tok.pad_token = lm_tok.eos_token
        lm = AutoModelForCausalLM.from_pretrained(
            args.llm_refine_model,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        ).to(device).eval()
        for p_ in lm.parameters():
            p_.requires_grad = False
        inverter.set_llm_refiner(lm, lm_tok)

    # ---- Lazy-load the learned reranker if needed -----------------------
    if "learned_rerank" in pipelines and args.approach == 2:
        inverter.set_learned_reranker(args.learned_reranker_path)

    # ---- Build dataset + loader ONCE -------------------------------------
    # If --val_indices_path is set, load a fixed image_id list (preferred —
    # reproducible across runs). Otherwise fall back to --num_val_samples
    # (post-hoc head-of-list slice).
    val_ds = ImageTextDataset(
        token_data_path=args.val_token_path,
        image_dir=args.val_image_dir,
        text_type=args.text_type,
        split="val",
        captions_per_image=1,                              # eval is 1:1
        return_all_references=bool(args.multi_reference_eval),
        indices_path=args.val_indices_path,
    )
    if args.num_val_samples is not None:
        # Head-of-list slice. When --val_indices_path is a canonical id list,
        # this keeps the first N canonical ids (the order is preserved by
        # ImageTextDataset), matching the cache's canonical order. Applies
        # whether or not indices were pinned.
        val_ds.image_ids = val_ds.image_ids[: args.num_val_samples]
        # Rebuild the items list to match the truncated image_ids.
        val_ds.items = [it for it in val_ds.items if it[0] in set(val_ds.image_ids)]
    print(f"[eval_aligned] eval set: {len(val_ds.image_ids):,} images "
          f"({'fixed indices' if args.val_indices_path else 'head-of-list'})")

    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, collate_fn=collate_fn,
                        **seeded_dataloader_kwargs(42))

    bleu_metric = evaluate.load("sacrebleu")

    # ---- Sweep over (alignment, pipeline) cells --------------------------
    completed = 0
    skipped = 0
    for w_path in alignment_paths:
        # Swap alignment cheaply — no model rebuild.
        inverter.set_alignment(w_path)
        n_tag = os.path.splitext(os.path.basename(w_path))[0]

        for pipeline in pipelines:
            # Determine output directory.
            if multi_cell:
                out_dir = cell_output_dir(
                    args.output_dir, pipeline, w_path,
                    bypass_alignment=bool(getattr(args, "attack_embeds_dir", None)),
                )
            else:
                out_dir = args.output_dir

            suffix = f"approach{args.approach}"
            if args.skip_existing and cell_has_results(out_dir, suffix=suffix):
                print(f"---- SKIP {n_tag}/{pipeline}: results exist in {out_dir} ----")
                skipped += 1
                continue

            os.makedirs(out_dir, exist_ok=True)
            print(f"\n---- Evaluating {n_tag} / {pipeline} ----")

            metrics, all_preds, all_refs, extra = evaluate_cell(
                inverter, args, loader, pipeline, bleu_metric,
            )
            metrics["alignment_path"] = w_path

            print(metrics)
            print_prediction_showcase(
                all_preds, all_refs,
                title=f"Aligned evaluation (approach {args.approach}, {n_tag}, {pipeline})",
                references_list=extra.get("all_references_list"),
                topk_preds=extra.get("all_topk_preds"),
                oracle_indices=extra.get("oracle_indices"),
            )

            with open(os.path.join(out_dir, f"metrics_{suffix}.json"), "w") as f:
                json.dump(metrics, f, indent=2)

            # Pack richer per-example output when multi-ref / oracle is on.
            preds_records = []
            image_ids_list = extra.get("all_image_ids") or []
            for i, (p, r) in enumerate(zip(all_preds, all_refs)):
                rec = {"pred": p, "ref": r}
                if i < len(image_ids_list) and image_ids_list[i] is not None:
                    rec["image_id"] = image_ids_list[i]
                if extra.get("all_references_list"):
                    rec["references"] = extra["all_references_list"][i]
                if extra.get("all_topk_preds"):
                    rec["topk"] = extra["all_topk_preds"][i]
                preds_records.append(rec)
            with open(os.path.join(out_dir, f"predictions_{suffix}.json"), "w") as f:
                json.dump(preds_records, f, indent=2)

            completed += 1

    print(f"\n=== Done: {completed} cell(s) evaluated, {skipped} skipped ===")


if __name__ == "__main__":
    main()
