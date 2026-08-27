"""
Sparse multi-target alignment refinement for Approach 1 and Approach 2.

This is intentionally separate from compute_alignment.py and
compute_image_alignment.py. Existing scripts keep producing/evaluating W_N*.pt
ridge files. This script writes W_sparse_em_N*.pt files only when explicitly
called.

For each shot size N:
  1. Build paired source embeddings V_i and target sets {t_ij}.
  2. Initialize W0 with ridge alignment, or load W_N*.pt from --init_alignment_dir.
  3. Repeat:
       q_ij = sparsemax(cos(v_i W, t_ij) / tau)
       t_tilde_i = sum_j q_ij t_ij
       c_i = confidence(q_i, cos_i)
       W = (V^T C V + lambda I)^-1 (V^T C T_tilde + lambda W0)

Approach 1:
  source: victim/attack CLIP image embedding from --image_model
  target set: T5 pooled caption embeddings from --text_model

Approach 2:
  source: victim/new CLIP image embedding from --new_image_model
  target set: base/attack CLIP image embedding, base/attack CLIP text
              embeddings, or both, selected by --a2_target_modalities.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.image_inversion.alignment_refinement import (
    anchored_weighted_normal_equation,
    init_targets_from_sets,
    pad_target_sets,
    set_alignment_metrics,
    sparse_e_step,
)
from src.image_inversion.dataset import ImageTextDataset, collate_fn
from src.image_inversion.model import ImageToTextGenerator
from src.inversion_utils import (
    fit_W_ridge,
    load_hf_clip_modules,
    mean_pool,
    seeded_dataloader_kwargs,
    set_seed,
)


@dataclass
class AlignmentSet:
    sources: torch.Tensor
    targets: torch.Tensor
    target_mask: torch.Tensor
    image_ids: list[str]
    image_slot_idx: int | None = None  # slot in `targets` that holds the
                                       # base-image target, or None if
                                       # there isn't one (A1, A2 text-only)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sparsemax EM-style weighted-normal-equation alignment refinement."
    )
    parser.add_argument("--approach", type=int, choices=[1, 2], required=True)

    # Common data.
    parser.add_argument("--dataset", type=str, default="data/coco2014captions")
    parser.add_argument("--train_token_path", type=str, default=None)
    parser.add_argument("--val_token_path", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--text_type", type=str, default="caption",
                        choices=["caption", "tokens", "relations"])
    parser.add_argument("--max_targets_per_image", type=int, default=0,
                        help="For caption targets: 0=all references, N=first N.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--shot_sizes", type=str, default="1,10,100,1000,10000")
    parser.add_argument("--num_val_samples", type=int, default=500)

    # Refinement.
    parser.add_argument("--init_alignment_dir", type=str, default=None,
                        help="Optional directory with W_N*.pt initial ridge files. "
                             "If omitted, W0 is fit internally.")
    parser.add_argument("--init_lambda_reg", type=float, default=1e-5,
                        help="Ridge lambda for internal W0 fitting.")
    parser.add_argument("--lambda_reg", type=float, default=1e-3,
                        help="Anchor strength around W0 in the weighted M-step.")
    parser.add_argument("--n_iters", type=int, default=3)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--confidence_mode", type=str, default="max_prob",
                        choices=["max_prob", "margin", "expected_cos"])
    parser.add_argument("--init_target_strategy", type=str, default="first",
                        choices=["first", "mean"],
                        help="Target used for internal ridge W0 when no "
                             "--init_alignment_dir is supplied.")
    parser.add_argument("--stop_on_val_regress", action="store_true",
                        help="Use the sparse validation objective as a guard; "
                             "rollback and stop if it regresses.")

    # Approach 1 models.
    parser.add_argument("--image_model", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--text_model", type=str, default="google/flan-t5-small")
    parser.add_argument("--max_length", type=int, default=32)

    # Approach 2 models.
    parser.add_argument("--new_image_model", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--base_image_model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--a2_target_modalities", type=str, default="image_text",
                        choices=["image", "text", "image_text"],
                        help="Targets in the base/attack CLIP joint space.")

    parser.add_argument("--output_dir", type=str, default=None)

    args = parser.parse_args()
    if args.train_token_path is None:
        args.train_token_path = f"{args.dataset}/train_dict.json"
    if args.val_token_path is None:
        args.val_token_path = f"{args.dataset}/val_dict.json"
    if args.image_dir is None:
        args.image_dir = f"{args.dataset}/images"
    if args.output_dir is None:
        args.output_dir = f"outputs/sparse_alignment/approach{args.approach}"
    return args


def _references_for_batch(batch, max_targets_per_image: int) -> list[list[str]]:
    references = batch.get("references")
    if references is None:
        references = [[text] for text in batch["texts"]]
    out = []
    for refs, primary in zip(references, batch["texts"]):
        if isinstance(refs, str):
            refs = [refs]
        refs = [str(r) for r in refs if r is not None and str(r).strip()]
        if not refs:
            refs = [primary]
        if max_targets_per_image > 0:
            refs = refs[:max_targets_per_image]
        out.append(refs)
    return out


def _split_flat_embeddings(flat: torch.Tensor, counts: Iterable[int]) -> list[torch.Tensor]:
    chunks = []
    start = 0
    for count in counts:
        end = start + int(count)
        chunks.append(flat[start:end])
        start = end
    return chunks


@torch.no_grad()
def _t5_pool_texts(model: ImageToTextGenerator, texts: list[str], max_length: int, device):
    tokens = model.tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    hidden = model.encoder_decoder.encoder(**tokens).last_hidden_state
    pooled = mean_pool(hidden, tokens["attention_mask"])
    return F.normalize(pooled.float(), p=2, dim=1, eps=1e-6)


@torch.no_grad()
def _clip_encode_images(images, processor, vit, projection, device):
    pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)
    feats = projection(vit(pixel_values=pixel_values).pooler_output)
    return F.normalize(feats.float(), p=2, dim=1, eps=1e-6)


@torch.no_grad()
def _clip_encode_texts(texts, tokenizer, text_encoder, text_projection, device):
    safe_texts = [t if str(t).strip() else " " for t in texts]
    tokens = tokenizer(
        safe_texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    out = text_encoder(**tokens)
    feats = text_projection(out.pooler_output)
    return F.normalize(feats.float(), p=2, dim=1, eps=1e-6)


def _make_loader(args, token_path: str, shuffle: bool):
    dataset = ImageTextDataset(
        token_data_path=token_path,
        image_dir=args.image_dir,
        text_type=args.text_type,
        split="train" if shuffle else "val",
        captions_per_image=1,
        return_all_references=True,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        **seeded_dataloader_kwargs(42),
    )


def extract_a1_sets(
    args, loader, num_samples: int, device, model: ImageToTextGenerator | None = None,
) -> AlignmentSet:
    if model is None:
        model = ImageToTextGenerator(
            image_model_name=args.image_model,
            text_model_name=args.text_model,
            max_length=args.max_length,
            model_type="clip",
            device=device,
        )
    model.eval()

    sources, target_sets, image_ids = [], [], []
    seen = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"A1 embedding sets (<={num_samples})"):
            if seen >= num_samples:
                break
            pixel_values = model.clip_vit_processor(
                images=batch["images"], return_tensors="pt"
            ).pixel_values.to(device)
            src = model.get_image_embeddings(pixel_values).cpu()

            refs = _references_for_batch(batch, args.max_targets_per_image)
            flat_refs = [r for per_image in refs for r in per_image]
            counts = [len(r) for r in refs]
            flat_targets = _t5_pool_texts(model, flat_refs, args.max_length, device).cpu()
            split_targets = _split_flat_embeddings(flat_targets, counts)

            take = min(src.shape[0], num_samples - seen)
            sources.append(src[:take])
            target_sets.extend(split_targets[:take])
            image_ids.extend(batch["image_ids"][:take])
            seen += take

    targets, mask = pad_target_sets(target_sets)
    return AlignmentSet(torch.cat(sources), targets, mask, image_ids,
                        image_slot_idx=None)


def _build_clip_paths(model_name: str, device):
    vit, text_encoder, tokenizer, processor, visual_projection, text_projection = (
        load_hf_clip_modules(model_name, device)
    )
    for module in (vit, text_encoder, visual_projection, text_projection):
        for param in module.parameters():
            param.requires_grad = False
        module.eval()
    return {
        "vit": vit,
        "text_encoder": text_encoder,
        "tokenizer": tokenizer,
        "processor": processor,
        "visual_projection": visual_projection,
        "text_projection": text_projection,
    }


def extract_a2_sets(
    args, loader, num_samples: int, device,
    new_clip: dict | None = None, base_clip: dict | None = None,
) -> AlignmentSet:
    if new_clip is None:
        new_clip = _build_clip_paths(args.new_image_model, device)
    if base_clip is None:
        base_clip = _build_clip_paths(args.base_image_model, device)
    use_image = args.a2_target_modalities in ("image", "image_text")
    use_text = args.a2_target_modalities in ("text", "image_text")

    sources, target_sets, image_ids = [], [], []
    seen = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"A2 embedding sets (<={num_samples})"):
            if seen >= num_samples:
                break
            src = _clip_encode_images(
                batch["images"],
                new_clip["processor"], new_clip["vit"], new_clip["visual_projection"],
                device,
            ).cpu()
            base_image = None
            if use_image:
                base_image = _clip_encode_images(
                    batch["images"],
                    base_clip["processor"], base_clip["vit"], base_clip["visual_projection"],
                    device,
                ).cpu()

            text_chunks = None
            if use_text:
                refs = _references_for_batch(batch, args.max_targets_per_image)
                flat_refs = [r for per_image in refs for r in per_image]
                counts = [len(r) for r in refs]
                flat_text = _clip_encode_texts(
                    flat_refs,
                    base_clip["tokenizer"],
                    base_clip["text_encoder"],
                    base_clip["text_projection"],
                    device,
                ).cpu()
                text_chunks = _split_flat_embeddings(flat_text, counts)

            take = min(src.shape[0], num_samples - seen)
            sources.append(src[:take])
            for i in range(take):
                pieces = []
                if use_image:
                    pieces.append(base_image[i:i + 1])
                if use_text:
                    pieces.append(text_chunks[i])
                target_sets.append(torch.cat(pieces, dim=0))
            image_ids.extend(batch["image_ids"][:take])
            seen += take

    # When the target set was assembled `[image, text_1, ..., text_K]`, slot
    # 0 carries the image-tower target; otherwise there is no image slot.
    image_slot_idx = 0 if use_image else None
    targets, mask = pad_target_sets(target_sets)
    return AlignmentSet(torch.cat(sources), targets, mask, image_ids,
                        image_slot_idx=image_slot_idx)


def _load_init_W(path: str, expected_shape: tuple[int, int]) -> torch.Tensor:
    data = torch.load(path, map_location="cpu", weights_only=False)
    W = data["W"].float()
    if tuple(W.shape) != expected_shape:
        raise ValueError(
            f"Initial W at {path} has shape {tuple(W.shape)}, "
            f"expected {expected_shape}"
        )
    return W


def _init_W0(args, train: AlignmentSet, n: int, init_path: str | None):
    sources = train.sources[:n]
    target_sets = train.targets[:n]
    target_mask = train.target_mask[:n]
    expected_shape = (sources.shape[1], target_sets.shape[2])

    if init_path is not None and os.path.isfile(init_path):
        print(f"Loading W0 from {init_path}")
        return _load_init_W(init_path, expected_shape), init_path

    init_targets = init_targets_from_sets(
        target_sets, target_mask, strategy=args.init_target_strategy,
    )
    print(
        "Fitting W0 internally with ridge "
        f"(lambda={args.init_lambda_reg}, target={args.init_target_strategy})"
    )
    return fit_W_ridge(sources, init_targets, args.init_lambda_reg).float(), None


def _find_init_path(init_alignment_dir: str | None, n: int):
    if not init_alignment_dir:
        return None
    path = os.path.join(init_alignment_dir, f"W_N{n}.pt")
    return path if os.path.isfile(path) else None


def _refine_one(args, train: AlignmentSet, val: AlignmentSet, n: int):
    actual_n = min(n, train.sources.shape[0])
    init_path = _find_init_path(args.init_alignment_dir, actual_n)
    W0, used_init_path = _init_W0(args, train, actual_n, init_path)
    W = W0.clone()

    V = train.sources[:actual_n]
    T = train.targets[:actual_n]
    mask = train.target_mask[:actual_n]

    history = []
    best_W = W.clone()
    best_val = None
    image_slot_train = train.image_slot_idx
    image_slot_val = val.image_slot_idx
    for iteration in range(args.n_iters + 1):
        train_metrics = set_alignment_metrics(
            V, T, mask, W, tau=args.tau, confidence_mode=args.confidence_mode,
            image_slot_idx=image_slot_train,
        )
        val_metrics = set_alignment_metrics(
            val.sources, val.targets, val.target_mask, W,
            tau=args.tau, confidence_mode=args.confidence_mode,
            image_slot_idx=image_slot_val,
        )
        val_obj = val_metrics["mse_to_sparse_target"]
        history.append({
            "iter": iteration,
            "train": train_metrics,
            "val": val_metrics,
        })
        print(
            f"[N={actual_n} iter={iteration}] "
            f"train_cos={train_metrics['cos_to_sparse_target']:.4f} "
            f"val_cos={val_metrics['cos_to_sparse_target']:.4f} "
            f"conf={train_metrics['confidence_mean']:.4f}"
        )
        if best_val is None or val_obj <= best_val:
            best_val = val_obj
            best_W = W.clone()
        elif args.stop_on_val_regress:
            print(
                f"[N={actual_n}] validation sparse MSE regressed "
                f"({best_val:.6f} -> {val_obj:.6f}); rolling back."
            )
            W = best_W
            break
        if iteration == args.n_iters:
            break

        e = sparse_e_step(
            V, T, mask, W, tau=args.tau, confidence_mode=args.confidence_mode,
        )
        W = anchored_weighted_normal_equation(
            V, e.targets_tilde, e.confidence,
            lambda_reg=args.lambda_reg, W0=W0,
        )

    final_train = set_alignment_metrics(
        V, T, mask, W, tau=args.tau, confidence_mode=args.confidence_mode,
        image_slot_idx=image_slot_train,
    )
    final_val = set_alignment_metrics(
        val.sources, val.targets, val.target_mask, W,
        tau=args.tau, confidence_mode=args.confidence_mode,
        image_slot_idx=image_slot_val,
    )
    return {
        "W": W,
        "W0": W0,
        "used_init_path": used_init_path,
        "actual_n": actual_n,
        "history": history,
        "train_metrics": final_train,
        "val_metrics": final_val,
    }


def main():
    args = parse_args()
    set_seed(42)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shot_sizes = sorted(int(x) for x in args.shot_sizes.split(",") if x.strip())
    max_n = max(shot_sizes)

    train_loader = _make_loader(args, args.train_token_path, shuffle=True)
    val_loader = _make_loader(args, args.val_token_path, shuffle=False)
    if args.approach == 1:
        model = ImageToTextGenerator(
            image_model_name=args.image_model,
            text_model_name=args.text_model,
            max_length=args.max_length,
            model_type="clip",
            device=device,
        )
        model.eval()

        def extractor(loader, n):
            return extract_a1_sets(args, loader, n, device, model=model)
    else:
        new_clip = _build_clip_paths(args.new_image_model, device)
        base_clip = _build_clip_paths(args.base_image_model, device)

        def extractor(loader, n):
            return extract_a2_sets(
                args, loader, n, device, new_clip=new_clip, base_clip=base_clip,
            )

    print(f"Extracting train sparse target sets up to N={max_n}")
    train = extractor(train_loader, max_n)
    print(
        f"Train: sources={tuple(train.sources.shape)}, "
        f"targets={tuple(train.targets.shape)}"
    )
    print(f"Extracting val sparse target sets up to N={args.num_val_samples}")
    val = extractor(val_loader, args.num_val_samples)
    print(
        f"Val: sources={tuple(val.sources.shape)}, "
        f"targets={tuple(val.targets.shape)}"
    )

    summary = {}
    for n in shot_sizes:
        print(f"\n{'=' * 60}\n  Sparse refinement N={n}\n{'=' * 60}")
        result = _refine_one(args, train, val, n)
        actual_n = result["actual_n"]
        out_path = os.path.join(args.output_dir, f"W_sparse_em_N{actual_n}.pt")
        payload = {
            "W": result["W"],
            "W0": result["W0"],
            "approach": args.approach,
            "num_train_samples": actual_n,
            "num_val_samples": int(val.sources.shape[0]),
            "lambda_reg": args.lambda_reg,
            "init_lambda_reg": args.init_lambda_reg,
            "tau": args.tau,
            "confidence_mode": args.confidence_mode,
            "init_target_strategy": args.init_target_strategy,
            "init_alignment_path": result["used_init_path"],
            "history": result["history"],
            "train_metrics": result["train_metrics"],
            "val_metrics": result["val_metrics"],
        }
        if args.approach == 1:
            payload.update({
                "image_model": args.image_model,
                "text_model": args.text_model,
                "target_space": "t5_text",
            })
        else:
            payload.update({
                "new_image_model": args.new_image_model,
                "base_image_model": args.base_image_model,
                "target_space": f"base_clip_{args.a2_target_modalities}",
            })
        torch.save(payload, out_path)
        summary[f"N{actual_n}"] = {
            "path": out_path,
            "train_metrics": result["train_metrics"],
            "val_metrics": result["val_metrics"],
            "init_alignment_path": result["used_init_path"],
        }
        print(f"Saved {out_path}")

    summary_path = os.path.join(args.output_dir, "sparse_em_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
