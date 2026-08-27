"""CLI entry: run a downstream-utility task with optional embedding defense.

Usage:
    python -m src.downstream.eval_downstream \\
        --task {rocov2_class, coco5k, flickr30k, custom_retrieval, custom_class} \\
        --image_model openai/clip-vit-base-patch32 \\
        --pairs_json data/<dataset>/val_dict.json \\
        --image_root data/<dataset>/images \\
        --output_dir outputs/downstream/<task>/<defense_tag> \\
        [--defense gaussian --defense_noise 0.05] \\
        [--num_images 5000] [--captions_per_image 5]
"""

from __future__ import annotations

import argparse
import json
import os
import sys


TASK_PRESETS = {
    "rocov2_class": {
        "kind": "classification",
        "default_pairs_json": "data/rocov2/val_dict.json",
        "default_image_root": "data/rocov2/images",
        "default_image_model": "openai/clip-vit-base-patch32",
        "default_num_images": None,
        "default_template": "a {label} medical image",
    },
    "coco5k": {
        "kind": "retrieval",
        "default_pairs_json": "data/coco2014captions/val_dict.json",
        "default_image_root": "data/coco2014captions/images",
        "default_image_model": "openai/clip-vit-base-patch32",
        "default_num_images": 5000,
        "default_captions_per_image": 5,
    },
    "flickr30k": {
        "kind": "retrieval",
        "default_pairs_json": "data/flickr30k/val_dict.json",
        "default_image_root": "data/flickr30k/images",
        "default_image_model": "openai/clip-vit-base-patch32",
        "default_num_images": 1000,
        "default_captions_per_image": 5,
    },
    "custom_retrieval": {
        "kind": "retrieval",
        "default_pairs_json": None,
        "default_image_root": None,
        "default_image_model": "openai/clip-vit-base-patch32",
        "default_num_images": None,
        "default_captions_per_image": 5,
    },
    "custom_class": {
        "kind": "classification",
        "default_pairs_json": None,
        "default_image_root": None,
        "default_image_model": "openai/clip-vit-base-patch32",
        "default_num_images": None,
        "default_template": "a photo of a {label}",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Downstream-utility evaluation with optional defense.")
    parser.add_argument("--task", required=True, choices=list(TASK_PRESETS.keys()))
    parser.add_argument("--image_model", type=str, default=None)
    parser.add_argument("--pairs_json", type=str, default=None)
    parser.add_argument("--image_root", type=str, default=None)
    parser.add_argument("--num_images", type=int, default=None)
    parser.add_argument("--captions_per_image", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="outputs/downstream/run")
    parser.add_argument("--results_filename", type=str, default=None,
                        help="Override the metrics JSON filename. Default: metrics_<task>.json.")

    # Classification-only.
    parser.add_argument("--labels_json", type=str, default=None,
                        help="(classification) Path to {image_id: label} JSON. "
                             "If omitted, labels are heuristically extracted from captions.")
    parser.add_argument("--label_template", type=str, default=None,
                        help="(classification) Prompt template, e.g. 'a {label} medical image'.")

    # Defense flags — mirror eval_aligned.py exactly so the same env vars
    # in a sweep script work for both privacy- and utility-side runs.
    parser.add_argument("--defense", type=str, default="none",
                        choices=["none", "gaussian", "dp_gaussian", "lap",
                                 "pur", "shuffle", "wet"])
    parser.add_argument("--defense_seed", type=int, default=42)
    parser.add_argument("--defense_noise", type=float, default=0.05)
    parser.add_argument("--defense_epsilon", type=float, default=1.0)
    parser.add_argument("--defense_delta", type=float, default=1e-5)
    parser.add_argument("--defense_sensitivity", type=float, default=2.0)
    parser.add_argument("--defense_wet_k", type=int, default=None)
    parser.add_argument("--defense_wet_w", type=int, default=None)

    args = parser.parse_args()

    preset = TASK_PRESETS[args.task]
    if args.image_model is None:
        args.image_model = preset["default_image_model"]
    if args.pairs_json is None:
        args.pairs_json = preset["default_pairs_json"]
    if args.image_root is None:
        args.image_root = preset["default_image_root"]
    if args.num_images is None and preset.get("default_num_images") is not None:
        args.num_images = preset["default_num_images"]
    if preset["kind"] == "classification" and args.label_template is None:
        args.label_template = preset["default_template"]
    if args.results_filename is None:
        args.results_filename = f"metrics_{args.task}.json"

    if args.pairs_json is None or args.image_root is None:
        parser.error(f"--pairs_json and --image_root are required for task={args.task}")

    return args


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Build defense (peek at CLIP joint-dim later if needed for stateful defenses).
    from src.defenses import build_defense_from_cli
    # For stateful defenses (shuffle, WET) we need the embedding dim. Probe it
    # from the CLIP we're about to load to keep this self-contained.
    defense_dim = None
    if args.defense in ("shuffle", "wet"):
        from ._embeds import CLIPDefenseEmbedder
        # Lightweight probe — load the model just for embed_dim, discard.
        probe = CLIPDefenseEmbedder(args.image_model, defense=None)
        defense_dim = probe.embed_dim
        del probe
    defense = build_defense_from_cli(args, dim=defense_dim)
    print(f"[downstream] task={args.task} defense={defense}")

    preset = TASK_PRESETS[args.task]
    if preset["kind"] == "retrieval":
        from .retrieval import run_retrieval
        metrics = run_retrieval(
            clip_model_name=args.image_model,
            pairs_json=args.pairs_json,
            image_root=args.image_root,
            defense=defense,
            num_images=args.num_images,
            captions_per_image=args.captions_per_image,
            batch_size=args.batch_size,
        )
    elif preset["kind"] == "classification":
        from .classification import run_classification
        metrics = run_classification(
            clip_model_name=args.image_model,
            pairs_json=args.pairs_json,
            image_root=args.image_root,
            defense=defense,
            labels_json=args.labels_json,
            label_template=args.label_template,
            num_images=args.num_images,
            batch_size=args.batch_size,
        )
    else:
        raise ValueError(f"unknown task kind {preset['kind']}")

    metrics["task"] = args.task
    metrics["defense"] = (
        {"name": defense.name, "params": defense.params, "seed": defense.seed}
        if defense is not None else {"name": "none"}
    )
    metrics["clip_model"] = args.image_model
    metrics["pairs_json"] = args.pairs_json

    out_path = os.path.join(args.output_dir, args.results_filename)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Concise summary on stdout for log-grepping.
    print()
    print("=" * 60)
    print(f"  task={args.task}  defense={metrics['defense']['name']}")
    print(f"  results -> {out_path}")
    if preset["kind"] == "retrieval":
        for k in ("i2t_R@1", "i2t_R@5", "i2t_R@10",
                  "t2i_R@1", "t2i_R@5", "t2i_R@10", "mean_R@1",
                  "i2t_NDCG@10", "t2i_NDCG@10", "mean_NDCG@10",
                  "i2t_MRR", "t2i_MRR", "mean_MRR"):
            v = metrics.get(k)
            if v is not None:
                print(f"  {k:14s} = {v:6.2f}")
    else:
        print(f"  top1_accuracy = {metrics['top1_accuracy']:6.2f}  "
              f"(n={metrics['num_examples']}, classes={metrics['num_classes']})")
    print("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
