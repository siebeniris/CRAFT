"""Build a fixed evaluation subset (list of image_ids) from a val_dict.json.

Default selection: 500 images with the SHORTEST captions, measured in
flan-t5 tokens. Shortest-first matters for our pipeline because
`max_length` truncates long captions at training+eval time, so capping
the eval set to short captions guarantees no truncation-induced metric
floor (BLEU/ROUGE measured against full references).

Output: a JSON list of image_ids that ImageTextDataset accepts via
`indices_path=` and that eval_aligned.py exposes via --val_indices_path.

Usage (run on the LUMI server inside the container, in the repo root):

    singularity exec /scratch/project_465002358/lumi-pytorch-...sif \\
        python -m src.data_prep.make_eval_subset \\
            --val_dict_path data/rocov2/val_dict.json \\
            --num_samples 500 \\
            --strategy shortest \\
            --length_unit tokens \\
            --text_model google/flan-t5-small \\
            --output_path data/rocov2/eval_subset_500_shortest.json

The output file is small (a JSON list of strings) — commit it alongside
the data so every script using --val_indices_path picks up the same
500 images regardless of who regenerated val_dict.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import List


def _coerce_caption(value) -> str:
    """val_dict[id]["caption"] is sometimes a list (ROCOv2 wraps a single
    caption as ["text"]); sometimes a str. Return one concatenated string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(str(v) for v in value if v)
    return str(value)


def caption_length(caption: str, unit: str, tokenizer=None) -> int:
    if unit == "chars":
        return len(caption)
    if unit == "words":
        return len(caption.split())
    if unit == "tokens":
        if tokenizer is None:
            raise RuntimeError("length_unit=tokens requires a tokenizer")
        return len(tokenizer(caption, truncation=False).input_ids)
    raise ValueError(f"unknown length_unit: {unit!r}")


def select_subset(image_ids: List[str], lengths: List[int],
                  strategy: str, num_samples: int, seed: int) -> List[str]:
    rng = random.Random(seed)
    if strategy == "first":
        return image_ids[:num_samples]
    if strategy == "random":
        idxs = list(range(len(image_ids)))
        rng.shuffle(idxs)
        return [image_ids[i] for i in idxs[:num_samples]]
    if strategy in ("shortest", "longest"):
        # Stable sort by (length, deterministic_tiebreak) to make ties
        # deterministic across runs. Tiebreak by a hashed-but-stable order.
        decorated = sorted(
            zip(image_ids, lengths),
            key=lambda x: (x[1], x[0]),  # length, then image_id (lexicographic)
            reverse=(strategy == "longest"),
        )
        return [img_id for img_id, _ in decorated[:num_samples]]
    raise ValueError(f"unknown strategy: {strategy!r}")


def main():
    parser = argparse.ArgumentParser(
        description="Build a fixed eval subset (image_id list) from val_dict.json."
    )
    parser.add_argument("--val_dict_path", required=True,
                        help="Path to val_dict.json (the file dataset.py loads).")
    parser.add_argument("--output_path", required=True,
                        help="Where to write the JSON list of image_ids.")
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--strategy", default="shortest",
                        choices=["shortest", "longest", "random", "first"])
    parser.add_argument("--length_unit", default="words",
                        choices=["tokens", "chars", "words"],
                        help="How caption length is measured. tokens=via "
                             "--text_model tokenizer (matches training).")
    parser.add_argument("--text_model", default="google/flan-t5-small",
                        help="Tokenizer to use when --length_unit=tokens. "
                             "Must match the model whose max_length you "
                             "care about.")
    parser.add_argument("--text_field", default="caption",
                        help="Key inside val_dict[id]. Default 'caption'; "
                             "use 'captions' / 'tokens' / 'relations' for "
                             "alternative datasets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_length", type=int, default=None,
                        help="Drop captions strictly SHORTER than this (in "
                             "--length_unit). Useful to exclude degenerate "
                             "single-word stubs. e.g. --min_length 6 keeps "
                             "captions with length > 5.")
    parser.add_argument("--max_length", type=int, default=None,
                        help="Drop captions strictly LONGER than this (in "
                             "--length_unit). Useful to exclude captions "
                             "that would be truncated by training/eval "
                             "max_length. e.g. --max_length 31 keeps "
                             "captions with length < 32.")
    args = parser.parse_args()

    if not os.path.isfile(args.val_dict_path):
        raise FileNotFoundError(args.val_dict_path)

    with open(args.val_dict_path, "r") as f:
        data = json.load(f)
    print(f"Loaded {len(data):,} entries from {args.val_dict_path}")

    tokenizer = None
    if args.length_unit == "tokens":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.text_model)

    image_ids: List[str] = []
    lengths: List[int] = []
    skipped_empty = 0
    skipped_too_short = 0
    skipped_too_long = 0
    for img_id, item in data.items():
        cap = _coerce_caption(item.get(args.text_field))
        if not cap.strip():
            skipped_empty += 1
            continue
        cap_len = caption_length(cap, args.length_unit, tokenizer)
        # Length-band filter: drop captions outside [min_length, max_length].
        # Bounds are INCLUSIVE — i.e. cap_len < min_length or cap_len > max_length is dropped.
        if args.min_length is not None and cap_len < args.min_length:
            skipped_too_short += 1
            continue
        if args.max_length is not None and cap_len > args.max_length:
            skipped_too_long += 1
            continue
        image_ids.append(img_id)
        lengths.append(cap_len)

    if skipped_empty:
        print(f"Skipped {skipped_empty} entries with empty {args.text_field!r}.")
    if skipped_too_short:
        print(f"Skipped {skipped_too_short} entries shorter than --min_length={args.min_length}.")
    if skipped_too_long:
        print(f"Skipped {skipped_too_long} entries longer than --max_length={args.max_length}.")
    print(f"After length filter ({args.length_unit}, "
          f"min={args.min_length}, max={args.max_length}): "
          f"{len(image_ids):,} candidates.")

    n = min(args.num_samples, len(image_ids))
    if n < args.num_samples:
        print(f"WARNING: only {n} candidates survive the filter "
              f"(requested {args.num_samples}). Consider relaxing "
              f"--min_length / --max_length.")

    subset = select_subset(
        image_ids, lengths, args.strategy, n, args.seed
    )

    # Output mirrors val_dict.json's shape — {image_id: {caption: [...]}} —
    # so the file is self-contained, inspectable, and can be used directly
    # as --val_token_path (or as --val_indices_path; ImageTextDataset
    # accepts both list and dict shapes).
    out_dict = {img_id: data[img_id] for img_id in subset}

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)) or ".", exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(out_dict, f)

    # Quick stats on the chosen subset.
    subset_lengths = [
        lengths[image_ids.index(s)] for s in subset[:min(len(subset), 10)]
    ]
    by_id = dict(zip(image_ids, lengths))
    chosen_lens = [by_id[s] for s in subset]
    print()
    print(f"Wrote {len(subset)} image_ids -> {args.output_path}")
    print(f"strategy={args.strategy}  length_unit={args.length_unit}  seed={args.seed}")
    print(f"length stats over selected subset: "
          f"min={min(chosen_lens)} median={sorted(chosen_lens)[len(chosen_lens)//2]} "
          f"max={max(chosen_lens)} mean={sum(chosen_lens)/len(chosen_lens):.1f}")
    print(f"first 10 ids: {subset[:10]}")
    print(f"first 10 lengths ({args.length_unit}): {subset_lengths}")


if __name__ == "__main__":
    main()
