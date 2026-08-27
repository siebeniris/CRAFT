"""
Non-destructive: add the UMLS `cui` field to EXISTING ROCOv2 dict files.

Unlike re-running prep_rocov2.py (which regenerates images + *_image_ids.json
and would change the id set if the local copy is a subset), this only reads the
current {split}_dict.json, looks up each entry's CUIs from the HF dataset by
reconstructing the same image_id prep_rocov2 used, and writes the `cui` field
back. It never touches *_image_ids.json or images, so existing embedding caches
stay row-aligned.

Usage (inside the LUMI singularity image):
    python -m src.data_prep.augment_rocov2_cui \\
        --dataset data/rocov2 \\
        --splits train val            # local split names (val ↔ HF 'validation')

Idempotent: re-running just refreshes the `cui` field. Use --output_dir to
write the augmented dicts elsewhere if data/rocov2 isn't writable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

from src.data_prep.prep_rocov2 import (
    _CUI_FIELDS,
    _ID_FIELDS,
    _SPLIT_MAP,
    _autodetect_field,
    _coerce_cui_list,
)


def _image_id(split_name: str, raw_id) -> str:
    """Mirror prep_rocov2._process_split's id construction exactly."""
    s = f"rocov2_{split_name}_{raw_id}"
    return s.replace("/", "_").replace(" ", "_").replace(":", "_")


def _build_cui_map(ds_split, split_name: str, id_field: str,
                   cui_field: str) -> Dict[str, List[str]]:
    """{image_id: [CUI, ...]} for one split. Drops heavy columns (e.g. the image)
    before iterating so no image decoding happens."""
    keep = [c for c in (id_field, cui_field) if c]
    drop = [c for c in ds_split.column_names if c not in keep]
    if drop:
        ds_split = ds_split.remove_columns(drop)
    out: Dict[str, List[str]] = {}
    for row in ds_split:
        raw = row.get(id_field)
        if raw is None:
            continue
        cuis = _coerce_cui_list(row.get(cui_field))
        if cuis:
            out[_image_id(split_name, raw)] = cuis
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--dataset", default="data/rocov2",
                   help="Dir holding {split}_dict.json to augment in place.")
    p.add_argument("--splits", nargs="+", default=["train", "val"],
                   help="LOCAL split names (train/val/test). val maps to HF "
                        "'validation'.")
    p.add_argument("--hf_dataset", default="eltorio/ROCOv2-radiology")
    p.add_argument("--hf_revision", default=None,
                   help="Pin to the same revision the dicts were built from.")
    p.add_argument("--id_field", default=None, help="Else autodetected.")
    p.add_argument("--cui_field", default=None, help="Else autodetected.")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--output_dir", default=None,
                   help="Write augmented dicts here instead of in place "
                        "(if --dataset isn't writable).")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.output_dir or args.dataset
    os.makedirs(out_dir, exist_ok=True)

    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("`datasets` required (run inside the LUMI image).") from exc

    print(f"Loading {args.hf_dataset}"
          + (f"@{args.hf_revision}" if args.hf_revision else "") + " …")
    ds = load_dataset(args.hf_dataset, revision=args.hf_revision,
                      cache_dir=args.cache_dir)

    first = next(iter(ds))
    feats = ds[first].features
    id_field = args.id_field or _autodetect_field(feats, _ID_FIELDS)
    cui_field = args.cui_field or _autodetect_field(feats, _CUI_FIELDS)
    if id_field is None or cui_field is None:
        raise SystemExit(
            f"Could not autodetect id/cui fields. Columns: {list(feats.keys())}. "
            f"Pass --id_field / --cui_field.")
    print(f"  id  column: {id_field}")
    print(f"  cui column: {cui_field}")

    # local split name -> HF split key (reverse of _SPLIT_MAP).
    hf_for_local: Dict[str, str] = {}
    for hf_split in ds:
        hf_for_local.setdefault(_SPLIT_MAP.get(hf_split, hf_split), hf_split)

    for local in args.splits:
        dict_path = os.path.join(args.dataset, f"{local}_dict.json")
        if not os.path.exists(dict_path):
            print(f"[skip] {dict_path} not found")
            continue
        hf_split = hf_for_local.get(local)
        if hf_split is None:
            print(f"[skip] no HF split maps to local {local!r} (have {list(hf_for_local)})")
            continue

        print(f"[{local}] building CUI map from HF split {hf_split!r} …")
        cui_map = _build_cui_map(ds[hf_split], local, id_field, cui_field)

        d = json.load(open(dict_path))
        matched = 0
        missing_examples: List[str] = []
        for img_id, entry in d.items():
            if not isinstance(entry, dict):
                continue
            cuis = cui_map.get(img_id)
            if cuis:
                entry["cui"] = cuis
                matched += 1
            elif len(missing_examples) < 3:
                missing_examples.append(img_id)

        out_path = os.path.join(out_dir, f"{local}_dict.json")
        try:
            with open(out_path, "w") as f:
                json.dump(d, f, ensure_ascii=False)
        except PermissionError as exc:
            raise SystemExit(
                f"Cannot write {out_path} ({exc}). Pass --output_dir to a "
                f"writable location, or `chmod u+w` the file.") from exc
        print(f"[{local}] {matched}/{len(d)} entries got cui → {out_path}")
        if matched < len(d):
            print(f"[{local}] {len(d) - matched} entries had no CUI match "
                  f"(no listed concepts, or id mismatch). e.g. {missing_examples}")

    print("Done. cui_attack can now read the `cui` field from these dicts.")


if __name__ == "__main__":
    main()
