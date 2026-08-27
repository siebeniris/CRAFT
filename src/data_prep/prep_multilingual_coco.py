"""Build a drop-in COCO dataset directory with both a multilingual UNION
caption pool and PER-LANGUAGE caption pools, so downstream training can
either mix all languages into one model (often under-performs) or train a
separate model per language (preferred — see scripts_lumi/run_ablations_
multicaption_multilingual_nllb_ddp.sh).

Output layout (default --out_dir):
    data/coco2014captions_multilingual/
        train_dict.json                 ← multilingual UNION (all languages)
        train_dict_<lang>.json          ← per-language train (one per --languages)
        val_dict.json / test_dict.json  ← English-only (copied from --source)
                                          unless --multilingual_eval is passed
        val_dict_multilingual.json      ← multilingual UNION on the canonical 500
        val_dict_<lang>.json            ← per-language val refs (smaller coverage)
        test_dict_*.json                ← same per-language emission for test
        train_image_ids.json            ← copied from --source (canonical order)
        val_image_ids.json              ← copied from --source
        test_image_ids.json             ← copied from --source
        images/  -> ../coco2014captions/images   (symlink)
        embeds/  -> ../coco2014captions/embeds   (symlink)

The trained victim caches under embeds/ are reused as-is. Alignment fitting
and eval read the same canonical image_ids, so W files and val metrics come
out comparable to the English-only run; only A2 base I2T training (Step 1B)
sees the multilingual caption pool.

Plug-in: in run_ablations_multicaption.sh just set DATASET to this dir, e.g.:
    DATASET=data/coco2014captions_multilingual sbatch scripts_lumi/run_ablations_multicaption.sh
A wrapper script (scripts_lumi/run_ablations_multicaption_multilingual.sh)
does this automatically.

Usage:
    python -m src.data_prep.prep_multilingual_coco
    python -m src.data_prep.prep_multilingual_coco \\
        --languages en de it es \\
        --out_dir data/coco2014captions_multilingual_eu

To restrict the eval references to multilingual captions too (e.g. for
multi-ref BLEU against ALL languages, not just English), pass
--multilingual_eval; default keeps val/test in English so reported numbers
remain directly comparable to monolingual baselines.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Iterable

from tqdm import tqdm

# Languages exposed by romrawinjp/multilingual-coco (see HF dataset card).
ALL_LANGUAGES = (
    "en", "th", "ru", "jp-stair", "it", "de", "vi", "cn", "jp-yj", "ar", "es",
)


def _gather_captions_from_hf(
    dataset_id: str, languages: Iterable[str],
) -> tuple[dict, dict, dict]:
    """Stream every split and bucket captions both as a multilingual union
    and per-language. Returns:

        cocoid_to_captions             — union across all requested languages
                                         (used by train_dict.json so the
                                         I2T trainer sees every language).
        lang_to_cocoid_to_captions     — { lang: { cocoid: [captions] } }
                                         (used to emit per-language val/test
                                         files for per-language reporting).
        cocoid_to_filename             — best-effort filename per cocoid.

    Empty strings are dropped; whitespace is stripped. Duplicates within a
    cocoid are kept in occurrence order (some image_ids appear in multiple
    splits and provide overlapping caption lists across languages).
    """
    from datasets import load_dataset

    cocoid_to_captions: dict[str, list[str]] = {}
    lang_to_cocoid_to_captions: dict[str, dict[str, list[str]]] = {
        lang: {} for lang in languages
    }
    cocoid_to_filename: dict[str, str] = {}
    for split in ("train", "val", "restval", "test"):
        print(f"\nLoading {dataset_id} split={split}...")
        try:
            ds = load_dataset(dataset_id, split=split)
        except Exception as e:
            print(f"  skip {split}: {e}")
            continue
        # Drop the heavy `image` column to save memory and disk during the
        # first iteration over the dataset.
        keep_cols = [c for c in ds.column_names if c != "image"]
        ds = ds.select_columns(keep_cols)
        for row in tqdm(ds, desc=f"  collect {split}"):
            cid = str(row["cocoid"])
            union_caps = cocoid_to_captions.setdefault(cid, [])
            for lang in languages:
                v = row.get(lang)
                if not v:
                    continue
                if isinstance(v, str):
                    v = [v]
                cleaned = [c.strip() for c in v if c and c.strip()]
                if not cleaned:
                    continue
                union_caps.extend(cleaned)
                lang_to_cocoid_to_captions[lang].setdefault(cid, []).extend(cleaned)
            if cid not in cocoid_to_filename and row.get("filename"):
                cocoid_to_filename[cid] = row["filename"]
    return cocoid_to_captions, lang_to_cocoid_to_captions, cocoid_to_filename


def _read_source_dict(source: Path, split: str) -> dict:
    p = source / f"{split}_dict.json"
    if not p.exists():
        return {}
    return json.load(open(p))


def _read_source_ids(source: Path, split: str) -> list[str]:
    p = source / f"{split}_image_ids.json"
    if not p.exists():
        return []
    return [str(x) for x in json.load(open(p))]


def _build_dict_for_split(
    source_dict: dict, ids: list, multilingual_caps: dict, use_multilingual: bool,
) -> tuple[dict, list, list]:
    """For each canonical id, return:
        out[id] = {"coco_url": ..., "caption": [...]}
    where caption is multilingual if `use_multilingual` and we have it,
    else falls back to the English-only entry from source_dict.

    Returns (out, missing_from_multilingual, missing_entirely).
    `missing_from_multilingual`: ids the multilingual dataset doesn't cover —
        useful for strict verification on train.
    `missing_entirely`: ids missing from BOTH multilingual AND source —
        always an error since we can't produce any caption for them.
    """
    out: dict = {}
    missing_from_multilingual: list = []
    missing_entirely: list = []
    for img_id in ids:
        cid = str(img_id)
        src_entry = source_dict.get(cid) or source_dict.get(int(cid) if cid.isdigit() else cid)
        ml_caps = multilingual_caps.get(cid)
        if use_multilingual and ml_caps:
            caption = list(dict.fromkeys(ml_caps))   # dedupe, preserve order
            coco_url = (src_entry or {}).get("coco_url", "")
            out[cid] = {"coco_url": coco_url, "caption": caption}
        elif src_entry:
            out[cid] = src_entry
            if use_multilingual and not ml_caps:
                missing_from_multilingual.append(cid)
        else:
            missing_entirely.append(cid)
    return out, missing_from_multilingual, missing_entirely


def _build_per_lang_dict(
    source_dict: dict, ids: list, lang_caps: dict,
) -> tuple[dict, list]:
    """For each canonical id, include ONLY if the per-language pool has at
    least one caption. No fallback to English — a language file is allowed
    to have fewer than `len(ids)` entries when coverage is incomplete.

    Returns (out, missing_ids).
    """
    out: dict = {}
    missing: list = []
    for img_id in ids:
        cid = str(img_id)
        caps = lang_caps.get(cid)
        if not caps:
            missing.append(cid)
            continue
        src_entry = source_dict.get(cid) or source_dict.get(int(cid) if cid.isdigit() else cid)
        coco_url = (src_entry or {}).get("coco_url", "")
        out[cid] = {"coco_url": coco_url, "caption": list(dict.fromkeys(caps))}
    return out, missing


def _make_relative_symlink(src_path: Path, link_path: Path) -> None:
    """Create a relative symlink (so the target dir is portable across
    machines as long as src and link share a common parent)."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        return
    rel = os.path.relpath(src_path, link_path.parent)
    os.symlink(rel, link_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset_id", default="romrawinjp/multilingual-coco")
    p.add_argument("--source", default="data/coco2014captions",
                   help="Source dataset dir (provides canonical *_image_ids.json + "
                        "English *_dict.json + images/ + embeds/).")
    p.add_argument("--out_dir", default="data/coco2014captions_multilingual",
                   help="Output dataset dir.")
    p.add_argument("--languages", nargs="+", default=list(ALL_LANGUAGES),
                   choices=list(ALL_LANGUAGES) + ["all"],
                   help="Languages to include in the multilingual caption "
                        "pool. 'all' (default) = every language.")
    p.add_argument("--multilingual_eval", action="store_true",
                   help="Also use multilingual captions for val/test "
                        "references (default: keep them English-only so eval "
                        "is comparable to monolingual baselines).")
    p.add_argument("--no_symlinks", action="store_true",
                   help="Skip the images/ and embeds/ symlink creation.")
    args = p.parse_args()

    if "all" in args.languages:
        args.languages = list(ALL_LANGUAGES)

    src = Path(args.source).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        raise FileNotFoundError(f"--source not found: {src}")

    print(f"Source       : {src}")
    print(f"Out          : {out}")
    print(f"Languages    : {args.languages}")
    print(f"Multilingual eval refs: {args.multilingual_eval}")

    # 1. Pull captions from HF.
    multilingual_caps, lang_caps, _filename_lookup = _gather_captions_from_hf(
        args.dataset_id, args.languages,
    )
    print(f"\nCollected captions for {len(multilingual_caps):,} unique cocoids")

    # Quick stats.
    if multilingual_caps:
        lens = [len(v) for v in multilingual_caps.values()]
        print(f"  captions per image: min={min(lens)}, "
              f"median={sorted(lens)[len(lens) // 2]}, max={max(lens)}, "
              f"mean={sum(lens) / len(lens):.1f}")

    # 2. For each split, build the new *_dict.json with strict verification.
    failures = []
    for split in ("train", "val", "test"):
        canonical_ids = _read_source_ids(src, split)
        src_dict = _read_source_dict(src, split)

        # Train uses the FULL src_dict (~122k entries for COCO Karpathy
        # train), NOT just the 10k canonical alignment subset — the I2T
        # trainer reads train_dict.json directly and would otherwise see
        # ~12× less training data than the monolingual baseline. The
        # canonical `train_image_ids.json` is reserved for downstream
        # alignment fitting, not training.
        # Val/test use only the canonical 500-id eval subset since those
        # are the held-out evaluation pools.
        if split == "train":
            ids = list(src_dict.keys())
            if not ids:
                print(f"\nSkip {split}: empty {split}_dict.json in source.")
                continue
        else:
            if not canonical_ids:
                print(f"\nSkip {split}: no {split}_image_ids.json in source.")
                continue
            ids = canonical_ids

        use_ml = (split == "train") or args.multilingual_eval
        out_dict, missing_from_ml, missing_entirely = _build_dict_for_split(
            src_dict, ids, multilingual_caps, use_multilingual=use_ml,
        )

        # Coverage check: every canonical id must have SOME caption source.
        if missing_entirely:
            failures.append(
                f"  {split}: {len(missing_entirely)} ids missing from BOTH "
                f"multilingual data AND source dict (first 5: "
                f"{missing_entirely[:5]})"
            )

        # Multilingual coverage check (strict for splits that should use ML).
        # For train, the headline check is over the canonical 10k alignment
        # subset (`train_image_ids.json`) — those ids are what downstream
        # alignment fitting consumes. The other 112k images are fine to
        # fall back to English on individual misses (the train mix already
        # contains plenty of multilingual supervision); we report a count
        # but don't fail.
        if use_ml and missing_from_ml:
            if split == "train":
                canonical_set = set(map(str, canonical_ids))
                canonical_misses = [c for c in missing_from_ml if c in canonical_set]
                noncanonical_misses = len(missing_from_ml) - len(canonical_misses)
                if canonical_misses:
                    failures.append(
                        f"  {split}: {len(canonical_misses)} of the "
                        f"{len(canonical_ids)} canonical alignment ids are "
                        f"NOT in the multilingual dataset (would silently "
                        f"fall back to English-only for alignment). "
                        f"First 5: {canonical_misses[:5]}"
                    )
                if noncanonical_misses:
                    print(f"  note: {noncanonical_misses} non-canonical "
                          f"train images fall back to English-only "
                          f"(not a failure — training mix still mostly "
                          f"multilingual).")
            else:
                failures.append(
                    f"  {split}: {len(missing_from_ml)} canonical ids are NOT in "
                    f"the multilingual dataset (would silently fall back to "
                    f"English-only). First 5: {missing_from_ml[:5]}"
                )

        out_path = out / f"{split}_dict.json"
        with open(out_path, "w") as fh:
            json.dump(out_dict, fh, ensure_ascii=False)
        # Also copy the canonical image_ids file.
        shutil.copyfile(src / f"{split}_image_ids.json",
                        out / f"{split}_image_ids.json")
        # Stats for this split.
        per_image = [len(v.get("caption", [])) for v in out_dict.values()]
        avg = (sum(per_image) / len(per_image)) if per_image else 0
        coverage = (len(ids) - len(missing_from_ml) - len(missing_entirely)) / max(1, len(ids))
        kind = "multilingual" if use_ml else "english-only"
        print(f"\n  {split:5s} ({kind}): "
              f"{len(out_dict):,}/{len(ids):,} ids covered, "
              f"multilingual coverage = {coverage:.1%}, "
              f"avg captions/image = {avg:.1f}")

        # Per-language files `<split>_dict_<lang>.json` for every split,
        # so each language can be trained and evaluated as its own model
        # (we found that mixing all languages into one model under-performs
        # vs per-language training). For val/test we also emit a
        # `<split>_dict_multilingual.json` union for trainers/evals that
        # want to track multilingual fit.
        if split in ("val", "test"):
            union_dict, _, _ = _build_dict_for_split(
                src_dict, ids, multilingual_caps, use_multilingual=True,
            )
            with open(out / f"{split}_dict_multilingual.json", "w") as fh:
                json.dump(union_dict, fh, ensure_ascii=False)

        print(f"  per-language {split} coverage:")
        for lang in args.languages:
            lang_dict, lang_missing = _build_per_lang_dict(
                src_dict, ids, lang_caps[lang],
            )
            lang_path = out / f"{split}_dict_{lang}.json"
            with open(lang_path, "w") as fh:
                json.dump(lang_dict, fh, ensure_ascii=False)
            lang_per_image = [len(v.get("caption", [])) for v in lang_dict.values()]
            lang_avg = (sum(lang_per_image) / len(lang_per_image)) if lang_per_image else 0
            pct = (len(ids) - len(lang_missing)) / max(1, len(ids))
            print(f"    {lang:10s}: {len(lang_dict):,}/{len(ids):,} "
                  f"({pct:.1%}), avg captions/image = {lang_avg:.2f}")

    if failures:
        print("\n========== STRICT COVERAGE CHECK FAILED ==========")
        for f in failures:
            print(f)
        print(
            "\nEvery canonical image_id must be present in the multilingual "
            "dataset for the splits that consume multilingual supervision. "
            "Either re-run with `--multilingual_eval=False` to keep val/test "
            "English-only, or update the canonical *_image_ids.json to drop "
            "uncovered ids.\n"
        )
        raise SystemExit(2)

    # 3. Symlink images and embeds dirs from source.
    if not args.no_symlinks:
        for sub in ("images", "embeds"):
            src_sub = src / sub
            if not src_sub.exists():
                print(f"  skip symlink for missing {src_sub}")
                continue
            link = out / sub
            _make_relative_symlink(src_sub, link)
            tgt = os.readlink(link) if link.is_symlink() else "<not a symlink>"
            print(f"  {sub:7s} → {tgt}")

    print(f"\n✓ Multilingual COCO dataset prepared at {out}")
    print(
        "\nUse with run_ablations_multicaption.sh:"
        f"\n    DATASET={out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out} "
        "sbatch scripts_lumi/run_ablations_multicaption.sh"
    )


if __name__ == "__main__":
    main()
