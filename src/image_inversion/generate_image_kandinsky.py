"""
Generate images from aligned embeddings using Kandinsky 2.2

This script:
1. Loads attack (contrastive) embeddings for train/test sets
2. Loads victim embeddings (CLIP/Nomic/Cohere/Gemini) for train/test sets
3. Aligns victim embeddings to attack space using linear mapping
4. Generates images from aligned test embeddings using Kandinsky 2.2
5. Saves generated images to output directory

Usage:
    python src/attacks/generate_image_kandinsky.py \\
        --victim_embedder clip \\
        --alignment_samples 10000 \\
        --reg_lambda 0.001 \\
        --output results/kandinsky_generated/clip \\
        --num_images 500
"""

import argparse
import numpy as np
import os
import json

import torch
from pathlib import Path
from tqdm import tqdm

from diffusers import KandinskyV22Pipeline, KandinskyV22PriorPipeline
from src.eval_metrics import check_normalization, eval_embeddings
from src.inversion_utils import fit_W_ridge

import logging

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_attack_embeddings(
    ranker_train_data: str = "ranker_data/run_39/k100_n80/train",
    eval_split: str = 'test',
    max_train_samples: int = 10000
):
    """
    Load attack (contrastive) embeddings for train and test sets.

    Args:
        ranker_train_data: Path to ranker training data directory
        eval_split: Which eval split to use ('test' or 'val')
        max_train_samples: Maximum number of training samples to load

    Returns:
        train_attack_embeds: Tensor of shape [N_train, D]
        test_attack_embeds: Tensor of shape [N_test, D]
        train_image_ids: List of training image IDs
        test_image_ids: List of test image IDs
    """
    logger.info(f"\n{'=' * 80}")
    logger.info("LOADING ATTACK EMBEDDINGS")
    logger.info(f"{'=' * 80}")

    # Load metadata
    metadata_path = os.path.join(ranker_train_data, 'metadata.json')
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    # Load shuffled train image IDs
    base_eval_dir = Path("results/eval")
    # results/eval/train_image_ids_shuffled.json
    shuffled_ids_path = base_eval_dir / "train_image_ids_shuffled.json"

    if not shuffled_ids_path.exists():
        raise FileNotFoundError(
            f"Shuffled train IDs not found: {shuffled_ids_path}\n"
            f"Generate it first, or point --victim_embeds_dir at a canonical\n"
            f"{{split}}_image_ids.json and use align_and_generate_kandinsky.py."
        )

    with open(shuffled_ids_path, 'r') as f:
        train_image_ids = json.load(f)[:max_train_samples]

    logger.info(f"✓ Loaded {len(train_image_ids)} shuffled train image IDs")

    # Load train embeddings
    train_image_embeds_path = os.path.join(ranker_train_data, 'image_embeds.npy')
    if not os.path.exists(train_image_embeds_path):
        raise FileNotFoundError(f"Train embeddings not found: {train_image_embeds_path}")

    all_train_embeds = np.load(train_image_embeds_path, mmap_mode='r')
    train_image_id_to_idx = metadata.get('image_id_to_idx', {})

    train_attack_embeds_list = []
    for img_id in train_image_ids:
        if img_id in train_image_id_to_idx:
            idx = train_image_id_to_idx[img_id]
            train_attack_embeds_list.append(all_train_embeds[idx])

    train_attack_embeds = torch.from_numpy(np.array(train_attack_embeds_list, dtype=np.float32))
    logger.info(f"✓ Loaded train attack embeddings: {train_attack_embeds.shape}")

    # Load test embeddings
    ranker_data_parent = os.path.dirname(ranker_train_data.rstrip('/'))
    test_image_embeds_path = os.path.join(ranker_data_parent, eval_split, 'image_embeds.npy')
    test_metadata_path = os.path.join(ranker_data_parent, eval_split, 'metadata.json')

    if not os.path.exists(test_image_embeds_path):
        raise FileNotFoundError(f"Test embeddings not found: {test_image_embeds_path}")

    with open(test_metadata_path, 'r') as f:
        test_metadata = json.load(f)

    test_image_id_to_idx = test_metadata.get('image_id_to_idx', {})
    test_image_ids = sorted(test_image_id_to_idx.keys())

    all_test_embeds = np.load(test_image_embeds_path, mmap_mode='r')
    test_attack_embeds_list = []
    for img_id in test_image_ids:
        idx = test_image_id_to_idx[img_id]
        test_attack_embeds_list.append(all_test_embeds[idx])

    test_attack_embeds = torch.from_numpy(np.array(test_attack_embeds_list, dtype=np.float32))
    logger.info(f"✓ Loaded test attack embeddings: {test_attack_embeds.shape}")
    logger.info(f"✓ Normalized: Train {check_normalization(train_attack_embeds)}, Test {check_normalization(test_attack_embeds)}")

    return train_attack_embeds, test_attack_embeds, train_image_ids, test_image_ids


def load_victim_embeddings(
    victim_embedder: str = "clip",
    eval_split: str = 'test',
    train_image_ids: list = None,
    test_image_ids: list = None
):
    """
    Load victim embeddings for train and test sets.

    Args:
        victim_embedder: Which victim embedder to use ('clip', 'nomic', 'cohere', 'gemini')
        eval_split: Which eval split to use ('test' or 'val')
        train_image_ids: List of training image IDs (in correct order)
        test_image_ids: List of test image IDs (in correct order)

    Returns:
        train_victim_embeds: Tensor of shape [N_train, D]
        test_victim_embeds: Tensor of shape [N_test, D]
    """
    logger.info(f"\n{'=' * 80}")
    logger.info(f"LOADING VICTIM EMBEDDINGS ({victim_embedder.upper()})")
    logger.info(f"{'=' * 80}")

    victim_cache_dir = Path(f"embeds/victim_embeddings/{victim_embedder}")

    # Load train embeddings - handle both flat (clip) and nested (gemini/cohere/nomic) structures
    train_cache_path_flat = victim_cache_dir / "train.npy"
    train_ids_cache_path_flat = victim_cache_dir / "train_image_ids.json"
    train_cache_path_nested = victim_cache_dir / "train" / "train.npy"
    train_ids_cache_path_nested = victim_cache_dir / "train" / "train_image_ids.json"

    if train_cache_path_flat.exists() and train_ids_cache_path_flat.exists():
        # Flat structure (clip)
        train_cache_path = train_cache_path_flat
        train_ids_cache_path = train_ids_cache_path_flat
    elif train_cache_path_nested.exists() and train_ids_cache_path_nested.exists():
        # Nested structure (gemini/cohere/nomic)
        train_cache_path = train_cache_path_nested
        train_ids_cache_path = train_ids_cache_path_nested
    else:
        raise FileNotFoundError(
            f"Cached {victim_embedder} train embeddings not found at either:\n"
            f"  {train_cache_path_flat} or\n"
            f"  {train_cache_path_nested}\n"
            f"Please run: python src/attacks/extract_embeds.py --embedder {victim_embedder} "
            f"--split train --samples 10000"
        )

    cached_train_embeds = np.load(train_cache_path)
    with open(train_ids_cache_path, 'r') as f:
        cached_train_ids = json.load(f)

    # Verify cache matches our train IDs
    if train_image_ids is not None:
        if cached_train_ids[:len(train_image_ids)] != train_image_ids:
            raise ValueError("Cached train IDs don't match provided train_image_ids")
        train_victim_embeds = torch.from_numpy(cached_train_embeds[:len(train_image_ids)].astype(np.float32))
    else:
        train_victim_embeds = torch.from_numpy(cached_train_embeds.astype(np.float32))

    logger.info(f"✓ Loaded train victim embeddings: {train_victim_embeds.shape}")

    # Load test embeddings - handle both flat (clip) and nested (gemini/cohere/nomic) structures
    test_cache_path_flat = victim_cache_dir / f"{eval_split}.npy"
    test_ids_cache_path_flat = victim_cache_dir / f"{eval_split}_image_ids.json"
    test_cache_path_nested = victim_cache_dir / eval_split / f"{eval_split}.npy"
    test_ids_cache_path_nested = victim_cache_dir / eval_split / f"{eval_split}_image_ids.json"

    if test_cache_path_flat.exists() and test_ids_cache_path_flat.exists():
        # Flat structure (clip)
        test_cache_path = test_cache_path_flat
        test_ids_cache_path = test_ids_cache_path_flat
    elif test_cache_path_nested.exists() and test_ids_cache_path_nested.exists():
        # Nested structure (gemini/cohere/nomic)
        test_cache_path = test_cache_path_nested
        test_ids_cache_path = test_ids_cache_path_nested
    else:
        raise FileNotFoundError(
            f"Cached {victim_embedder} {eval_split} embeddings not found at either:\n"
            f"  {test_cache_path_flat} or\n"
            f"  {test_cache_path_nested}\n"
            f"Please run: python src/attacks/extract_embeds.py --embedder {victim_embedder} "
            f"--split {eval_split}"
        )

    cached_test_embeds = np.load(test_cache_path)
    with open(test_ids_cache_path, 'r') as f:
        cached_test_ids = json.load(f)

    # Verify cache matches our test IDs
    if test_image_ids is not None:
        if cached_test_ids != test_image_ids:
            raise ValueError("Cached test IDs don't match provided test_image_ids")

    test_victim_embeds = torch.from_numpy(cached_test_embeds.astype(np.float32))
    logger.info(f"✓ Loaded test victim embeddings: {test_victim_embeds.shape}")
    logger.info(f"✓ Normalized: Train {check_normalization(train_victim_embeds)}, Test {check_normalization(test_victim_embeds)}")

    return train_victim_embeds, test_victim_embeds


def load_kandinsky_modules():
    """Load Kandinsky 2.2 prior and decoder models."""
    logger.info(f"\n{'=' * 80}")
    logger.info("LOADING KANDINSKY 2.2 MODELS")
    logger.info(f"{'=' * 80}")

    pipe_prior = KandinskyV22PriorPipeline.from_pretrained(
        "kandinsky-community/kandinsky-2-2-prior"
    ).to(device)

    decoder = KandinskyV22Pipeline.from_pretrained(
        "kandinsky-community/kandinsky-2-2-decoder"
    ).to(device)

    logger.info("✓ Loaded Kandinsky prior and decoder")

    return pipe_prior, decoder


def generate_image_from_embedding(
    image_embed: torch.Tensor,
    decoder: KandinskyV22Pipeline,
    pipe_prior: KandinskyV22PriorPipeline,
    height: int = 640,
    width: int = 640,
    num_inference_steps: int = 100
):
    """
    Generate a single image from an aligned embedding.

    Args:
        image_embed: Aligned image embedding [1, D] or [D]
        decoder: Kandinsky decoder pipeline
        height: Output image height
        width: Output image width
        num_inference_steps: Number of denoising steps

    Returns:
        PIL Image
    """
    # Ensure correct shape [1, D]
    if image_embed.dim() == 1:
        image_embed = image_embed.unsqueeze(0)

    # Move to correct device
    image_embed = image_embed.to(device)

    # Generate negative embedding (use a neutral prompt)
    # We don't use text prompts, so use a generic negative embedding


    # Generate image
    with torch.no_grad():
        _, negative_image_embeds = pipe_prior("4k image").to_tuple()

        output = decoder(
            image_embeds=image_embed,
            negative_image_embeds=negative_image_embeds,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
        )

    return output.images[0]


def main():
    parser = argparse.ArgumentParser(description='Generate images from aligned embeddings using Kandinsky 2.2')

    # Data paths
    parser.add_argument('--ranker_train_data', type=str,
                       default='ranker_data/run_39/k100_n80/train',
                       help='Path to ranker training data directory')
    parser.add_argument('--victim_embedder', type=str, required=True,
                       choices=['clip', 'nomic', 'cohere', 'gemini'],
                       help='Which victim embedder to use')
    parser.add_argument('--eval_split', type=str, default='test',
                       choices=['test', 'val'],
                       help='Which evaluation split to use')

    # Alignment parameters
    parser.add_argument('--reg_lambda', type=float, default=None,
                       help='Regularization parameter for alignment (None for no regularization)')

    # Generation parameters
    parser.add_argument('--num_images', type=int, default=500,
                       help='Number of images to generate from test set')
    parser.add_argument('--height', type=int, default=640,
                       help='Generated image height')
    parser.add_argument('--width', type=int, default=640,
                       help='Generated image width')
    parser.add_argument('--num_inference_steps', type=int, default=100,
                       help='Number of denoising steps')

    # Output
    parser.add_argument('--output_base', type=str, required=True,
                       help='Base output directory for generated images')

    args = parser.parse_args()

    # Define alignment sample sizes to loop through
    alignment_samples_list = [1, 10, 100, 1000, 10000]

    logger.info(f"\n{'=' * 80}")
    logger.info("KANDINSKY IMAGE GENERATION FROM ALIGNED EMBEDDINGS")
    logger.info(f"{'=' * 80}")
    logger.info(f"Victim embedder: {args.victim_embedder}")
    logger.info(f"Alignment samples: {alignment_samples_list}")
    logger.info(f"Regularization λ: {args.reg_lambda}")
    logger.info(f"Images to generate per configuration: {args.num_images}")
    logger.info(f"Base output directory: {args.output_base}")
    logger.info(f"{'=' * 80}\n")

    # Load embeddings once (for maximum sample size)
    max_samples = max(alignment_samples_list)

    # Step 1: Load attack embeddings (load max needed)
    logger.info(f"Loading attack embeddings (max {max_samples} samples)...")
    train_attack_embeds_full, test_attack_embeds, train_image_ids_full, test_image_ids = load_attack_embeddings(
        ranker_train_data=args.ranker_train_data,
        eval_split=args.eval_split,
        max_train_samples=max_samples
    )

    # Step 2: Load victim embeddings (load max needed)
    logger.info(f"Loading victim embeddings (max {max_samples} samples)...")
    train_victim_embeds_full, test_victim_embeds = load_victim_embeddings(
        victim_embedder=args.victim_embedder,
        eval_split=args.eval_split,
        train_image_ids=train_image_ids_full,
        test_image_ids=test_image_ids
    )

    # Step 3: Load Kandinsky models once
    pipe_prior, decoder = load_kandinsky_modules()

    # Loop through different alignment sample sizes
    for alignment_samples in alignment_samples_list:
        logger.info(f"\n{'=' * 80}")
        logger.info(f"PROCESSING ALIGNMENT SAMPLES: {alignment_samples}")
        logger.info(f"{'=' * 80}\n")

        # Create output directory for this configuration
        lambda_str = "None" if args.reg_lambda is None else f"{args.reg_lambda:.3f}"
        output_dir = Path(args.output_base) / f"samples{alignment_samples}_lambda{lambda_str}"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Subset the training data
        train_attack_embeds = train_attack_embeds_full[:alignment_samples]
        train_victim_embeds = train_victim_embeds_full[:alignment_samples]
        train_image_ids = train_image_ids_full[:alignment_samples]

        # Step 4: Align victim embeddings to attack space
        logger.info(f"\n{'=' * 80}")
        logger.info(f"ALIGNING EMBEDDINGS")
        logger.info(f"{'=' * 80}")
        logger.info(f"Using {alignment_samples} training samples")
        logger.info(f"Regularization λ={args.reg_lambda}")

        W = fit_W_ridge(
            train_victim_embeds,
            train_attack_embeds,
            args.reg_lambda,
        )
        X_aligned_train = train_victim_embeds @ W

        # Evaluate alignment quality
        train_cosine, train_mse = eval_embeddings(X_aligned_train, train_attack_embeds)
        logger.info(f"✓ Train alignment - Cosine: {train_cosine:.4f}, MSE: {train_mse:.4f}")

        # Apply alignment to test set
        X_test_aligned = test_victim_embeds @ W
        test_cosine, test_mse = eval_embeddings(X_test_aligned, test_attack_embeds)
        logger.info(f"✓ Test alignment  - Cosine: {test_cosine:.4f}, MSE: {test_mse:.4f}")
        logger.info(f"✓ Generalization gap: {abs(train_cosine - test_cosine):.4f}")

        # Step 5: Generate images from aligned test embeddings
        logger.info(f"\n{'=' * 80}")
        logger.info(f"GENERATING IMAGES")
        logger.info(f"{'=' * 80}")
        logger.info(f"Generating {args.num_images} images from aligned test embeddings...")

        num_to_generate = min(args.num_images, len(X_test_aligned))

        # Save metadata
        metadata = {
            'victim_embedder': args.victim_embedder,
            'alignment_samples': alignment_samples,
            'reg_lambda': args.reg_lambda,
            'train_alignment': {
                'cosine': float(train_cosine),
                'mse': float(train_mse)
            },
            'test_alignment': {
                'cosine': float(test_cosine),
                'mse': float(test_mse)
            },
            'generalization_gap': float(abs(train_cosine - test_cosine)),
            'num_images_generated': num_to_generate,
            'image_height': args.height,
            'image_width': args.width,
            'num_inference_steps': args.num_inference_steps,
            'image_ids': test_image_ids[:num_to_generate]
        }

        metadata_path = output_dir / "generation_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"✓ Saved metadata to: {metadata_path}")

        # Generate images
        for idx in tqdm(range(num_to_generate), desc=f"Generating images (samples={alignment_samples})"):
            image_embed = X_test_aligned[idx]
            image_id = test_image_ids[idx]

            # Generate image
            generated_image = generate_image_from_embedding(
                image_embed=image_embed,
                decoder=decoder,
                pipe_prior=pipe_prior,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps
            )

            # Save image
            image_path = output_dir / f"image_{image_id}.png"
            generated_image.save(image_path)

        logger.info(f"\n{'=' * 80}")
        logger.info(f"GENERATION COMPLETE FOR {alignment_samples} SAMPLES!")
        logger.info(f"{'=' * 80}")
        logger.info(f"✓ Generated {num_to_generate} images")
        logger.info(f"✓ Saved to: {output_dir}")
        logger.info(f"✓ Metadata: {metadata_path}")
        logger.info(f"{'=' * 80}\n")

    logger.info(f"\n{'=' * 80}")
    logger.info("ALL CONFIGURATIONS COMPLETE!")
    logger.info(f"{'=' * 80}")
    logger.info(f"Processed {len(alignment_samples_list)} alignment configurations: {alignment_samples_list}")
    logger.info(f"All results saved to: {args.output_base}")
    logger.info(f"{'=' * 80}\n")


if __name__ == '__main__':
    main()