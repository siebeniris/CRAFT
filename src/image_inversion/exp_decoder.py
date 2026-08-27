import argparse
from .trainer_decoder import DecoderFinetuneTrainer
from src.inversion_utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train a text-to-text decoder (T5 autoencoder).")
    parser.add_argument("--model_name", type=str, default="google/flan-t5-small")
    parser.add_argument("--dataset", type=str, default="data/coco2014captions",
                        help="Base directory for the local COCO-format dataset.")
    parser.add_argument("--train_token_path", type=str, default=None)
    parser.add_argument("--val_token_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/decoder_finetuning")
    parser.add_argument("--text_type", type=str, default="caption",
                        choices=["caption", "tokens", "relations"])
    parser.add_argument("--max_length", type=int, default=32)
    parser.add_argument("--train_samples", type=int, default=None)
    parser.add_argument("--val_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--early_stopping_patience", type=int, default=5,
                        help="Stop after this many epochs without val_loss improvement.")
    parser.add_argument("--generation_num_beams", type=int, default=5)
    parser.add_argument("--generation_repetition_penalty", type=float, default=1.2)
    parser.add_argument("--generation_length_penalty", type=float, default=1.0)
    parser.add_argument("--generation_no_repeat_ngram_size", type=int, default=0)
    parser.add_argument("--embedding_rerank", action="store_true",
                        help="Rerank generated candidates by target embedding cosine similarity.")
    parser.add_argument("--rerank_num_candidates", type=int, default=5)
    parser.add_argument("--rerank_similarity_weight", type=float, default=1.0)
    parser.add_argument("--rerank_likelihood_weight", type=float, default=0.05)
    parser.add_argument("--wandb_run_name", type=str, default="decoder_finetuning")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--captions_per_image", type=int, default=1,
                        help="Train on N captions per image. "
                             "1=first caption only (default); "
                             "0=use ALL captions per image (handles 5 or 6+); "
                             "N>1=cap at N.")

    args = parser.parse_args()
    if args.train_token_path is None:
        args.train_token_path = f"{args.dataset}/train_dict.json"
    if args.val_token_path is None:
        args.val_token_path = f"{args.dataset}/val_dict.json"
    return args


if __name__ == "__main__":
    args = parse_args()
    set_seed(42)

    trainer = DecoderFinetuneTrainer(
        model_name=args.model_name,
        train_token_path=args.train_token_path,
        val_token_path=args.val_token_path,
        output_dir=args.output_dir,
        text_type=args.text_type,
        max_length=args.max_length,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_epochs=args.num_epochs,
        early_stopping_patience=args.early_stopping_patience,
        generation_num_beams=args.generation_num_beams,
        generation_repetition_penalty=args.generation_repetition_penalty,
        generation_length_penalty=args.generation_length_penalty,
        generation_no_repeat_ngram_size=args.generation_no_repeat_ngram_size,
        embedding_rerank=args.embedding_rerank,
        rerank_num_candidates=args.rerank_num_candidates,
        rerank_similarity_weight=args.rerank_similarity_weight,
        rerank_likelihood_weight=args.rerank_likelihood_weight,
        wandb_run_name=args.wandb_run_name,
        checkpoint_path=args.checkpoint_path,
        captions_per_image=args.captions_per_image,
    )
    trainer.train()
