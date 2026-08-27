import argparse
from .trainer import ImageTrainer
from src.inversion_utils import set_seed

def parse_args():
    parser = argparse.ArgumentParser(description="Train a linear-aligned image-to-text generator.")
    parser.add_argument("--image_model", type=str, default="openai/clip-vit-base-patch32", help="Hugging Face image model name.")
    parser.add_argument("--text_model", type=str, default="google/flan-t5-small", help="Hugging Face text decoder model name.")
    parser.add_argument("--model_type", type=str, default="clip", choices=["clip", "align"], help="Type of dual encoder.")
    parser.add_argument("--dataset", type=str, default="data/coco2014captions", help="Base directory for local COCO dataset.")
    parser.add_argument("--train_token_path", type=str, default=None)
    parser.add_argument("--val_token_path", type=str, default=None)
    parser.add_argument("--train_image_dir", type=str, default=None)
    parser.add_argument("--val_image_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/image_inversion_linear", help="Output directory.")
    parser.add_argument("--text_type", type=str, default="caption", choices=["caption", "tokens", "relations"], help="Type of text to use.")
    parser.add_argument("--alignment_path", type=str, required=True, help="Path to pre-computed alignment matrix W.")
    parser.add_argument("--freeze_alignment", action="store_true", default=True, help="Freeze the linear alignment layer.")
    parser.add_argument("--unfreeze_alignment", action="store_false", dest="freeze_alignment", help="Unfreeze the linear alignment layer.")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path to pre-trained text-to-text generator checkpoint.")
    parser.add_argument("--freeze_decoder", action="store_true", help="Freeze the decoder for alignment-only training.")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_length", type=int, default=32)
    parser.add_argument("--max_tokens_per_image", type=int, default=None)
    
    args = parser.parse_args()
    
    # Derivation logic
    if args.train_token_path is None:
        args.train_token_path = f"{args.dataset}/train_dict.json"
    if args.val_token_path is None:
        args.val_token_path = f"{args.dataset}/val_dict.json"
    if args.train_image_dir is None:
        args.train_image_dir = f"{args.dataset}/images"
    if args.val_image_dir is None:
        args.val_image_dir = f"{args.dataset}/images"
        
    return args

if __name__ == "__main__":
    args = parse_args()
    set_seed(42)
    
    trainer = ImageTrainer(
        image_model_name=args.image_model,
        text_model_name=args.text_model,
        train_token_path=args.train_token_path,
        val_token_path=args.val_token_path,
        train_image_dir=args.train_image_dir,
        val_image_dir=args.val_image_dir,
        output_dir=args.output_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        model_type=args.model_type,
        text_type=args.text_type,
        checkpoint_path=args.checkpoint_path,
        alignment_path=args.alignment_path,
        freeze_decoder=args.freeze_decoder,
        freeze_alignment=args.freeze_alignment,
        max_tokens_per_image=args.max_tokens_per_image
    )
    
    trainer.train()
