import argparse
from .trainer import ImageTrainer
from src.inversion_utils import set_seed

def parse_args():
    parser = argparse.ArgumentParser(description="Train an image-to-text generator (inversion attack).")
    parser.add_argument("--image_model", type=str, default="openai/clip-vit-base-patch32", help="Hugging Face image model name.")
    parser.add_argument("--text_model", type=str, default="google/flan-t5-small", help="Hugging Face text decoder model name.")
    parser.add_argument("--model_type", type=str, default="clip", choices=["clip", "align"], help="Type of dual encoder.")
    parser.add_argument("--dataset", type=str, default="data/coco2014captions", help="Base directory for local COCO dataset.")
    parser.add_argument("--train_token_path", type=str, default=None)
    parser.add_argument("--val_token_path", type=str, default=None)
    parser.add_argument("--train_image_dir", type=str, default=None)
    parser.add_argument("--val_image_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/image_inversion", help="Output directory.")
    parser.add_argument("--text_type", type=str, default="caption", choices=["caption", "tokens", "relations"], help="Type of text to use.")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path to pre-trained text-to-text generator checkpoint.")
    parser.add_argument("--freeze_decoder", action="store_true", help="Freeze the decoder for alignment-only training.")
    parser.add_argument("--max_tokens_per_image", type=int, default=None, help="Limit tokens per image.")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_length", type=int, default=32)
    parser.add_argument("--early_stopping_patience", type=int, default=5,
                        help="Stop after this many epochs without val_loss improvement.")
    parser.add_argument("--captions_per_image", type=int, default=1,
                        help="Train on N captions per image. "
                             "1=first caption only (default); "
                             "0=use ALL captions per image (handles 5 or 6+); "
                             "N>1=cap at N.")
    parser.add_argument("--decoder_arch", type=str, default="v1",
                        choices=["v1", "v2"],
                        help="A2 decoder architecture. v1 (default): MLP "
                             "image projection → frozen T5 encoder forward "
                             "→ trainable T5 decoder. v2: skip the T5 "
                             "encoder, feed MLP output directly to the "
                             "decoder via encoder_outputs. v1 and v2 share "
                             "the same state dict but inference must use "
                             "the same arch the model was trained with.")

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
        freeze_decoder=args.freeze_decoder,
        max_tokens_per_image=args.max_tokens_per_image,
        early_stopping_patience=args.early_stopping_patience,
        captions_per_image=args.captions_per_image,
        decoder_arch=args.decoder_arch,
    )
    
    trainer.train()
