import os
import torch
import numpy as np
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AlignProcessor
import evaluate
import wandb


from .model_linear import LinearAlignedGenerator
from .model_v2 import build_image_to_text_generator
from .dataset import create_dataloaders
from src.eval_metrics import (
    get_rouge_scores,
    get_multi_ref_rouge_scores,
    normalize_multiref_for_sacrebleu,
)

class ImageTrainer:
    def __init__(self, 
                 image_model_name, 
                 text_model_name, 
                 train_token_path,
                 val_token_path,
                 train_image_dir,
                 val_image_dir,
                 output_dir,
                 max_length=32,
                 batch_size=8,
                 learning_rate=1e-4,
                 num_epochs=50,
                 model_type="clip",
                 text_type="caption",
                 checkpoint_path=None,
                 alignment_path=None,
                 freeze_decoder=False,
                 freeze_alignment=True,
                 max_tokens_per_image=None,
                 early_stopping_patience=5,
                 captions_per_image=1,
                 decoder_arch="v1"):
        
        from accelerate import Accelerator
        self.accelerator = Accelerator()
        self.device = self.accelerator.device
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        print(
            f"[rank {self.accelerator.process_index}] "
            f"using accelerator device {self.device}",
            flush=True,
        )
        
        self.decoder_arch = decoder_arch or "v1"
        if alignment_path:
            self.model = LinearAlignedGenerator(
                image_model_name, text_model_name, alignment_path,
                max_length, model_type, checkpoint_path,
                freeze_decoder, freeze_alignment, device=self.device
            )
        else:
            self.model = build_image_to_text_generator(
                decoder_arch=self.decoder_arch,
                image_model_name=image_model_name,
                text_model_name=text_model_name,
                max_length=max_length,
                model_type=model_type,
                checkpoint_path=checkpoint_path,
                freeze_decoder=freeze_decoder,
                device=self.device,
            )
            print(f"Built ImageToTextGenerator (decoder_arch={self.decoder_arch})")
        
        if model_type == "clip":
            self.processor = self.model.clip_vit_processor
        elif model_type == "align":
            self.processor = AlignProcessor.from_pretrained(image_model_name)
        
        self.tokenizer = self.model.tokenizer
        self.max_length = max_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.early_stopping_patience = early_stopping_patience
        self.output_dir = output_dir
        self.text_type = text_type
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Datasets & Loaders
        self.train_loader, self.val_loader = create_dataloaders(
            train_path=train_token_path,
            val_path=val_token_path,
            train_image_dir=train_image_dir,
            val_image_dir=val_image_dir,
            text_type=text_type,
            batch_size=batch_size,
            num_workers=4,
            max_tokens_per_image=max_tokens_per_image,
            captions_per_image=captions_per_image,
            val_return_all_references=(text_type == "caption"),
        )

        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate)

        # Prepare everything with Accelerate
        self.model, self.optimizer, self.train_loader, self.val_loader = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.val_loader
        )

        self.rouge_metric = get_rouge_scores
        self.bleu_metric = evaluate.load("sacrebleu")

    def train(self):
        if self.accelerator.is_main_process:
            wandb.init(project="image-to-text-inversion", name=f"{self.accelerator.unwrap_model(self.model).model_type}-to-{self.accelerator.unwrap_model(self.model).decoder_hidden_dim}")

        # ---- Sanity check: print first batch samples ----
        sample_batch = next(iter(self.train_loader))
        if self.accelerator.is_main_process:
            print(f"\n{'='*60}")
            print(f"  Data sanity check (first {min(3, len(sample_batch['texts']))} train samples)")
            print(f"{'='*60}")
            for i, txt in enumerate(sample_batch["texts"][:3]):
                print(f"  [{i}] {txt!r}")
            sample_pv = self.processor(images=sample_batch["images"][:1], return_tensors="pt").pixel_values
            print(f"  pixel_values shape: {sample_pv.shape}, dtype: {sample_pv.dtype}")
            print(f"  batch size: {len(sample_batch['texts'])}, total train batches: {len(self.train_loader)}")
            print(f"{'='*60}\n")
        self.accelerator.wait_for_everyone()

        best_val_loss = float("inf")
        epochs_without_improvement = 0
        
        for epoch in range(self.num_epochs):
            self.model.train()
            epoch_loss = 0.0
            progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.num_epochs}", disable=not self.accelerator.is_main_process)
            
            for batch in progress_bar:
                # Same defensive skip as validate(): avoid crashes when DDP
                # padding produces None / empty batches on some ranks.
                if batch is None:
                    continue
                images = batch.get("images") if isinstance(batch, dict) else None
                if not images:
                    continue

                # Process images, get pixel values.
                pixel_values = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
                
                # Process texts (single string per image)
                captions = batch["texts"]
                text_inputs = self.tokenizer(
                    captions, 
                    padding="max_length", 
                    truncation=True, 
                    max_length=self.max_length, 
                    return_tensors="pt"
                ).to(self.device)
                
                labels = text_inputs["input_ids"].clone()
                labels[labels == self.tokenizer.pad_token_id] = -100
                
                outputs = self.model(pixel_values, labels)
                loss = outputs.loss
                self.optimizer.zero_grad()
                self.accelerator.backward(loss)
                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                
                epoch_loss += loss.item()
                progress_bar.set_postfix({"loss": loss.item()})
            
            epoch_loss_tensor = torch.tensor(epoch_loss, device=self.device)
            epoch_loss_sum = self.accelerator.gather(epoch_loss_tensor).sum().item()
            epoch_batches = len(self.train_loader) * self.accelerator.num_processes
            avg_loss = epoch_loss_sum / max(epoch_batches, 1)
            val_loss, metrics = self.validate()
            
            self.accelerator.wait_for_everyone()
            
            should_stop = False
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                should_stop = epochs_without_improvement >= self.early_stopping_patience

            if self.accelerator.is_main_process:
                print(f"Epoch {epoch+1} - Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")
                print(f"Metrics: {metrics}")

                wandb.log({"epoch": epoch+1, "train_loss": avg_loss, "val_loss": val_loss, **metrics})

                last_path = os.path.join(self.output_dir, "last_model.pt")
                model_state = self.accelerator.unwrap_model(self.model).state_dict()
                torch.save({
                    "epoch": epoch + 1,
                    "decoder_arch": self.decoder_arch,
                    "model_state_dict": model_state,
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_results": metrics,
                }, last_path)
                print(f"Saved last model to {last_path}")

                if improved:
                    best_path = os.path.join(self.output_dir, "best_model.pt")
                    torch.save({
                        "epoch": epoch + 1,
                        "model_state_dict": model_state,
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_loss": val_loss,
                        "val_results": metrics,
                    }, best_path)
                    print(f"Saved best model to {best_path}")
                else:
                    print(
                        "Early stopping patience: "
                        f"{epochs_without_improvement}/{self.early_stopping_patience}"
                    )

                if should_stop:
                    print(
                        "Early stopping triggered after "
                        f"{self.early_stopping_patience} epochs without val_loss improvement."
                    )

            self.accelerator.wait_for_everyone()
            if should_stop:
                break

        if self.accelerator.is_main_process:
            wandb.finish()

    def validate(self):
        self.model.eval()
        val_loss = 0.0
        n_real_batches = 0
        all_preds = []
        all_refs = []
        all_references_list = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating", disable=not self.accelerator.is_main_process):
                # Defensive: under DDP with sparse per-language val data, the
                # sampler can yield None / empty batches on some ranks. Skip
                # them so we don't crash the whole language; numerator and
                # denominator both stay zero on those ranks and gather() still
                # works.
                if batch is None:
                    continue
                images = batch.get("images") if isinstance(batch, dict) else None
                if not images:
                    continue

                # Process images
                pixel_values = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)

                # Process texts
                captions = batch["texts"]
                references = batch.get("references", [[caption] for caption in captions])
                text_inputs = self.tokenizer(
                    captions, 
                    padding="max_length", 
                    truncation=True, 
                    max_length=self.max_length, 
                    return_tensors="pt"
                ).to(self.device)

                labels = text_inputs["input_ids"].clone()
                labels[labels == self.tokenizer.pad_token_id] = -100

                outputs = self.model(pixel_values, labels)
                loss = outputs.loss
                val_loss += loss.item()
                n_real_batches += 1

                generated_ids = self.accelerator.unwrap_model(self.model).generate(pixel_values)

                preds = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

                # Gather across processes
                preds_gathered = self.accelerator.gather_for_metrics(preds)
                refs_gathered = self.accelerator.gather_for_metrics(captions)
                references_gathered = self.accelerator.gather_for_metrics(references)

                all_preds.extend(preds_gathered)
                all_refs.extend(refs_gathered)
                all_references_list.extend(references_gathered)

        # Aggregate val_loss across GPUs. Use the gathered real-batch count as
        # the denominator so ranks that processed 0 real batches don't pull
        # the mean toward zero (and so we don't divide by len(loader) which
        # may include skipped/empty batches).
        loss_sum_tensor = torch.tensor(val_loss, device=self.device)
        n_batches_tensor = torch.tensor(n_real_batches, device=self.device, dtype=torch.float32)
        loss_sum_total = self.accelerator.gather(loss_sum_tensor).sum().item()
        n_batches_total = self.accelerator.gather(n_batches_tensor).sum().item()
        if n_batches_total <= 0:
            if self.accelerator.is_main_process:
                print("[validate] no real batches across ranks — skipping val metrics")
            return float("nan"), {}
        avg_val_loss = loss_sum_total / n_batches_total

        # If gather_for_metrics on some ranks produced empty lists (e.g.
        # because a rank skipped every batch), all_preds may be empty —
        # in which case there are no metrics to compute. Return loss only.
        if not all_preds:
            return avg_val_loss, {}

        # Compute metrics
        bleu = self.bleu_metric.compute(predictions=all_preds, references=all_refs)
        rouge = self.rouge_metric(all_preds, all_refs)
        bleu_multiref = self.bleu_metric.compute(
            predictions=all_preds,
            references=normalize_multiref_for_sacrebleu(all_references_list),
        )
        rouge_multiref = get_multi_ref_rouge_scores(all_preds, all_references_list)

        metrics = {
            "bleu": bleu["score"],
            "rougeL": np.mean(rouge["rougeL_f"]),
            "rouge1": np.mean(rouge["rouge1_f"]),
            "rouge2": np.mean(rouge["rouge2_f"]),
            "bleu_multiref": bleu_multiref["score"],
            "rougeL_multiref": np.mean(rouge_multiref["rougeL_f"]),
            "rouge1_multiref": np.mean(rouge_multiref["rouge1_f"]),
            "rouge2_multiref": np.mean(rouge_multiref["rouge2_f"]),
        }

        if self.accelerator.is_main_process:
            self._print_prediction_showcase(all_preds, all_refs, all_references_list)
        return avg_val_loss, metrics

    def _print_prediction_showcase(self, preds, refs, references_list=None, num_examples=5):
        """Print a few worked (pred, ref) pairs after each validation pass.

        Mirrors trainer_decoder.DecoderFinetuneTrainer._print_prediction_showcase
        — same shape so logs are visually consistent across A1 / A2 training runs.
        """
        n = min(num_examples, len(preds))
        if n == 0:
            return
        print(f"\n{'='*60}")
        print(f"  I2T validation showcase ({n} examples)")
        print(f"{'='*60}")
        for idx, (pred, ref) in enumerate(zip(preds[:n], refs[:n]), start=1):
            print(f"  [{idx}] output   : {pred!r}")
            print(f"      reference: {ref!r}")
            if references_list is not None and idx - 1 < len(references_list):
                refs_for_image = references_list[idx - 1]
                if len(refs_for_image) > 1:
                    print(f"      all refs : {refs_for_image!r}")
        print(f"{'='*60}\n")
