import os
import json
import torch
import numpy as np
from torch.optim import AdamW
from tqdm import tqdm
import evaluate
import wandb

from .decoder_finetune import DecoderFinetuneModel
from .text_dataset import create_caption_dataloaders
from src.eval_metrics import get_rouge_scores


class DecoderFinetuneTrainer:
    def __init__(self,
                 model_name: str,
                 train_token_path: str,
                 val_token_path: str,
                 output_dir: str,
                 text_type: str = "caption",
                 max_length: int = 32,
                 train_samples: int = None,
                 val_samples: int = None,
                 batch_size: int = 64,
                 learning_rate: float = 1e-4,
                 weight_decay: float = 1e-5,
                 num_epochs: int = 50,
                 early_stopping_patience: int = 5,
                 generation_num_beams: int = 5,
                 generation_repetition_penalty: float = 1.2,
                 generation_length_penalty: float = 1.0,
                 generation_no_repeat_ngram_size: int = 0,
                 embedding_rerank: bool = False,
                 rerank_num_candidates: int = 5,
                 rerank_similarity_weight: float = 1.0,
                 rerank_likelihood_weight: float = 0.05,
                 wandb_run_name: str = "decoder_finetuning",
                 checkpoint_path: str = None,
                 captions_per_image: int = 1):

        self.args = {
            "model_name": model_name,
            "train_token_path": train_token_path,
            "val_token_path": val_token_path,
            "output_dir": output_dir,
            "text_type": text_type,
            "max_length": max_length,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "num_epochs": num_epochs,
            "early_stopping_patience": early_stopping_patience,
            "generation_num_beams": generation_num_beams,
            "generation_repetition_penalty": generation_repetition_penalty,
            "generation_length_penalty": generation_length_penalty,
            "generation_no_repeat_ngram_size": generation_no_repeat_ngram_size,
            "embedding_rerank": embedding_rerank,
            "rerank_num_candidates": rerank_num_candidates,
            "rerank_similarity_weight": rerank_similarity_weight,
            "rerank_likelihood_weight": rerank_likelihood_weight,
            "captions_per_image": captions_per_image,
        }

        self.max_length = max_length
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.early_stopping_patience = early_stopping_patience
        self.generation_num_beams = generation_num_beams
        self.generation_repetition_penalty = generation_repetition_penalty
        self.generation_length_penalty = generation_length_penalty
        self.generation_no_repeat_ngram_size = generation_no_repeat_ngram_size
        self.embedding_rerank = embedding_rerank
        self.rerank_num_candidates = rerank_num_candidates
        self.rerank_similarity_weight = rerank_similarity_weight
        self.rerank_likelihood_weight = rerank_likelihood_weight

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

        self.model = DecoderFinetuneModel(model_name, max_length, device=self.device)
        self.tokenizer = self.model.tokenizer
        self.encoder = self.model.encoder_decoder.encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder.eval()

        self.output_dir = os.path.join(
            output_dir,
            model_name.replace("/", "_"),
            f"max{max_length}_bs{batch_size}_lr{learning_rate}_wd{weight_decay}_ep{num_epochs}",
        )
        os.makedirs(self.output_dir, exist_ok=True)

        self.train_loader, self.val_loader = create_caption_dataloaders(
            train_path=train_token_path,
            val_path=val_token_path,
            tokenizer=self.tokenizer,
            encoder=self.encoder,
            device=self.device,
            text_type=text_type,
            batch_size=batch_size,
            max_length=max_length,
            train_samples=train_samples,
            val_samples=val_samples,
            captions_per_image=captions_per_image,
        )

        self.optimizer = AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        self.rouge_metric = get_rouge_scores
        self.bleu_metric = evaluate.load("sacrebleu")

        self.best_val_loss = float("inf")
        self.start_epoch = 0
        
        self.model, self.optimizer, self.train_loader, self.val_loader = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.val_loader
        )

        if checkpoint_path:
            self._load_checkpoint(checkpoint_path)

        if self.accelerator.is_main_process:
            self.wandb_project = model_name.replace("/", "_") + "_" + wandb_run_name
            wandb.init(project=self.wandb_project, name=wandb_run_name, config=self.args)

    def _to_device(self, batch):
        return {
            "hidden_states": batch["hidden_states"].to(self.device),
            "attention_mask": batch["attention_mask"].to(self.device),
            "labels": batch["labels"].to(self.device),
        }

    def train(self):
        # ---- Sanity check: print first batch samples ----
        sample_batch = next(iter(self.train_loader))
        if self.accelerator.is_main_process:
            print(f"\n{'='*60}")
            print(f"  Data sanity check (first {min(3, len(sample_batch['text']))} train samples)")
            print(f"{'='*60}")
            for i, txt in enumerate(sample_batch["text"][:3]):
                print(f"  [{i}] {txt!r}")
            hs = sample_batch['hidden_states']
            print(f"  hidden_states shape: {hs.shape}, dtype: {hs.dtype}")
            print(f"  hidden_states min={hs.min().item():.4f}, max={hs.max().item():.4f}, "
                  f"mean={hs.mean().item():.4f}, has_nan={torch.isnan(hs).any().item()}")
            lab = sample_batch['labels']
            print(f"  labels shape: {lab.shape}, min={lab.min().item()}, max={lab.max().item()}")
            print(f"  batch size: {len(sample_batch['text'])}, total train batches: {len(self.train_loader)}")

            # Print model parameter dtypes
            for name, p in self.accelerator.unwrap_model(self.model).named_parameters():
                if p.requires_grad:
                    print(f"  param {name}: dtype={p.dtype}, shape={p.shape}, "
                          f"has_nan={torch.isnan(p).any().item()}")
                    break  # just first param
            print(f"  device: {self.device}")
            print(f"{'='*60}\n")
        self.accelerator.wait_for_everyone()


        try:
            epochs_without_improvement = 0
            for epoch in range(self.start_epoch, self.num_epochs):
                self.model.train()
                self.encoder.eval()
                epoch_loss = 0.0
                progress = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.num_epochs}", disable=not self.accelerator.is_main_process)

                for step, batch in enumerate(progress):
                    inputs = self._to_device(batch)

                    # Debug first 3 steps of first epoch
                    if epoch == self.start_epoch and step < 3 and self.accelerator.is_main_process:
                        hs = inputs["hidden_states"]
                        lab = inputs["labels"]
                        print(f"\n  [step {step}] hidden_states: shape={hs.shape}, dtype={hs.dtype}, "
                              f"min={hs.min().item():.4f}, max={hs.max().item():.4f}, "
                              f"nan={torch.isnan(hs).any().item()}")
                        print(f"  [step {step}] labels: shape={lab.shape}, "
                              f"min={lab.min().item()}, max={lab.max().item()}")

                    outputs = self.model(inputs)
                    loss = outputs.loss
                    if not torch.isfinite(loss):
                        if self.accelerator.is_main_process:
                            self._report_nonfinite("train", epoch + 1, step, inputs, outputs)
                        raise FloatingPointError(
                            f"Non-finite train loss at epoch {epoch + 1}, step {step}: "
                            f"{loss.item()}"
                        )

                    if epoch == self.start_epoch and step < 3 and self.accelerator.is_main_process:
                        logits = outputs.logits
                        print(f"  [step {step}] logits: shape={logits.shape}, dtype={logits.dtype}, "
                              f"min={logits.min().item():.4f}, max={logits.max().item():.4f}, "
                              f"nan={torch.isnan(logits).any().item()}")
                        print(f"  [step {step}] loss={loss.item()}, nan={torch.isnan(loss).item()}")

                    self.optimizer.zero_grad()
                    self.accelerator.backward(loss)

                    if self.accelerator.sync_gradients:
                        grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        if not torch.isfinite(grad_norm):
                            raise FloatingPointError(
                                f"Non-finite grad norm at epoch {epoch + 1}, step {step}: "
                                f"{grad_norm.item()}"
                            )
                        if epoch == self.start_epoch and step < 3 and self.accelerator.is_main_process:
                            print(f"  [step {step}] grad_norm={grad_norm.item():.4f}")

                    self.optimizer.step()

                    epoch_loss += loss.item()
                    progress.set_postfix({"loss": loss.item()})

                epoch_loss_tensor = torch.tensor(epoch_loss, device=self.device)
                epoch_loss_sum = self.accelerator.gather(epoch_loss_tensor).sum().item()
                epoch_batches = len(self.train_loader) * self.accelerator.num_processes
                avg_loss = epoch_loss_sum / max(epoch_batches, 1)
                val_loss, gen_metrics = self.validate()
                
                self.accelerator.wait_for_everyone()

                improved = val_loss < self.best_val_loss
                if improved:
                    self.best_val_loss = val_loss
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                should_stop = epochs_without_improvement >= self.early_stopping_patience

                if self.accelerator.is_main_process:
                    print(f"Epoch {epoch + 1} | train_loss={avg_loss:.4f} val_loss={val_loss:.4f}")
                    print(gen_metrics)

                    wandb.log({"epoch": epoch + 1, "train_loss": avg_loss,
                               "val_loss": val_loss, **gen_metrics})

                    self._save_checkpoints(val_loss, gen_metrics, epoch + 1, is_best=improved)
                    if not improved:
                        print(
                            "Early stopping patience: "
                            f"{epochs_without_improvement}/{self.early_stopping_patience}"
                        )

                    if should_stop:
                        print("Early stopping triggered")

                self.accelerator.wait_for_everyone()
                if should_stop:
                    if self.accelerator.is_main_process:
                        print("Stopping all ranks")
                    break
        finally:
            if self.accelerator.is_main_process:
                wandb.finish()

    def validate(self):
        self.model.eval()
        val_loss = 0.0
        all_preds, all_refs = [], []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation", disable=not self.accelerator.is_main_process):
                inputs = self._to_device(batch)
                outputs = self.model(inputs)
                loss = outputs.loss
                if not torch.isfinite(loss):
                    if self.accelerator.is_main_process:
                        self._report_nonfinite("validation", -1, -1, inputs, outputs)
                    raise FloatingPointError(
                        f"Non-finite validation loss: {loss.item()}"
                    )
                val_loss += loss.item()

                model_to_use = self.accelerator.unwrap_model(self.model)
                generated = model_to_use.generate(
                    inputs,
                    num_beams=self.generation_num_beams,
                    repetition_penalty=self.generation_repetition_penalty,
                    length_penalty=self.generation_length_penalty,
                    no_repeat_ngram_size=self.generation_no_repeat_ngram_size,
                    embedding_rerank=self.embedding_rerank,
                    rerank_num_candidates=self.rerank_num_candidates,
                    rerank_similarity_weight=self.rerank_similarity_weight,
                    rerank_likelihood_weight=self.rerank_likelihood_weight,
                )
                preds = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
                preds = [p.strip() for p in preds]
                
                preds_gathered = self.accelerator.gather_for_metrics(preds)
                refs_gathered = self.accelerator.gather_for_metrics(batch["text"])
                
                all_preds += preds_gathered
                all_refs += refs_gathered

        val_loss_tensor = torch.tensor(val_loss, device=self.device)
        val_loss_gathered = self.accelerator.gather(val_loss_tensor).mean().item()
        avg_val_loss = val_loss_gathered / len(self.val_loader)

        gen_metrics = self._eval_texts(all_preds, all_refs)
        if self.accelerator.is_main_process:
            self._print_prediction_showcase(all_preds, all_refs)
        return avg_val_loss, gen_metrics

    def _print_prediction_showcase(self, preds, refs, num_examples=5):
        print(f"\n{'='*60}")
        print(f"  Decoder validation showcase ({min(num_examples, len(preds))} examples)")
        print(f"{'='*60}")
        for idx, (pred, ref) in enumerate(zip(preds[:num_examples], refs[:num_examples]), start=1):
            print(f"  [{idx}] output   : {pred!r}")
            print(f"      reference: {ref!r}")
        print(f"{'='*60}\n")

    def _report_nonfinite(self, phase, epoch, step, inputs, outputs):
        hidden_states = inputs["hidden_states"]
        labels = inputs["labels"]
        logits = outputs.logits
        print(f"\nNon-finite {phase} loss detected at epoch={epoch}, step={step}")
        print(
            "  hidden_states: "
            f"dtype={hidden_states.dtype}, "
            f"finite={torch.isfinite(hidden_states).all().item()}, "
            f"min={hidden_states.nan_to_num().min().item():.6f}, "
            f"max={hidden_states.nan_to_num().max().item():.6f}"
        )
        print(
            "  labels: "
            f"finite={torch.isfinite(labels.float()).all().item()}, "
            f"min={labels.min().item()}, max={labels.max().item()}"
        )
        print(
            "  logits: "
            f"dtype={logits.dtype}, "
            f"finite={torch.isfinite(logits).all().item()}, "
            f"min={logits.nan_to_num().min().item():.6f}, "
            f"max={logits.nan_to_num().max().item():.6f}"
        )

    def _eval_texts(self, preds, refs):
        bleu = self.bleu_metric.compute(predictions=preds, references=refs)
        rouge = self.rouge_metric(preds, refs)
        rouge_mean = {k: float(np.mean(v)) for k, v in rouge.items()}
        exact = float(np.mean(np.array(preds) == np.array(refs)))
        return {
            "bleu": round(bleu["score"], 2),
            "rougeL": round(rouge_mean["rougeL_f"], 4),
            "rouge1": round(rouge_mean["rouge1_f"], 4),
            "rouge2": round(rouge_mean["rouge2_f"], 4),
            "exact_match": round(exact, 4),
        }

    def _checkpoint_payload(self, val_loss, val_results, epoch):
        model_state = self.accelerator.unwrap_model(self.model).state_dict()
        return {
            "epoch": epoch,
            "model_state_dict": model_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "val_results": val_results,
            "training_args": self.args,
        }

    def _save_checkpoints(self, val_loss, val_results, epoch, is_best=None):
        payload = self._checkpoint_payload(val_loss, val_results, epoch)
        last_path = os.path.join(self.output_dir, "last_model.pt")
        torch.save(payload, last_path)
        self._remove_legacy_epoch_checkpoints()

        best_path = os.path.join(self.output_dir, "best_model.pt")
        if is_best is None:
            is_best = val_loss <= self.best_val_loss
        if is_best:
            torch.save(payload, best_path)
            print(f"Saved best model (val_loss={val_loss:.4f}) to {best_path}")
        else:
            print(f"val_loss {val_loss:.4f} >= best {self.best_val_loss:.4f}; best unchanged")

        metadata = {
            "training_args": self.args,
            "best_model": {
                "path": best_path,
                "val_loss": self.best_val_loss,
            },
            "last_model": {
                "path": last_path,
                "epoch": epoch,
                "val_loss": val_loss,
                "val_results": val_results,
            },
        }
        with open(os.path.join(self.output_dir, "training_args_and_checkpoints.json"), "w") as f:
            json.dump(metadata, f, indent=4)

        print(f"Saved last model to {last_path}")
        return is_best

    def _remove_legacy_epoch_checkpoints(self):
        for filename in os.listdir(self.output_dir):
            if filename.startswith("checkpoint_epoch_") and filename.endswith(".pt"):
                os.remove(os.path.join(self.output_dir, filename))

    def _load_checkpoint(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        model_to_load = self.accelerator.unwrap_model(self.model)
        model_to_load.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except ValueError as exc:
                print(f"Skipping incompatible optimizer state: {exc}")
        self.start_epoch = ckpt.get("epoch", 0) + 1
        self.best_val_loss = ckpt.get("val_loss", float("inf"))
        metadata_path = os.path.join(os.path.dirname(path), "training_args_and_checkpoints.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            best_val_loss = metadata.get("best_model", {}).get("val_loss")
            if best_val_loss is not None:
                self.best_val_loss = min(self.best_val_loss, best_val_loss)
        print(f"Resumed from {path} at epoch {self.start_epoch}, val_loss={self.best_val_loss}")
