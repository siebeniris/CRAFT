from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.inversion_utils import load_encoder_decoder_and_tokenizer, mean_pool


class DecoderFinetuneModel(nn.Module):
    """
    Text-to-text autoencoder built on top of T5.

    Forward path:
        text_emb (B, D)  -- (already mean-pooled by the dataset)
        --> L2 normalize
        --> embedding_transform (MLP) -> (B, L * D)
        --> reshape to (B, L, D)
        --> T5 decoder (via inputs_embeds), labels = caption tokens.
    """

    def __init__(self, model_name, max_length=32, device=None):
        super().__init__()
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.encoder_decoder, self.tokenizer = load_encoder_decoder_and_tokenizer(
            model_name, self.device
        )
        for param in self.encoder_decoder.encoder.parameters():
            param.requires_grad = False
        self.encoder_decoder.encoder.eval()
        self.embedder_dim = self.encoder_decoder.config.hidden_size
        self.num_repeat_tokens = max_length
        self.max_length = max_length
        self.encoder_decoder.config.max_length = max_length

        self.embedding_transform = nn.Sequential(
            nn.Linear(self.embedder_dim, self.embedder_dim),
            nn.Dropout(self.encoder_decoder.config.dropout_rate),
            nn.GELU(),
            nn.Linear(self.embedder_dim, self.embedder_dim * self.num_repeat_tokens),
        ).to(self.device)

    def get_embeddings(self, embeddings, attention_mask):
        embeddings = embeddings.to(device=self.device, dtype=torch.float32)
        embeddings = F.normalize(embeddings, p=2, dim=1, eps=1e-6)

        repeated = self.embedding_transform(embeddings)
        seq = repeated.reshape(
            (*repeated.shape[:-1], self.num_repeat_tokens, -1)
        )
        return seq, attention_mask.to(self.device)

    def forward(self, inputs: Dict[str, torch.Tensor]):
        input_embeds, attention_mask = self.get_embeddings(
            inputs["hidden_states"], inputs["attention_mask"]
        )
        return self.encoder_decoder(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            labels=inputs["labels"],
        )

    def _decoder_start_token_id(self):
        for source in (self.encoder_decoder.generation_config, self.encoder_decoder.config):
            decoder_start_token_id = getattr(source, "decoder_start_token_id", None)
            if decoder_start_token_id is not None:
                return decoder_start_token_id

        for source in (self.encoder_decoder.config, self.tokenizer):
            pad_token_id = getattr(source, "pad_token_id", None)
            if pad_token_id is not None:
                return pad_token_id

        raise ValueError(
            "Cannot determine decoder_start_token_id. T5 generation should start from "
            "decoder_start_token_id/PAD, not EOS."
        )

    def generate(
        self,
        inputs: Dict[str, torch.Tensor],
        num_beams: int = 5,
        repetition_penalty: float = 1.2,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        embedding_rerank: bool = False,
        rerank_num_candidates: int = 5,
        rerank_similarity_weight: float = 1.0,
        rerank_likelihood_weight: float = 0.05,
    ):
        input_embeds, attention_mask = self.get_embeddings(
            inputs["hidden_states"], inputs["attention_mask"]
        )
        generation_kwargs = {
            "inputs_embeds": input_embeds,
            "attention_mask": attention_mask,
            "decoder_start_token_id": self._decoder_start_token_id(),
            "max_length": self.max_length,
            "num_beams": num_beams,
            "repetition_penalty": repetition_penalty,
            "length_penalty": length_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "early_stopping": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if not embedding_rerank:
            return self.encoder_decoder.generate(**generation_kwargs)

        num_candidates = max(1, min(rerank_num_candidates, num_beams))
        generated = self.encoder_decoder.generate(
            **generation_kwargs,
            num_return_sequences=num_candidates,
            return_dict_in_generate=True,
            output_scores=True,
        )
        return self._rerank_generated_sequences(
            generated,
            target_embeddings=inputs["hidden_states"],
            batch_size=input_embeds.size(0),
            num_candidates=num_candidates,
            similarity_weight=rerank_similarity_weight,
            likelihood_weight=rerank_likelihood_weight,
        )

    def _rerank_generated_sequences(
        self,
        generated,
        target_embeddings,
        batch_size,
        num_candidates,
        similarity_weight,
        likelihood_weight,
    ):
        sequences = generated.sequences
        candidate_embeddings = self._embed_candidate_sequences(sequences)
        target_embeddings = F.normalize(
            target_embeddings.to(device=self.device, dtype=torch.float32),
            p=2,
            dim=1,
            eps=1e-6,
        )
        target_embeddings = target_embeddings.repeat_interleave(num_candidates, dim=0)
        similarities = F.cosine_similarity(candidate_embeddings, target_embeddings, dim=1)

        likelihoods = torch.zeros_like(similarities)
        if getattr(generated, "sequences_scores", None) is not None:
            likelihoods = generated.sequences_scores.to(similarities.device).float()

        scores = similarity_weight * similarities + likelihood_weight * likelihoods
        scores = scores.reshape(batch_size, num_candidates)
        sequences = sequences.reshape(batch_size, num_candidates, -1)
        best_indices = scores.argmax(dim=1)
        return sequences[torch.arange(batch_size, device=sequences.device), best_indices]

    def _embed_candidate_sequences(self, sequences):
        texts = self.tokenizer.batch_decode(sequences, skip_special_tokens=True)
        tokens = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        was_training = self.encoder_decoder.encoder.training
        self.encoder_decoder.encoder.eval()
        try:
            with torch.no_grad():
                hidden = self.encoder_decoder.encoder(
                    input_ids=tokens["input_ids"],
                    attention_mask=tokens["attention_mask"],
                ).last_hidden_state
        finally:
            self.encoder_decoder.encoder.train(was_training)
        pooled = mean_pool(hidden, tokens["attention_mask"])
        return F.normalize(pooled, p=2, dim=1, eps=1e-6)
