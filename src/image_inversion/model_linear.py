import torch
import torch.nn as nn
from .model import ImageToTextGenerator

class LinearAlignedGenerator(ImageToTextGenerator):
    def __init__(self, 
                 image_model_name, 
                 text_model_name, 
                 alignment_path,
                 max_length=32, 
                 model_type="clip", 
                 checkpoint_path=None, 
                 freeze_decoder=False,
                 freeze_alignment=True,
                 device=None):
        
        # We call the super init but we will override the embedding_transform
        super().__init__(
            image_model_name, text_model_name, max_length,
            model_type, checkpoint_path, freeze_decoder, device=device,
        )
        
        print(f"Loading linear alignment from {alignment_path}")
        alignment_data = torch.load(alignment_path, map_location=self.device, weights_only=False)
        W = alignment_data["W"].to(self.device) # Shape: (D_clip, D_t5)
        
        # Replace the MLP embedding_transform with a single Linear layer
        self.embedding_transform = nn.Linear(self.image_embed_dim, self.decoder_hidden_dim, bias=False).to(self.device)
        
        # Initialize with the computed W
        # nn.Linear weight is (out_features, in_features), so we transpose W
        with torch.no_grad():
            self.embedding_transform.weight.copy_(W.T)
            
        if freeze_alignment:
            print("Freezing linear alignment layer...")
            for param in self.embedding_transform.parameters():
                param.requires_grad = False

    def forward(self, pixel_values, labels):
        image_embeddings = self.get_image_embeddings(pixel_values) # (B, D_clip)
        
        # 1. Project to T5 space using the linear alignment
        aligned_embedding = self.embedding_transform(image_embeddings) # (B, D_t5)
        
        # 2. Expand to sequence by repeating (The "Repeat Trick")
        transformed_embeddings = aligned_embedding.unsqueeze(1).repeat(1, self.num_repeat_tokens, 1)
        
        attention_mask = torch.ones(
            (transformed_embeddings.shape[0], self.num_repeat_tokens),
            device=self.device
        )
        
        return self.encoder_decoder(
            inputs_embeds=transformed_embeddings,
            attention_mask=attention_mask,
            labels=labels
        )

    def generate(self, pixel_values):
        image_embeddings = self.get_image_embeddings(pixel_values)
        aligned_embedding = self.embedding_transform(image_embeddings)
        transformed_embeddings = aligned_embedding.unsqueeze(1).repeat(1, self.num_repeat_tokens, 1)
        
        attention_mask = torch.ones(
            (transformed_embeddings.shape[0], self.num_repeat_tokens),
            device=self.device
        )
        
        return self.encoder_decoder.generate(
            inputs_embeds=transformed_embeddings,
            attention_mask=attention_mask,
            max_length=self.max_length,
            num_beams=3,
            repetition_penalty=2.0,
            length_penalty=2.0,
            early_stopping=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )
