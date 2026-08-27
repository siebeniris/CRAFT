import torch
import torch.nn as nn
import torch.nn.functional as F

from src.inversion_utils import load_encoder_decoder_and_tokenizer, load_hf_clip_modules

class ImageToTextGenerator(nn.Module):
    def __init__(self, 
                 image_model_name, 
                 text_model_name, 
                 max_length=32, 
                 model_type="clip", 
                 checkpoint_path=None, 
                 freeze_decoder=False,
                 device=None):
        super(ImageToTextGenerator, self).__init__()
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model_type = model_type.lower()
        
        # 1. Load image encoder (Always frozen)
        if self.model_type == "clip":
            (self.clip_vit, self.clip_text_encoder, 
             self.clip_tokenizer, self.clip_vit_processor, 
             self.visual_projection, self.text_projection) = load_hf_clip_modules(image_model_name, self.device)
            self.image_embed_dim = self.visual_projection.out_features
            
            # Freeze CLIP modules
            for module in [self.clip_vit, self.clip_text_encoder, self.visual_projection, self.text_projection]:
                for param in module.parameters():
                    param.requires_grad = False

        else:
            raise ValueError(f"Unsupported model_type: {model_type}")
            
        # 2. Load decoder architecture
        self.encoder_decoder, self.tokenizer = load_encoder_decoder_and_tokenizer(text_model_name, self.device)
        self.decoder_hidden_dim = self.encoder_decoder.config.hidden_size
        self.max_length = max_length
        self.num_repeat_tokens = max_length
        
        # Freeze the T5 Encoder to drastically speed up training (just like T2T)
        print("Freezing T5 Encoder for faster I2T training...")
        for param in self.encoder_decoder.encoder.parameters():
            param.requires_grad = False
        self.encoder_decoder.encoder.eval()

        # 3. Image-to-Decoder Projection (Aligner)
        self.embedding_transform = nn.Sequential(
            nn.Linear(self.image_embed_dim, self.decoder_hidden_dim),
            nn.Dropout(0.2),
            nn.GELU(),
            nn.Linear(self.decoder_hidden_dim, self.decoder_hidden_dim * self.num_repeat_tokens)
        ).to(self.device)

        # 4. Handle Checkpoint for Alignment Mode
        if checkpoint_path:
            print(f"Loading pre-trained text-to-text generator from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            # We load the state dict. The checkpoint likely contains 'model_state_dict'
            # We use strict=False because the projection layer (embedding_transform) 
            # might have different dimensions if we are switching from text-to-text to image-to-text
            self.load_state_dict(checkpoint.get('model_state_dict', checkpoint), strict=False)
            
        if freeze_decoder:
            print("Freezing decoder for aligned inversion...")
            for param in self.encoder_decoder.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        # Always keep the frozen T5 encoder in eval mode to prevent dropout/batchnorm updates
        self.encoder_decoder.encoder.eval()
        return self

    def get_image_embeddings(self, pixel_values):
        with torch.no_grad():
            if self.model_type == "clip":
                vision_outputs = self.clip_vit(pixel_values=pixel_values)
                pooled_output = vision_outputs.pooler_output
                image_features = self.visual_projection(pooled_output)
            else:
                image_features = self.image_model.get_image_features(pixel_values=pixel_values)
                
        return F.normalize(image_features, p=2, dim=1)

    def forward(self, pixel_values, labels):
        image_embeddings = self.get_image_embeddings(pixel_values)
        
        # Transform image embedding to sequence of decoder-compatible embeddings
        transformed_embeddings = self.embedding_transform(image_embeddings)
        transformed_embeddings = transformed_embeddings.reshape(
            (transformed_embeddings.shape[0], self.num_repeat_tokens, self.decoder_hidden_dim)
        )
        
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
        transformed_embeddings = self.embedding_transform(image_embeddings)
        transformed_embeddings = transformed_embeddings.reshape(
            (transformed_embeddings.shape[0], self.num_repeat_tokens, self.decoder_hidden_dim)
        )
        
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
