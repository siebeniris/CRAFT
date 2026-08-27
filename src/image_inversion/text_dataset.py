import json
import torch
from torch.utils.data import Dataset, DataLoader
from src.inversion_utils import mean_pool


class CaptionDataset(Dataset):
    """
    Caption-only dataset for text-to-text decoder finetuning.

    Reads the same JSON used by ImageTextDataset and yields raw caption strings.
    The collate_fn tokenises, runs the (frozen) T5 encoder, mean-pools, and
    returns hidden_states / attention_mask / labels / input_ids / text.
    """

    def __init__(self, token_data_path, tokenizer, encoder, device,
                 text_type="caption", max_length=32, max_samples=None,
                 captions_per_image=1):
        """
        captions_per_image (int, default 1)
            For text_type == "caption" lists with K refs per image:
              1   — first caption only (historical default).
              0   — use ALL captions per image, however many there are
                    (handles COCO images with 5, 6, or any other count).
              N>1 — cap at N captions per image.
            No effect for tokens/relations (already a single string).
        """
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.device = device
        self.max_length = max_length
        self.text_type = text_type
        # `<= 0` is the "use every available caption" sentinel.
        self.captions_per_image = int(captions_per_image)

        with open(token_data_path, "r") as f:
            data = json.load(f)

        captions = []
        for img_id, item in data.items():
            text = item.get(text_type)
            if text is None:
                continue
            if isinstance(text, list):
                if len(text) == 0:
                    continue
                if self.text_type == "caption":
                    k = len(text) if self.captions_per_image <= 0 \
                        else min(self.captions_per_image, len(text))
                    captions.extend(text[:k])
                else:
                    # tokens/relations: treat as a single concatenated string.
                    captions.append(text[0])
            else:
                captions.append(str(text))

        if max_samples is not None:
            captions = captions[:max_samples]

        self.texts = captions
        cap_label = "all" if self.captions_per_image <= 0 else str(self.captions_per_image)
        print(f"CaptionDataset: loaded {len(self.texts):,} captions from "
              f"{token_data_path} (captions_per_image={cap_label})")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx]

    def collate_fn(self, texts):
        tokens = self.tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        input_ids = tokens["input_ids"]
        attention_mask = tokens["attention_mask"]

        was_training = self.encoder.training
        self.encoder.eval()
        try:
            with torch.no_grad():
                hidden = self.encoder(
                    input_ids=input_ids, attention_mask=attention_mask
                ).last_hidden_state
        finally:
            self.encoder.train(was_training)
        pooled = mean_pool(hidden, attention_mask)

        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        true_texts = self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)

        return {
            "hidden_states": pooled,
            "attention_mask": attention_mask,
            "input_ids": input_ids,
            "labels": labels,
            "text": true_texts,
        }


def create_caption_dataloaders(train_path, val_path, tokenizer, encoder, device,
                               text_type="caption", batch_size=64, max_length=32,
                               train_samples=None, val_samples=None,
                               num_workers=0, captions_per_image=1):
    train_ds = CaptionDataset(train_path, tokenizer, encoder, device,
                              text_type=text_type, max_length=max_length,
                              max_samples=train_samples,
                              captions_per_image=captions_per_image)
    # Val stays 1:1 — eval set size shouldn't explode.
    val_ds = CaptionDataset(val_path, tokenizer, encoder, device,
                            text_type=text_type, max_length=max_length,
                            max_samples=val_samples,
                            captions_per_image=1)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=train_ds.collate_fn, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=val_ds.collate_fn, num_workers=num_workers)
    return train_loader, val_loader
