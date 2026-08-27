import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path
import numpy as np

class ImageTextDataset(Dataset):
    """
    Dataset that loads images and their token lists.

    Expected data format (JSON):
    {
        "image_id_1": {
            "coco_url": "http://...",
            "captions": ["A dog running in a park", "A dog in the grass"],
            "tokens": ["dog", "run", "park", ...],
            "relations": ["dog run", "dog park", ...]
        },
        "image_id_2": {
            "coco_url": "http://...",
            "caption": "A cat sitting",
            "tokens": ["cat", "sit", ...],
            "relations": ["cat sit", ...]
        },
        ...
    }

    Two orthogonal switches control how captions are surfaced:

      captions_per_image (int, default 1)
        When `text_type == "caption"` and the image has K reference
        captions, expand each image into `min(captions_per_image, K)`
        dataset items. Special values:
          1   — historical 1:1 behaviour (just the first caption).
          0   — use ALL captions per image, however many there are
                (COCO is mostly 5 but some images have 6+).
          N>1 — cap at N captions per image.
        Has no effect for `text_type` in ("tokens", "relations") —
        those are concatenated single strings per image.

      return_all_references (bool, default False)
        Used at eval time. When True, every item also carries a
        `references: List[str]` field with all available captions
        for the image, so multi-reference and oracle-of-K metrics
        can be computed downstream.
    """

    def __init__(
        self,
        token_data_path="data/coco2014captions/image_tokens_relations/train_dict.json",
        image_dir = "data/coco2014captions/images",
        text_type = "caption",
        split='train',
        indices_path=None,
        max_tokens_per_image=None,
        captions_per_image=1,
        return_all_references=False,
    ):
        """
        Args:
            token_data_path: Path to JSON file with tokens/captions
            image_dir: Directory containing images
            text_type: 'caption', 'tokens' or 'relations'
            split: 'train' or 'val'
            indices_path: Path to JSON file with image IDs
            max_tokens_per_image: Limit tokens per image (None = use all)
            captions_per_image: see class docstring
            return_all_references: see class docstring
        """
        self.image_dir = Path(image_dir)
        self.max_tokens = max_tokens_per_image
        self.text_type = text_type
        self.split = split
        # `<= 0` is the "use every available caption" sentinel. Otherwise
        # cap at the requested integer.
        self.captions_per_image = int(captions_per_image)
        self.return_all_references = bool(return_all_references)

        # Load token data
        print(f"Loading token data from {token_data_path}...")
        with open(token_data_path, 'r') as f:
            self.data = json.load(f)

        if indices_path:
            print(f"Loading indices from {indices_path}...")
            with open(indices_path, 'r') as f:
                loaded = json.load(f)
            # Accept either a list of image_ids OR a dict in val_dict.json
            # shape ({image_id: entry}). The dict form is what
            # make_eval_subset.py writes by default — it's self-contained
            # and inspectable. Either way we end up with a list of ids.
            # Cast to str: JSON object keys (self.data) are always strings, but
            # an indices LIST may carry bare ints (e.g. NoCaps test_image_ids
            # = [35, 43, ...]); without this the self.data[img_id] lookup
            # KeyErrors on the int.
            if isinstance(loaded, dict):
                self.image_ids = [str(k) for k in loaded.keys()]
            else:
                self.image_ids = [str(x) for x in loaded]
        else:
            # Filter out images with no tokens/relations
            self.image_ids = [
                img_id for img_id in self.data.keys()
                if len(self.data[img_id][self.text_type]) > 0
            ]

        num_filtered = len(self.data) - len(self.image_ids)
        if num_filtered > 0:
            print(f"⚠ Filtered out {num_filtered} images with no {self.text_type}")

        # Build the (image_id, caption_idx) item list. For text_type != "caption"
        # caption_idx is always 0 (the field is a single concatenated string),
        # so the expansion only kicks in for actual captions.
        self.items: list = []
        for img_id in self.image_ids:
            caps = self.data[img_id][self.text_type]
            if self.text_type == "caption" and isinstance(caps, list):
                k = len(caps) if self.captions_per_image <= 0 \
                    else min(self.captions_per_image, len(caps))
                for j in range(k):
                    self.items.append((img_id, j))
            else:
                # tokens/relations or single-string caption — one item per image.
                self.items.append((img_id, 0))

        # Statistics
        total_items = sum(
            len(self.data[img_id][self.text_type])
            if isinstance(self.data[img_id][self.text_type], list) else 1
            for img_id in self.image_ids
        )
        avg_items = total_items / len(self.image_ids) if len(self.image_ids) > 0 else 0
        cap_label = "all" if self.captions_per_image <= 0 else str(self.captions_per_image)
        print(f"Loaded {len(self.image_ids):,} images "
              f"({len(self.items):,} dataset items @ captions_per_image={cap_label})")
        print(f"Total {self.text_type}: {total_items:,}")
        print(f"Avg {self.text_type}/image: {avg_items:.1f}")

    def __len__(self):
        return len(self.items)

    def _load_image(self, image_id):
        image_path = self.image_dir / f"{image_id}.jpg"
        try:
            return Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            return Image.new('RGB', (224, 224), color='white')

    def _resolve_text(self, image_id, caption_idx):
        """Pick the primary `text` field for one (image, caption_idx) item."""
        text_data = self.data[image_id][self.text_type]

        if self.text_type == "caption" and isinstance(text_data, list):
            return text_data[min(caption_idx, len(text_data) - 1)]
        if isinstance(text_data, list):
            tokens = list(dict.fromkeys([t.lower() for t in text_data]))
            if self.max_tokens and len(tokens) > self.max_tokens:
                indices = np.random.choice(len(tokens), self.max_tokens, replace=False)
                tokens = [tokens[i] for i in indices]
            return ", ".join(tokens)
        return str(text_data)

    def _all_captions(self, image_id):
        text_data = self.data[image_id][self.text_type]
        if self.text_type == "caption" and isinstance(text_data, list):
            return list(text_data)
        if isinstance(text_data, list):
            return [self._resolve_text(image_id, 0)]  # joined-tokens variant
        return [str(text_data)]

    def __getitem__(self, idx):
        image_id, caption_idx = self.items[idx]

        item = {
            'image': self._load_image(image_id),
            'text': self._resolve_text(image_id, caption_idx),
            'image_id': image_id,
            'caption_idx': caption_idx,
        }
        if self.return_all_references:
            item['references'] = self._all_captions(image_id)
        return item

def collate_fn(batch):
    """
    Custom collate function for batching.
    """
    images = [item['image'] for item in batch]
    texts = [item['text'] for item in batch]
    image_ids = [item['image_id'] for item in batch]

    out = {
        'images': images,
        'texts': texts,
        'image_ids': image_ids,
    }
    # Pass through optional fields when present (multi-ref eval, debug).
    if batch and 'references' in batch[0]:
        out['references'] = [item['references'] for item in batch]
    if batch and 'caption_idx' in batch[0]:
        out['caption_idx'] = [item['caption_idx'] for item in batch]
    return out

def create_dataloaders(
    train_path,
    val_path,
    train_image_dir,
    val_image_dir,
    text_type='caption',
    batch_size=256,
    num_workers=4,
    max_tokens_per_image=None,
    captions_per_image=1,
    val_return_all_references=False,
    distributed=False,
    drop_last=True,
):
    """
    Create train and validation dataloaders.
    `captions_per_image` only affects the train loader; val stays 1:1 so the
    eval set size doesn't quietly explode.
    """
    from torch.utils.data.distributed import DistributedSampler

    train_dataset = ImageTextDataset(
        token_data_path=train_path,
        image_dir=train_image_dir,
        text_type=text_type,
        split='train',
        max_tokens_per_image=max_tokens_per_image,
        captions_per_image=captions_per_image,
    )

    val_dataset = ImageTextDataset(
        token_data_path=val_path,
        image_dir=val_image_dir,
        text_type=text_type,
        split='val',
        max_tokens_per_image=max_tokens_per_image,
        captions_per_image=1,
        return_all_references=val_return_all_references,
    )

    if distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=drop_last
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )

    return train_loader, val_loader
