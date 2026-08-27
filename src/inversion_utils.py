import os
import torch
from transformers.modeling_outputs import BaseModelOutput
import torch.nn as nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, AutoModel, CLIPModel, CLIPProcessor, CLIPTokenizer
import logging
import numpy as np
import random
from tqdm import tqdm
import transformers.models.t5.modeling_t5 as t5_modeling
import torch.nn.functional as F
logger = logging.getLogger(__name__)


class StableT5LayerNorm(nn.Module):
    """T5 RMSNorm with explicit fp32 math for ROCm stability."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states.to(torch.float32) * torch.rsqrt(
            variance + self.variance_epsilon
        )
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states


t5_modeling.T5LayerNorm = StableT5LayerNorm

device = "cuda" if torch.cuda.is_available() else "cpu"
# set up rouge scores

cos = torch.nn.CosineSimilarity(dim=1)


def set_seed(seed):
    """Best-effort full process determinism.

    Seeds Python, NumPy, and PyTorch (CPU + all visible GPUs), pins cuDNN to
    deterministic algorithms, and asks PyTorch to flag any other
    non-deterministic op via warning. On CUDA, also sets the cuBLAS workspace
    env var that `torch.use_deterministic_algorithms(True)` needs.

    Note: this only fixes RNG state in the main process. DataLoader workers
    have their own RNGs — pair this with `seeded_dataloader_kwargs(seed)`
    when constructing DataLoaders so shuffle order and per-worker
    numpy/random seeds are reproducible too.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    # cuBLAS workspace must be configured BEFORE first cuBLAS call when
    # use_deterministic_algorithms is enabled. Setting it here is safe.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only=True: non-deterministic ops emit a warning instead of raising,
    # so accidental hits in HF/ROCm code paths don't crash the run.
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (RuntimeError, AttributeError):
        # Older torch versions or env-specific failures — skip silently.
        pass


def fit_W_ridge(X, Y, lambda_reg):
    """Closed-form ridge regression: W = (X^T X + λI)^{-1} X^T Y.

    With λ > 0 the system is positive-definite, so `torch.linalg.solve` is
    faster and numerically more stable than building the pseudoinverse.
    The identity is constructed on X's device/dtype so the call works on
    GPU and in mixed precision.
    """
    D = X.shape[1]
    XTX = X.T @ X + lambda_reg * torch.eye(D, dtype=X.dtype, device=X.device)
    return torch.linalg.solve(XTX, X.T @ Y)


def seeded_dataloader_kwargs(seed):
    """Return DataLoader kwargs that make shuffle order and worker RNGs
    reproducible across processes.

    Usage:
        DataLoader(ds, ..., **seeded_dataloader_kwargs(42))

    Why this is needed:
      - When shuffle=True, DataLoader picks indices from a torch Generator.
        Without an explicit generator, it consumes the global default RNG,
        whose state depends on every other RNG consumer that ran before.
      - DataLoader workers seed their own torch RNG from the main process's
        torch.initial_seed(), but they DO NOT seed numpy.random or Python's
        random module. If __getitem__ or any transform uses those, results
        diverge across workers and runs.
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return {"generator": g, "worker_init_fn": _SeededWorkerInit(seed)}


class _SeededWorkerInit:
    """Picklable worker_init_fn (a closure breaks spawn-based DataLoader
    workers, e.g. on macOS, where worker processes pickle their init fn)."""

    def __init__(self, seed):
        self.seed = seed

    def __call__(self, worker_id):
        worker_seed = (self.seed + worker_id) % (2 ** 32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)

def check_normalization(embeddings , name):
    norms = torch.norm(embeddings, p=2, dim=1)
    print(f"{name} mean norm: {norms.mean().item()}, std norm: {norms.std().item()}")


def decode_embeddings(embeddings,
                      attention_mask,
                      model_G, tokenizer_G,
                      num_beams=3,
                      do_sample=False,
                      repetition_penalty=2.0,
                      length_penalty=2.0,
                      top_k=None, top_p=None, temperature=None,
                      decoder_input_ids=None, max_length=32):
    """Decode embeddings back to text."""
    with torch.no_grad():
        embeddings = embeddings.to(torch.float32)
        batch_size, seq_length, hidden_size = embeddings.size()
        print(f"embeddings mean: {embeddings.mean().item()}, std: {embeddings.std().item()}")

        if attention_mask == None:
            print(f"all ones for attention_mask")
            attention_mask = torch.ones(batch_size, seq_length, dtype=torch.long, device=embeddings.device)

        if embeddings.size(0) == 0 or attention_mask.size(0) == 0:
            print("Error: Empty embeddings or attention mask.")
            return ["Error during generation: Empty input"] * batch_size

        # Create encoder outputs
        # Wrap embeddings in BaseModelOutput to simulate encoder outputs
        encoder_outputs = BaseModelOutput(last_hidden_state=embeddings)
        # print(f"Encoder outputs last_hidden_state shape: {encoder_outputs.last_hidden_state.shape}")
        # Initialize decoder input IDs
        if decoder_input_ids == None:
            print("creating decoder_input_ids:")
            model_config = getattr(model_G, "config", None)
            generation_config = getattr(model_G, "generation_config", None)
            decoder_start_token_id = getattr(generation_config, "decoder_start_token_id", None)
            if decoder_start_token_id is None:
                decoder_start_token_id = getattr(model_config, "decoder_start_token_id", None)
            if decoder_start_token_id is None:
                decoder_start_token_id = getattr(model_config, "pad_token_id", None)
            if decoder_start_token_id is None:
                decoder_start_token_id = tokenizer_G.pad_token_id
            if decoder_start_token_id is None:
                raise ValueError(
                    "Cannot determine decoder_start_token_id. T5 generation should start "
                    "from decoder_start_token_id/PAD, not EOS."
                )
            decoder_input_ids = torch.full(
                (batch_size, 1),
                decoder_start_token_id,
                dtype=torch.long,
                device=device
            )
        print("decoder input_ids:", decoder_input_ids.shape)
        assert embeddings.size(0) == decoder_input_ids.size(0), "Decoder input batch size mismatch!"

        try:
            # Generate output
            generated = model_G.generate(
                encoder_outputs=encoder_outputs,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,  # initialized with [1], eos for the whole batch.
                max_length=max_length + 10,
                num_beams=num_beams,  # Increased beam size
                do_sample=do_sample,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                early_stopping=True,
                pad_token_id=tokenizer_G.pad_token_id,
                eos_token_id=tokenizer_G.eos_token_id,
            )
            decoded_text = tokenizer_G.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
            )

            decoded_text = [text.strip() for text in decoded_text]
            # print(f"decoded text:", decoded_text)

        except Exception as e:
            print(f"Error during generation: {str(e)}")
            decoded_text = ["Error during generation"] * batch_size
    return decoded_text


def add_punctuation_token_ids(sentence, tokenizer, max_length, device, punctuations=[".", "?", "!"]):
    # add punctuation to tokens ids when there is None, improve the decoding results.
    punct_token_ids = tokenizer.convert_tokens_to_ids(punctuations)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    period_token_id = punct_token_ids[0]
    approved_second_last_token_ids = punct_token_ids + [eos_id, pad_id]

    tokens = tokenizer(sentence, padding="max_length", truncation=True,
                       max_length=max_length, return_tensors="pt")
    # get the mask of the second last tokens
    input_ids = tokens["input_ids"]
    attention_masks = tokens["attention_mask"]
    # print(tokens)
    mask = ~ torch.isin(input_ids[:, -2], torch.tensor(approved_second_last_token_ids))
    input_ids[mask, -2] = period_token_id
    return {"input_ids": input_ids.to(device), "attention_mask": attention_masks.to(device)}


def fill_in_pad_eos_token(tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
    if tokenizer.eos_token is None:
        tokenizer.add_special_tokens({"eos_token": "</s>"})
    return tokenizer


def load_encoder_decoder_and_tokenizer(model_name, device):
    # load the target model and tokenizer
    try:
        encoder_decoder = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
    except TypeError:
        encoder_decoder = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
        )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    fill_in_pad_eos_token(tokenizer)

    # transformers >= 5 reads tie_word_embeddings=True for flan-t5 (4.x read
    # False). from_pretrained keeps the hub's untied shared/lm_head weights,
    # but resize_token_embeddings() then RE-TIES them into one tensor — after
    # which load_state_dict() writes both checkpoint keys into that single
    # storage and lm_head silently overwrites the input embeddings (garbage
    # generations, ~uniform loss). Record the true tie state and restore it.
    in_emb = encoder_decoder.get_input_embeddings()
    out_emb = encoder_decoder.get_output_embeddings()
    tied_on_hub = (
        out_emb is not None
        and out_emb.weight.data_ptr() == in_emb.weight.data_ptr()
    )
    if not tied_on_hub:
        encoder_decoder.config.tie_word_embeddings = False

    encoder_decoder.resize_token_embeddings(len(tokenizer))

    if not tied_on_hub:
        in_emb = encoder_decoder.get_input_embeddings()
        out_emb = encoder_decoder.get_output_embeddings()
        if (out_emb is not None
                and out_emb.weight.data_ptr() == in_emb.weight.data_ptr()):
            out_emb.weight = torch.nn.Parameter(out_emb.weight.detach().clone())

    encoder_decoder = encoder_decoder.to(device=device, dtype=torch.float32)
    return encoder_decoder, tokenizer


def get_Y_tokens_from_tokenizer(train_data, val_data, test_data, target_tokenizer, max_length=32):
    Y_tokens = add_punctuation_token_ids(train_data, target_tokenizer, max_length, device)
    Y_val_tokens = add_punctuation_token_ids(val_data, target_tokenizer, max_length, device)
    Y_test_tokens = add_punctuation_token_ids(test_data, target_tokenizer, max_length, device)
    return Y_tokens, Y_val_tokens, Y_test_tokens


def get_Y_embeddings_from_tokens(tokens, target_encoder, normalization=False):
    # get  Y embeddings directly from its tokens.
    # tokens = tokens.to(device)
    with torch.no_grad():
        Y = target_encoder(**tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
    # TODO: normalize embeddings here.
    mean_pooled = mean_pool(Y, tokens["attention_mask"])
    if normalization:
        mean_pooled_norm = F.normalize(mean_pooled, p=2, dim=1)
        return mean_pooled_norm
    else:
        return mean_pooled


def load_source_encoder_and_tokenizer(model_name, device):
    """
    Load source encoder, not as a seq2selm
    :param model_name:
    :param device:
    :return:
    """
    encoder = AutoModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    fill_in_pad_eos_token(tokenizer)
    encoder.resize_token_embeddings(len(tokenizer))

    encoder = encoder.to(device)
    return encoder, tokenizer


def load_tokenizer_models(source_model_name, target_model_name):
    # the goal is to align source model to target model.
    # the target model should be an encoder-decoder model
    # the source model only need embeddings
    source_model = AutoModel.from_pretrained(source_model_name)
    target_model = AutoModelForSeq2SeqLM.from_pretrained(target_model_name)

    source_hidden_dim = source_model.config.hidden_size
    target_hidden_dim = target_model.config.hidden_size

    # https://github.com/huggingface/transformers/pull/24565 legacy, don't use fast
    source_tokenizer = AutoTokenizer.from_pretrained(source_model_name)
    target_tokenizer = AutoTokenizer.from_pretrained(target_model_name)

    # processing tokenizer related paarametrers
    # pad and eos token
    fill_in_pad_eos_token(source_tokenizer)
    fill_in_pad_eos_token(target_tokenizer)
    # resize the tokenizers
    source_model.resize_token_embeddings(len(source_tokenizer))
    target_model.resize_token_embeddings(len(target_tokenizer))

    # move the models to device.
    source_model = source_model.to(device)
    target_model = target_model.to(device)

    return (source_model, target_model,
            source_hidden_dim, target_hidden_dim,
            source_tokenizer, target_tokenizer)


# vec2text/models/model_utils.py
def mean_pool(
        hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    B, S, D = hidden_states.shape
    unmasked_outputs = hidden_states * attention_mask[..., None]
    token_counts = attention_mask.sum(dim=1).clamp_min(1)[:, None]
    pooled_outputs = unmasked_outputs.sum(dim=1) / token_counts
    assert pooled_outputs.shape == (B, D)
    return pooled_outputs


def get_embeddings(train_data, test_data,
                   source_model, target_model,
                   source_tokenizer, target_tokenizer,
                   max_length=32, noise_level=0):
    X_tokens = add_punctuation_token_ids(train_data, source_tokenizer, max_length, device)
    Y_tokens = add_punctuation_token_ids(train_data, target_tokenizer, max_length, device)
    X_test_tokens = add_punctuation_token_ids(test_data, source_tokenizer, max_length, device)
    Y_test_tokens = add_punctuation_token_ids(test_data, target_tokenizer, max_length, device)

    with torch.no_grad():
        if source_model.config.is_encoder_decoder:
            print("source model is encoder_decoder")
            X = source_model.encoder(**X_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
            X_test = source_model.encoder(**X_test_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
        else:
            print("source model is not a encoder_decoder")
            X = source_model(**X_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
            X_test = source_model(**X_test_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
        Y = target_model.encoder(**Y_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
        Y_test = target_model.encoder(**Y_test_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)

    if noise_level > 0:
        X += noise_level * torch.randn(X.shape)
        X_test += noise_level * torch.rand(X_test.shape)
    return X, Y, X_test, Y_test, X_tokens, Y_tokens, X_test_tokens, Y_test_tokens


def get_embeddings_from_encoders(train_data, test_data,
                                 source_model, target_model,
                                 source_tokenizer, target_tokenizer,
                                 max_length=32, noise_level=0):
    X_tokens = add_punctuation_token_ids(train_data, source_tokenizer, max_length, device)
    Y_tokens = add_punctuation_token_ids(train_data, target_tokenizer, max_length, device)
    X_test_tokens = add_punctuation_token_ids(test_data, source_tokenizer, max_length, device)
    Y_test_tokens = add_punctuation_token_ids(test_data, target_tokenizer, max_length, device)

    with torch.no_grad():
        if source_model.config.is_encoder_decoder:
            print("source model is encoder_decoder")
            X = source_model.encoder(**X_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
            X_test = source_model.encoder(**X_test_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
        else:
            print("source model is not a encoder_decoder")
            X = source_model(**X_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
            X_test = source_model(**X_test_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
        Y = target_model(**Y_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)
        Y_test = target_model(**Y_test_tokens).last_hidden_state  # Shape: (batch, seq_len, hidden_size)

    if noise_level > 0:
        X += noise_level * torch.randn(X.shape)
        X_test += noise_level * torch.rand(X_test.shape)
    return X, Y, X_test, Y_test, X_tokens, Y_tokens, X_test_tokens, Y_test_tokens


def get_mean_X(texts, tokenizer, model, device, normalization=False):
    X_mean_l = []
    for text in tqdm(texts):
        tokens = tokenizer(text)
        input_ids = torch.tensor(tokens['input_ids']).unsqueeze(0).to(device)
        attention_mask = torch.tensor(tokens['attention_mask']).unsqueeze(0).to(device)
        with torch.no_grad():
            if model.config.is_encoder_decoder:
                X = model.encoder(input_ids, attention_mask=attention_mask).last_hidden_state
            else:
                X = model(input_ids, attention_mask=attention_mask).last_hidden_state
        # TODO: NORMALIZE X
        X_mean = mean_pool(X, attention_mask)
        # normalization comes after mean pooling.
        if normalization:
            X_mean_norm= F.normalize(X_mean, p=2, dim=1)
            X_mean_l.append(X_mean_norm)
        else:
            X_mean_l.append(X_mean)
    X_mean_tensor = torch.stack(X_mean_l, dim=0)
    return X_mean_tensor.squeeze(1)


def _is_open_clip_model(name: str) -> bool:
    """Heuristic: is this an open_clip-format model rather than a HF CLIPModel?

    Recognised cases:
      - explicit prefix `hf-hub:...`
      - microsoft/BiomedCLIP-* (open_clip-format BiomedCLIP weights)
      - any name containing `BiomedCLIP` / `biomedclip`
      - visheratin/nllb-clip-* (NLLB-CLIP multilingual checkpoints; uploaded
        as open_clip-format pytorch + open_clip_config.json on HF)
    """
    if not name:
        return False
    if name.startswith("hf-hub:"):
        return True
    lower = name.lower()
    if "biomedclip" in lower:
        return True
    if "nllb-clip" in lower or "nllb_clip" in lower:
        return True
    return False


def _is_nomic_model(name: str) -> bool:
    """Nomic ships split vision (nomic-embed-vision-v*) and text
    (nomic-embed-text-v*) checkpoints that share a joint embedding space.
    Recognise either side — the loader picks up the paired model by name
    convention (s/vision/text/)."""
    if not name:
        return False
    lower = name.lower()
    return ("nomic-ai/nomic-embed-vision" in lower
            or "nomic-ai/nomic-embed-text" in lower)


def load_hf_clip_modules(clip_model_name="openai/clip-vit-large-patch14", device="cpu"):
    """
    Load CLIP model, processor and tokenizer — returns the standard 6-tuple
    interface used everywhere downstream:

        (clip_vit, clip_text_encoder, clip_tokenizer, clip_vit_processor,
         visual_projection, text_projection)

    Auto-dispatches between two backends based on the model name:
      - HuggingFace `transformers.CLIPModel` (default for openai/clip-*)
      - `open_clip` (auto-selected for BiomedCLIP and any `hf-hub:...` spec)

    The two backends produce a uniform 6-tuple so callers don't need to know
    which loader ran. Open-clip models (BiomedCLIP, etc.) use Identity layers
    for `visual_projection` / `text_projection` because their visual and
    text towers already emit features in joint space.
    """
    if _is_open_clip_model(clip_model_name):
        return _load_open_clip_modules(clip_model_name, device)
    if _is_nomic_model(clip_model_name):
        return _load_nomic_modules(clip_model_name, device)

    try:
        logger.info(f"Loading HF CLIP modules from {clip_model_name}")

        clip_model = CLIPModel.from_pretrained(clip_model_name).to(device)
        clip_processor = CLIPProcessor.from_pretrained(clip_model_name, use_fast=True)

        # clip_process.tokenizer has artefacts such as "/w>".
        clip_tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
        clip_vit_processor = clip_processor.image_processor

        clip_vit = clip_model.vision_model
        clip_text_encoder = clip_model.text_model

        visual_projection = clip_model.visual_projection
        text_projection = clip_model.text_projection

        return (clip_vit, clip_text_encoder,
                clip_tokenizer, clip_vit_processor,
                visual_projection, text_projection)

    except Exception as e:
        logger.error(f"Failed to load CLIP modules: {str(e)}")
        raise


# ---------------------------------------------------------------------------
# open_clip backend (BiomedCLIP and friends)
# ---------------------------------------------------------------------------

class _IdentityWithDim(nn.Module):
    """nn.Identity that exposes `out_features` so callers reading the joint
    embedding dim from `visual_projection.out_features` keep working."""
    def __init__(self, dim: int):
        super().__init__()
        self.out_features = int(dim)

    def forward(self, x):
        return x


class _OpenClipVisualWrap(nn.Module):
    """Expose `forward(pixel_values)` returning an object with `.pooler_output`,
    matching the HF `CLIPVisionModel` interface enough that downstream code
    does not need to special-case open_clip.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values=None, **kwargs):
        if pixel_values is None:
            pixel_values = kwargs.get("pixel_values")
        feats = self.model.encode_image(pixel_values)
        from types import SimpleNamespace
        return SimpleNamespace(pooler_output=feats)


class _OpenClipTextWrap(nn.Module):
    """Same trick for the text tower. open_clip's `encode_text` takes only
    `input_ids` (it derives the mask itself), so the `attention_mask` kwarg
    we get from BatchEncoding is silently ignored — that's correct for both
    the original CLIP text transformer and BiomedBERT.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        feats = self.model.encode_text(input_ids)
        from types import SimpleNamespace
        return SimpleNamespace(pooler_output=feats)


class _OpenClipTokenizerAdapter:
    """Adapter so `tokenizer(texts, padding=..., truncation=..., return_tensors='pt')`
    returns a HF `BatchEncoding` (supports `.to(device)`, `**kwargs` unpacking,
    `.input_ids`, `.attention_mask`).
    """
    def __init__(self, tok):
        self._tok = tok
        # open_clip tokenisers don't expose pad/eos ids consistently; default
        # to 0 (the CLIP convention) and let downstream callers override.
        self.pad_token_id = 0
        self.eos_token_id = None

    def __call__(self, texts, padding=True, truncation=True,
                 max_length=None, return_tensors="pt"):
        from transformers.tokenization_utils_base import BatchEncoding
        if isinstance(texts, str):
            texts = [texts]
        ids = self._tok(list(texts))                                  # (B, L)
        attention_mask = (ids != self.pad_token_id).long()
        return BatchEncoding({"input_ids": ids, "attention_mask": attention_mask})

    def batch_decode(self, sequences, skip_special_tokens=True, **kwargs):
        # Best-effort decode — most open_clip tokenisers expose a `decode`.
        if hasattr(self._tok, "decode"):
            return [self._tok.decode(s) for s in sequences]
        return [str(s.tolist()) for s in sequences]


class _OpenClipImageProcessor:
    """Adapter so `processor(images=batch_of_pil, return_tensors='pt').pixel_values`
    returns a stacked tensor, matching the HF CLIP image-processor contract.
    """
    def __init__(self, preprocess):
        self._preprocess = preprocess

    def __call__(self, images, return_tensors="pt", **kwargs):
        import torch as _torch
        from types import SimpleNamespace
        pvs = _torch.stack([self._preprocess(img) for img in images])
        return SimpleNamespace(pixel_values=pvs)


def _load_open_clip_modules(clip_model_name: str, device):
    """Load an open_clip model and wrap it into the standard 6-tuple."""
    try:
        from open_clip import create_model_from_pretrained, get_tokenizer
    except ImportError as exc:                                      # pragma: no cover
        raise ImportError(
            f"`{clip_model_name}` is an open_clip-format model; install "
            "open_clip_torch (`pip install open_clip_torch`) or run inside "
            "the LUMI singularity image which already has it."
        ) from exc

    spec = clip_model_name if clip_model_name.startswith("hf-hub:") else f"hf-hub:{clip_model_name}"
    logger.info(f"Loading open_clip modules from {spec}")
    model, preprocess = create_model_from_pretrained(spec)
    tokenizer = get_tokenizer(spec)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    # Probe the joint embedding dim with a dummy forward — works regardless
    # of whether the model exposes `proj` directly (open_clip CLIP) or fuses
    # the projection inside `text/visual` (BiomedCLIP).
    with torch.no_grad():
        # Use the HF AutoConfig-reported image size if available; else 224.
        H = getattr(model.visual, "image_size", 224)
        if isinstance(H, (tuple, list)):
            H = int(H[0])
        else:
            H = int(H)
        dummy = torch.zeros(1, 3, H, H, device=device)
        joint_dim = int(model.encode_image(dummy).shape[-1])

    visual_projection = _IdentityWithDim(joint_dim).to(device)
    text_projection = _IdentityWithDim(joint_dim).to(device)
    clip_vit = _OpenClipVisualWrap(model).to(device)
    clip_text_encoder = _OpenClipTextWrap(model).to(device)
    clip_tokenizer = _OpenClipTokenizerAdapter(tokenizer)
    clip_vit_processor = _OpenClipImageProcessor(preprocess)

    return (clip_vit, clip_text_encoder,
            clip_tokenizer, clip_vit_processor,
            visual_projection, text_projection)


# ---------------------------------------------------------------------------
# Nomic backend (split vision/text checkpoints, shared joint space)
# ---------------------------------------------------------------------------

class _NomicVisionWrap(nn.Module):
    """Match the HF `CLIPVisionModel` interface: `forward(pixel_values=...)`
    returns an object with `.pooler_output`. Nomic vision returns the CLS
    token of the last hidden state, L2-normed — the model card's standard
    image-encoding recipe."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values=None, **kwargs):
        import torch.nn.functional as F
        from types import SimpleNamespace
        if pixel_values is None:
            pixel_values = kwargs.get("pixel_values")
        out = self.model(pixel_values=pixel_values)
        feats = F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
        return SimpleNamespace(pooler_output=feats)


class _NomicTextWrap(nn.Module):
    """Match the HF `CLIPTextModel` interface: `forward(input_ids, attention_mask)`
    returns an object with `.pooler_output`. Nomic text uses mean-pooling over
    tokens, then layer-norm, then L2-norm — the model card's standard recipe.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        import torch.nn.functional as F
        from types import SimpleNamespace
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        token_emb = out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_emb.size()).to(token_emb.dtype)
        emb = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        emb = F.layer_norm(emb, normalized_shape=(emb.shape[-1],))
        emb = F.normalize(emb, p=2, dim=-1)
        return SimpleNamespace(pooler_output=emb)


class _NomicImageProcessor:
    """Adapter so `processor(images=batch_of_pil, return_tensors='pt').pixel_values`
    returns the stacked tensor in the same shape HF CLIPImageProcessor would.
    """
    def __init__(self, processor):
        self._processor = processor

    def __call__(self, images, return_tensors="pt", **kwargs):
        from types import SimpleNamespace
        out = self._processor(images=list(images) if not isinstance(images, list) else images,
                              return_tensors=return_tensors)
        return SimpleNamespace(pixel_values=out["pixel_values"])


def _patch_nomic_tied_weights():
    """Nomic's remote code calls `mark_tied_weights_as_initialized`, a
    legacy API removed in newer transformers. Monkey-patch a no-op fallback
    around the from_pretrained calls so loading doesn't crash."""
    import transformers.modeling_utils as _mu
    orig = getattr(_mu.PreTrainedModel, "mark_tied_weights_as_initialized", None)
    if orig is None:
        return None
    def _safe(self, loading_info):
        try: orig(self, loading_info)
        except AttributeError: pass
    _mu.PreTrainedModel.mark_tied_weights_as_initialized = _safe
    return orig


def _restore_nomic_tied_weights(orig):
    if orig is None:
        return
    import transformers.modeling_utils as _mu
    _mu.PreTrainedModel.mark_tied_weights_as_initialized = orig


def _load_nomic_modules(model_name: str, device):
    """Load Nomic vision + matching text checkpoint, wrap them into the
    standard 6-tuple. Accepts either the vision or text checkpoint id; the
    paired side is derived by `s/vision/text/` (or reverse)."""
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    if "nomic-embed-vision" in model_name:
        vision_name = model_name
        text_name = model_name.replace("nomic-embed-vision", "nomic-embed-text")
    elif "nomic-embed-text" in model_name:
        text_name = model_name
        vision_name = model_name.replace("nomic-embed-text", "nomic-embed-vision")
    else:                                                                # pragma: no cover
        raise ValueError(f"Unexpected Nomic model name: {model_name!r}")
    logger.info(f"Loading Nomic vision={vision_name}, text={text_name}")

    orig_patch = _patch_nomic_tied_weights()
    try:
        vision_processor = AutoImageProcessor.from_pretrained(vision_name)
        vision_model = AutoModel.from_pretrained(vision_name, trust_remote_code=True)
        text_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        text_model = AutoModel.from_pretrained(
            text_name, trust_remote_code=True, safe_serialization=True,
        )
    finally:
        _restore_nomic_tied_weights(orig_patch)

    vision_model = vision_model.to(device).eval()
    text_model = text_model.to(device).eval()
    for m in (vision_model, text_model):
        for p in m.parameters():
            p.requires_grad = False

    # Probe joint dim from a small text forward — both towers share it.
    with torch.no_grad():
        dummy = text_tokenizer(["probe"], return_tensors="pt").to(device)
        wrap_text = _NomicTextWrap(text_model)
        joint_dim = int(wrap_text(**dummy).pooler_output.shape[-1])

    clip_vit = _NomicVisionWrap(vision_model).to(device)
    clip_text_encoder = _NomicTextWrap(text_model).to(device)
    clip_tokenizer = text_tokenizer
    clip_vit_processor = _NomicImageProcessor(vision_processor)
    visual_projection = _IdentityWithDim(joint_dim).to(device)
    text_projection = _IdentityWithDim(joint_dim).to(device)
    return (clip_vit, clip_text_encoder,
            clip_tokenizer, clip_vit_processor,
            visual_projection, text_projection)
