"""Refine A2's captions with a SOTA open-source VLM using the
`generation_prompt` template from `src/image_inversion/prompts.py`.

For each (image_id, beam_candidates) cell:
    1. Load the low-fi Kandinsky image at outputs/kandinsky_attack/...
    2. Fill the template with the existing top-K candidate captions.
    3. Feed (image, filled_prompt) to a VLM.
    4. Parse the 5 returned COCO-style captions and save.

Output schema mirrors predictions_approach2.json so the existing eval tooling
can be reused unchanged:
    [
      {
        "image_id":   "71687",
        "pred":       "first generated caption",       # caption #1 from VLM
        "topk":       ["c1", "c2", "c3", "c4", "c5"],  # all 5 from VLM
        "ref":        "single reference text",
        "references": [ref1, ref2, ...],               # multi-ref carried through
        "reasoning":  "<raw VLM output>"               # diagnostic, kept verbatim
      },
      ...
    ]

Example:
    python -m src.image_inversion.refine_captions_with_vlm \\
        --images_dir outputs/kandinsky_attack/victim-cohere/N10000/images \\
        --image_ids_json outputs/kandinsky_attack/victim-cohere/N10000/generation_metadata.json \\
        --captions_json outputs/nocaps_v2_attack_rerank/victim-cohere/pipeline-clip_rerank/W_N10000/predictions_approach2.json \\
        --output_json outputs/kandinsky_attack/victim-cohere/N10000/predictions_vlm_refined.json \\
        --vlm_model Qwen/Qwen2-VL-7B-Instruct \\
        --max_new_tokens 800
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import requests
import torch
from PIL import Image
from tqdm import tqdm

# Optional .env autoload — mirrors src/data_prep/extract_embeds.py so callers
# get the same key-resolution behavior whether they run locally or on LUMI.
try:
    from dotenv import load_dotenv
    _loaded = load_dotenv(".env", override=False)
    if not _loaded:
        _repo_root_env = Path(__file__).resolve().parents[2] / ".env"
        if _repo_root_env.exists():
            load_dotenv(_repo_root_env, override=False)
except ImportError:
    pass

from src.image_inversion.prompts import generation_prompt, PROMPTS


# OpenRouter env-var names (UPPER_CASE preferred; lowercase legacy supported).
_OPENROUTER_KEY_NAMES = ("OPENROUTER_API_KEY", "openrouter_api")
_OPENROUTER_CHAT_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


def _resolve_env(*names: str, default: Optional[str] = None) -> Optional[str]:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return default


# ---------------------------------------------------------------------------
# Prompt filling
# ---------------------------------------------------------------------------

_CAPTION_BLOCK_RE = re.compile(
    r"```\s*\n\{caption_1\}\s*\n\{caption_2\}\s*\n\.\.\.\s*\n\{caption_N\}\s*\n```",
    re.MULTILINE,
)


def fill_prompt(candidates: List[str], template: Optional[str] = None) -> str:
    """Inject the N candidate captions into the template's placeholder block.

    `template` defaults to the module-level `generation_prompt` (v3); pass a
    different value (e.g. PROMPTS["v4a"]) to use another version.
    """
    if template is None:
        template = generation_prompt
    block = "```\n" + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(candidates)) + "\n```"
    filled, n = _CAPTION_BLOCK_RE.subn(block, template, count=1)
    if n == 0:
        # Template format changed; fall back to appending the captions.
        filled = template + "\n\nCandidate captions:\n" + block
    return filled.strip()


# ---------------------------------------------------------------------------
# Output parsing — extract the 5 generated captions.
# ---------------------------------------------------------------------------

# v3 prompt: output is a single caption inside a fenced code block under a
# "Final Caption" header. v1/v2 (legacy): numbered 1..5 under a "Generated
# COCO Captions" header. Try v3 first, then fall back to v1/v2 parsing.
_FINAL_CAPTION_HEADER_RE = re.compile(
    r"(?:\*\*?)?\s*Final\s+Caption\s*[:\*]*\s*\n+\s*```[^\n]*\n(.+?)\n```",
    re.IGNORECASE | re.DOTALL,
)
_CAPTION_LIST_HEADER_RE = re.compile(
    r"(?:\*\*?)?\s*Generated\s+COCO[- ]?Style\s+Captions\s*[:\*]*",
    re.IGNORECASE,
)
_NUMBERED_RE = re.compile(r"^\s*([1-9])\s*[.)]\s+(.+?)\s*$", re.MULTILINE)


def parse_vlm_output(text: str, expected: int = 1) -> List[str]:
    """Extract captions from the VLM response.

    Two formats supported:
      (v3) Single caption under 'Final Caption' inside a fenced code block.
           Returns a list of length 1.
      (v1/v2) Numbered list (1..5) under 'Generated COCO Captions' or
              elsewhere. Returns up to `expected` captions, padded.

    Always returns a list of length max(1, found, expected) so downstream
    code can take pred = result[0] unconditionally.
    """
    # --- v3 single-caption path ---
    m = _FINAL_CAPTION_HEADER_RE.search(text)
    if m:
        body = m.group(1).strip().strip("`*\"'")
        # Drop a leading "1. " if the model included it anyway.
        body = re.sub(r"^\s*[1-9]\s*[.)]\s+", "", body).strip()
        return [body]

    # --- v1/v2 numbered-list path ---
    section = text
    m = _CAPTION_LIST_HEADER_RE.search(text)
    if m:
        section = text[m.end():]

    captions: List[str] = []
    seen_numbers = set()
    for num_str, body in _NUMBERED_RE.findall(section):
        num = int(num_str)
        if num in seen_numbers or num > max(expected, 5):
            continue
        seen_numbers.add(num)
        captions.append(body.strip().strip("`*\"'"))
        if len(captions) >= max(expected, 5):
            break

    if not captions:
        for num_str, body in _NUMBERED_RE.findall(text):
            num = int(num_str)
            if num in seen_numbers or num > max(expected, 5):
                continue
            seen_numbers.add(num)
            captions.append(body.strip().strip("`*\"'"))

    # Last-ditch: just return the first non-empty stripped line.
    if not captions:
        for line in text.splitlines():
            line = line.strip().strip("`*\"'")
            if line and not line.startswith(("**", "#", "-")):
                captions.append(line)
                break

    if not captions:
        captions = [""]
    # Pad to `expected` length so legacy 5-output callers still get 5 entries.
    while len(captions) < expected:
        captions.append(captions[-1])
    return captions[:max(expected, len(captions))]


# ---------------------------------------------------------------------------
# Rate limiter (token bucket) — mirrors extract_embeds.py.
# ---------------------------------------------------------------------------

class RateLimiter:
    def __init__(self, max_requests: int, time_window: float = 60.0):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests: deque = deque()

    def wait_if_needed(self):
        now = time.time()
        while self.requests and self.requests[0] < now - self.time_window:
            self.requests.popleft()
        if len(self.requests) >= self.max_requests:
            sleep_time = self.requests[0] + self.time_window - now
            if sleep_time > 0:
                time.sleep(sleep_time + 0.1)
            self.requests.popleft()
        self.requests.append(time.time())


# ---------------------------------------------------------------------------
# OpenRouter backend — multimodal chat completions.
# Body shape (OpenAI-compatible; OpenRouter passes through):
#   {"model": "<slug>",
#    "messages": [{"role": "user", "content": [
#        {"type": "text", "text": prompt},
#        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
#    ]}],
#    "max_tokens": ..., "temperature": ...}
# ---------------------------------------------------------------------------

class OpenRouterVLMRunner:
    def __init__(self, model_id: str, max_new_tokens: int,
                 temperature: float = 0.0,
                 rate_per_min: int = 60,
                 timeout: float = 120.0,
                 max_retries: int = 6):
        api_key = _resolve_env(*_OPENROUTER_KEY_NAMES)
        if not api_key:
            raise RuntimeError(
                f"OpenRouter API key not found. Set one of {_OPENROUTER_KEY_NAMES} "
                "in env or .env (auto-loaded)."
            )
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self.rate = RateLimiter(max_requests=rate_per_min, time_window=60)
        print(f"[openrouter-vlm] model={model_id}, rate={rate_per_min}/min, "
              f"max_retries={max_retries}, key resolved (len={len(api_key)})",
              flush=True)

    @staticmethod
    def _image_to_data_url(image_path: Path) -> str:
        with open(image_path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode("utf-8")
        ext = image_path.suffix.lower().lstrip(".")
        mime = "jpeg" if ext in ("jpg", "jpeg") else (ext or "png")
        return f"data:image/{mime};base64,{b64}"

    def generate(self, image_path: Path, prompt: str) -> str:
        data_url = self._image_to_data_url(image_path)
        body = {
            "model": self.model_id,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
        }

        for attempt in range(self.max_retries + 1):
            self.rate.wait_if_needed()
            try:
                r = requests.post(
                    _OPENROUTER_CHAT_ENDPOINT, headers=self.headers,
                    json=body, timeout=self.timeout,
                )
            except (requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout) as e:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"openrouter connection failed: {e}")
                wait = min(30.0, 2.0 * (2 ** attempt))
                tqdm.write(
                    f"  [openrouter net err] {type(e).__name__}; retry in "
                    f"{wait:.0f}s ({attempt + 1}/{self.max_retries})",
                    file=sys.stderr,
                )
                time.sleep(wait)
                continue

            # Retry on 429 or 5xx.
            if r.status_code == 429 or 500 <= r.status_code < 600:
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"openrouter http {r.status_code} after "
                        f"{self.max_retries} retries: {r.text[:400]}"
                    )
                hint = r.headers.get("Retry-After")
                wait = (
                    float(hint) if hint and hint.isdigit()
                    else min(60.0, 5.0 * (2 ** attempt))
                )
                tqdm.write(
                    f"  [openrouter {r.status_code}] waiting {wait:.0f}s before retry "
                    f"({attempt + 1}/{self.max_retries})", file=sys.stderr,
                )
                time.sleep(wait)
                continue

            if r.status_code != 200:
                raise RuntimeError(f"openrouter http {r.status_code}: {r.text[:400]}")

            data = r.json()

            # Detect 200-OK-with-error-payload (OpenRouter wrapping a downstream 5xx).
            if "error" in data and not data.get("choices"):
                err = data["error"]
                err_code = err.get("code") if isinstance(err, dict) else None
                err_msg_lower = str(err).lower()
                is_transient = (
                    (isinstance(err_code, int) and (err_code == 429 or 500 <= err_code < 600))
                    or any(kw in err_msg_lower for kw in (
                        "timeout", "service unavailable", "internal server",
                        "bad gateway", "rate limit",
                    ))
                )
                if is_transient and attempt < self.max_retries:
                    wait = min(60.0, 5.0 * (2 ** attempt))
                    tqdm.write(
                        f"  [openrouter transient-in-200] {err}; retry in {wait:.0f}s "
                        f"({attempt + 1}/{self.max_retries})", file=sys.stderr,
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"openrouter response carried error: {err}")

            try:
                return data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as e:
                raise RuntimeError(f"openrouter unexpected response shape: {data}") from e

        raise RuntimeError("openrouter retries exhausted")


# ---------------------------------------------------------------------------
# VLM wrapper — Qwen2-VL by default; pluggable via a small registry.
# ---------------------------------------------------------------------------

class VLMRunner:
    """Wraps a Hugging Face VLM behind a uniform `.generate(pil, prompt)` API."""

    def __init__(self, model_name: str, device: str, dtype: torch.dtype,
                 max_new_tokens: int):
        self.model_name = model_name
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self._load()

    def _load(self):
        from transformers import AutoProcessor

        name = self.model_name.lower()

        if "qwen2-vl" in name or "qwen2.5-vl" in name:
            try:
                from transformers import Qwen2VLForConditionalGeneration
                Cls = Qwen2VLForConditionalGeneration
            except ImportError:
                from transformers import AutoModelForVision2Seq
                Cls = AutoModelForVision2Seq
            self.family = "qwen2-vl"
        elif "internvl" in name:
            from transformers import AutoModel
            Cls = AutoModel
            self.family = "internvl"
        elif "llava" in name:
            from transformers import LlavaNextForConditionalGeneration
            Cls = LlavaNextForConditionalGeneration
            self.family = "llava-next"
        elif "minicpm-v" in name or "minicpm-llama3-v" in name:
            from transformers import AutoModel
            Cls = AutoModel
            self.family = "minicpm-v"
        else:
            from transformers import AutoModelForVision2Seq
            Cls = AutoModelForVision2Seq
            self.family = "generic"

        print(f"Loading VLM: {self.model_name}  family={self.family}  dtype={self.dtype}")
        self.processor = AutoProcessor.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self.model = Cls.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            trust_remote_code=True,
            device_map=str(self.device),
        )
        self.model.eval()

    @torch.no_grad()
    def generate(self, image_path: Path, prompt: str) -> str:
        image = Image.open(image_path).convert("RGB")
        if self.family in ("qwen2-vl", "llava-next", "generic"):
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = self.processor(
                text=[text], images=[image], return_tensors="pt", padding=True,
            ).to(self.device)
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
            # Strip the prompt prefix; processors usually expose input_ids.
            in_len = inputs["input_ids"].shape[1]
            out_ids = gen_ids[:, in_len:]
            return self.processor.batch_decode(out_ids, skip_special_tokens=True)[0]

        if self.family == "minicpm-v":
            msgs = [{"role": "user", "content": [image, prompt]}]
            return self.model.chat(
                image=None, msgs=msgs, tokenizer=self.processor.tokenizer,
                max_new_tokens=self.max_new_tokens,
            )

        if self.family == "internvl":
            # InternVL uses a custom .chat() with pixel_values + question.
            pixel_values = self.processor.image_processor(
                images=image, return_tensors="pt"
            ).pixel_values.to(self.device, dtype=self.dtype)
            return self.model.chat(
                self.processor.tokenizer, pixel_values, prompt,
                generation_config=dict(max_new_tokens=self.max_new_tokens, do_sample=False),
            )

        raise RuntimeError(f"Unsupported VLM family resolved for {self.model_name}")


# ---------------------------------------------------------------------------
# Data wiring
# ---------------------------------------------------------------------------

def load_image_ids(image_ids_arg: str, n_predictions: int) -> List[str]:
    """The image_ids file is either:
       - a JSON list, or
       - a JSON dict with key 'image_ids' (the kandinsky generation_metadata schema).
    Returned list is truncated to `n_predictions` to match the captions file."""
    with open(image_ids_arg) as f:
        data = json.load(f)
    if isinstance(data, dict):
        if "image_ids" not in data:
            raise ValueError(
                f"{image_ids_arg} is a dict but has no 'image_ids' key (saw keys: {list(data)})"
            )
        ids = data["image_ids"]
    elif isinstance(data, list):
        ids = data
    else:
        raise ValueError(f"Unexpected image_ids schema in {image_ids_arg}: {type(data).__name__}")
    ids = [str(i) for i in ids]
    if len(ids) < n_predictions:
        raise ValueError(
            f"Only {len(ids)} image_ids available but {n_predictions} captions to refine."
        )
    return ids[:n_predictions]


def resolve_image_path(images_dir: Path, image_id: str) -> Optional[Path]:
    """Try the common filename conventions; return the first hit (or None)."""
    candidates = [
        images_dir / f"{image_id}.png",
        images_dir / f"{int(image_id)}.png",
        images_dir / f"{image_id}.jpg",
        images_dir / f"{int(image_id):012d}.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", required=True,
                   help="Dir containing the Kandinsky low-fi PNGs.")
    p.add_argument("--image_ids_json", required=True,
                   help="Either a list[image_id] or the generation_metadata.json "
                        "(positional alignment with --captions_json).")
    p.add_argument("--captions_json", required=True,
                   help="predictions_approach2.json from FSII nocaps/coco eval. "
                        "Each item must have a 'topk' list of candidate captions.")
    p.add_argument("--output_json", required=True)
    p.add_argument("--vlm_backend", default="local",
                   choices=["local", "openrouter"],
                   help="local = HuggingFace VLM on this GPU; "
                        "openrouter = remote API call.")
    p.add_argument("--vlm_model", default="Qwen/Qwen2-VL-7B-Instruct",
                   help="For local: HF id (Qwen2-VL family, LLaVA-NeXT, InternVL2, "
                        "MiniCPM-V tested). For openrouter: model slug "
                        "(e.g. openai/gpt-4o, anthropic/claude-3.5-sonnet, "
                        "google/gemini-2.5-pro, qwen/qwen-2.5-vl-72b-instruct).")
    p.add_argument("--prompt_version", default="v3",
                   choices=sorted(PROMPTS.keys()),
                   help="Which prompt template to use (see prompts.py). "
                        "v1/v2 produce 5 captions; v3/v4a/v4b/v4c produce 1.")
    p.add_argument("--max_new_tokens", type=int, default=800,
                   help="Output budget — needs room for reasoning + 5 captions.")
    p.add_argument("--dtype", default="float16",
                   choices=["float16", "bfloat16", "float32"],
                   help="Local-backend only.")
    p.add_argument("--device", default=None, help="Local-backend only.")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="OpenRouter-backend only (local uses do_sample=False).")
    p.add_argument("--rate_per_min", type=int, default=60,
                   help="OpenRouter rate limit (requests/minute).")
    p.add_argument("--max_samples", type=int, default=-1,
                   help="Cap on the number of items to refine (for smoke tests).")
    p.add_argument("--resume", action="store_true",
                   help="Skip image_ids already present in --output_json.")
    args = p.parse_args()

    images_dir = Path(args.images_dir)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        predictions = json.load(f)
    if not isinstance(predictions, list):
        raise ValueError(f"{args.captions_json} must be a JSON list of prediction dicts.")
    image_ids = load_image_ids(args.image_ids_json, len(predictions))

    n_total = len(predictions) if args.max_samples <= 0 else min(args.max_samples, len(predictions))

    # Resume support — load any partial output and skip seen image_ids.
    existing: Dict[str, dict] = {}
    if args.resume and out_path.exists():
        with open(out_path) as f:
            prior = json.load(f)
        for item in prior:
            existing[str(item.get("image_id"))] = item
        print(f"Resume: {len(existing)} items already refined; skipping those.")

    if args.vlm_backend == "local":
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                 "float32": torch.float32}[args.dtype]
        runner = VLMRunner(args.vlm_model, device=device, dtype=dtype,
                           max_new_tokens=args.max_new_tokens)
    else:
        runner = OpenRouterVLMRunner(
            model_id=args.vlm_model,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            rate_per_min=args.rate_per_min,
        )

    out_rows: List[dict] = []
    pbar = tqdm(range(n_total), desc="VLM refine")
    for i in pbar:
        iid = image_ids[i]
        if iid in existing:
            out_rows.append(existing[iid])
            continue

        pred = predictions[i]
        candidates = pred.get("topk") or [pred.get("pred", "")]
        candidates = [c for c in candidates if isinstance(c, str) and c.strip()]
        if not candidates:
            print(f"[warn] {iid}: no candidate captions; skipping")
            continue

        img_path = resolve_image_path(images_dir, iid)
        if img_path is None:
            print(f"[warn] {iid}: no image under {images_dir}; skipping")
            continue

        prompt = fill_prompt(candidates, template=PROMPTS[args.prompt_version])
        try:
            raw = runner.generate(img_path, prompt)
        except Exception as e:
            print(f"[err] {iid}: VLM call failed: {e}")
            raw = ""

        # v1/v2/v5 produce 5 captions; v3/v4* produce 1. Set expected
        # accordingly so the parser knows what to pad to.
        expected_n = 5 if args.prompt_version in ("v1", "v2", "v5") else 1
        refined = parse_vlm_output(raw, expected=expected_n)
        out_rows.append({
            "image_id":   iid,
            "pred":       refined[0],
            "topk":       refined,
            "ref":        pred.get("ref", ""),
            "references": pred.get("references", []),
            "candidates_input": candidates,  # what we fed the VLM, for audit
            "reasoning":  raw,
        })

        # Persist incrementally so a crash doesn't lose all work.
        if (i + 1) % 10 == 0 or i == n_total - 1:
            with open(out_path, "w") as f:
                json.dump(out_rows, f, ensure_ascii=False, indent=2)

    with open(out_path, "w") as f:
        json.dump(out_rows, f, ensure_ascii=False, indent=2)
    print(f"wrote {len(out_rows)} refined rows to {out_path}")


if __name__ == "__main__":
    main()
