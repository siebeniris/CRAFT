"""
Text-domain actor-critic refinement loop.

A frozen causal LM acts as the *actor* (proposes caption variations) and a
frozen CLIP scorer acts as the *critic* (scores variations against the image
embedding). The LM never sees the image; CLIP provides scalar feedback that
grounds the search.

    Init: generate K seed captions via `seed_decode_fn` (e.g. ad_beam output)
    Loop:
        score with CLIP -> pick top-1 (per example), keep running argmax
        prompt LM with top-1 + a few alternates -> n_proposals new captions
        rescore -> next iteration
    Return: per-example best caption found across all iterations.

Pure function over (seed_decode_fn, lm, lm_tokenizer, clip_score_text). State
lives entirely in tensors; the function does not mutate any module weights.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional

import torch


DEFAULT_PROMPT_TEMPLATE = (
    "I am trying to describe an unseen image. My current best guess is:\n"
    "  \"{best}\"\n"
    "Other plausible guesses were:\n{others}\n"
    "Brainstorm {n} new short captions that combine these concepts or "
    "explore related visual details. Output one caption per line, no numbering."
)


def _format_others(captions: List[str]) -> str:
    return "\n".join(f"  - \"{c}\"" for c in captions) if captions else "  (none)"


def _parse_lm_output(text: str, n_max: int) -> List[str]:
    """Strip numbering/bullets and dedupe, returning at most n_max captions."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    cleaned: List[str] = []
    seen = set()
    for ln in lines:
        ln = re.sub(r"^[\-\*\d\.\)\(]+\s*", "", ln).strip().strip('"').strip()
        if not ln or ln in seen:
            continue
        seen.add(ln)
        cleaned.append(ln)
        if len(cleaned) >= n_max:
            break
    return cleaned


@torch.no_grad()
def _lm_propose(
    lm,
    lm_tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    temperature: float,
) -> List[str]:
    """Run the LM on a batch of prompts; return one decoded string per prompt."""
    lm_tokenizer.padding_side = "left"
    enc = lm_tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(lm.device)
    out = lm.generate(
        **enc,
        do_sample=temperature > 0.0,
        temperature=max(temperature, 1e-5),
        top_p=0.95,
        max_new_tokens=max_new_tokens,
        pad_token_id=lm_tokenizer.pad_token_id or lm_tokenizer.eos_token_id,
        eos_token_id=lm_tokenizer.eos_token_id,
    )
    prompt_len = enc["input_ids"].size(1)
    gen_only = out[:, prompt_len:]
    return lm_tokenizer.batch_decode(gen_only, skip_special_tokens=True)


@torch.no_grad()
def llm_refine_generate(
    *,
    seed_captions: List[List[str]],            # per-example: K seed captions (text)
    seed_scores: torch.Tensor,                 # (B, K) CLIP scores of seeds
    lm,                                        # frozen causal LM
    lm_tokenizer,
    clip_image_emb: torch.Tensor,              # (B, D_clip) per-example targets
    clip_score_fn: Callable[[List[str], torch.Tensor], torch.Tensor],
    # ^^ takes (texts, single_image_emb (D_clip,)) -> (n,) higher=better
    n_iter: int = 3,
    n_proposals: int = 10,
    n_alternates: int = 3,
    temperature: float = 0.7,
    max_new_tokens: int = 64,
    prompt_template: Optional[str] = None,
) -> List[str]:
    """
    Returns the best caption per example after `n_iter` refinement rounds.

    `seed_captions` and `seed_scores` carry the initial pool (e.g. from
    `ad_beam` with num_return_sequences=K). Each example's best seed is the
    starting point.
    """
    if not seed_captions:
        return []
    template = prompt_template or DEFAULT_PROMPT_TEMPLATE
    B = len(seed_captions)
    assert seed_scores.shape[0] == B

    # Pick initial best per example.
    best_idx = seed_scores.argmax(dim=1)
    best_caps: List[str] = [seed_captions[i][int(best_idx[i])] for i in range(B)]
    best_scores = seed_scores.gather(1, best_idx.unsqueeze(1)).squeeze(1).clone()

    # Other top alternates per example (excluding best).
    def _alternates(i: int) -> List[str]:
        scored = list(enumerate(seed_captions[i]))
        scored.sort(key=lambda kv: float(seed_scores[i, kv[0]]), reverse=True)
        out = []
        for idx, cap in scored:
            if idx == int(best_idx[i]):
                continue
            out.append(cap)
            if len(out) >= n_alternates:
                break
        return out

    alternates_per_example: List[List[str]] = [_alternates(i) for i in range(B)]

    for _ in range(n_iter):
        prompts = [
            template.format(
                best=best_caps[i],
                others=_format_others(alternates_per_example[i]),
                n=n_proposals,
            )
            for i in range(B)
        ]
        decoded = _lm_propose(
            lm=lm, lm_tokenizer=lm_tokenizer, prompts=prompts,
            max_new_tokens=max_new_tokens, temperature=temperature,
        )

        any_improved = False
        for i in range(B):
            proposals = _parse_lm_output(decoded[i], n_max=n_proposals)
            if not proposals:
                continue
            scores_i = clip_score_fn(proposals, clip_image_emb[i])
            top = int(scores_i.argmax())
            if float(scores_i[top]) > float(best_scores[i]):
                # Promote: previous best becomes an alternate, new wins.
                alternates_per_example[i] = (
                    [best_caps[i]] + alternates_per_example[i]
                )[:n_alternates]
                best_caps[i] = proposals[top]
                best_scores[i] = scores_i[top]
                any_improved = True

        if not any_improved:
            break

    return best_caps
