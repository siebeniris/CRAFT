"""
Step-level adversarial beam search.

Generic beam loop closely modeled on
collinzrj/adversarial_decoding/llm/beam_search.py: at each step expand each
beam by top-k LM candidates, ask a CombinedScorer to score the (B*K)
expansions, keep the top `beam_width` per batch row.

The LM is abstracted as a `next_token_fn(prefixes) -> per_prefix list of
(token_id, logp)` so the same loop works for image-conditioned T5 (Approach 1
hybrid) and for a frozen causal LM (zero-shot).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .scorers import CombinedScorer

# Type alias: a function taking [list of token-id sequences] and returning,
# for each input, a list of (next_token_id, log_prob) of length up to top_k.
NextTokenFn = Callable[[List[List[int]]], List[List[Tuple[int, float]]]]


@dataclass
class Beam:
    token_ids: List[int]
    lm_logp_sum: float = 0.0
    lm_tokens: int = 0
    score: float = 0.0
    finished: bool = False

    def text(self, tokenizer) -> str:
        return tokenizer.decode(self.token_ids, skip_special_tokens=True)


@dataclass
class BeamGroup:
    """One per batch row. Holds live beams + best finished beam so far."""
    beams: List[Beam]
    best_finished: Optional[Beam] = None
    context_b_idx: int = 0  # which row of the per-batch context this group uses


def _select_top_k(logits: torch.Tensor, top_k: int, top_p: float,
                  exclude_ids: Optional[List[int]] = None
                  ) -> List[Tuple[int, float]]:
    """
    Return up to `top_k` (token_id, log_prob) for a single 1D logits vector,
    after optional nucleus (top_p) and id-exclusion filtering.
    """
    if exclude_ids:
        logits = logits.clone()
        logits[exclude_ids] = float("-inf")
    logp = F.log_softmax(logits, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_logp, sorted_idx = torch.sort(logp, descending=True)
        probs = sorted_logp.exp()
        cum = probs.cumsum(dim=-1)
        keep_mask = cum <= top_p
        keep_mask[0] = True  # always keep top-1
        sorted_logp = sorted_logp[keep_mask]
        sorted_idx = sorted_idx[keep_mask]
        k = min(top_k, sorted_logp.size(0))
        return [(int(sorted_idx[i].item()), float(sorted_logp[i].item()))
                for i in range(k)]
    topv, topi = torch.topk(logp, k=min(top_k, logp.size(0)))
    return [(int(topi[i].item()), float(topv[i].item())) for i in range(topv.size(0))]


def _gather_context_rows(context: Dict[str, torch.Tensor],
                         row_indices: List[int]) -> Dict[str, torch.Tensor]:
    """Build a context for a flattened beam list by gathering the appropriate
    rows of each per-batch tensor."""
    if not row_indices:
        return {}
    idx = torch.as_tensor(row_indices, dtype=torch.long)
    out: Dict[str, torch.Tensor] = {}
    for k, v in context.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v
            continue
        out[k] = v.index_select(0, idx.to(v.device))
    return out


def adversarial_beam_search(
    *,
    next_token_fn: NextTokenFn,
    scorer: CombinedScorer,
    tokenizer,
    per_batch_context: Dict[str, torch.Tensor],
    batch_size: int,
    beam_width: int = 5,
    max_steps: int = 32,
    top_k: int = 10,
    top_p: float = 1.0,
    eos_token_id: Optional[int] = None,
    init_token_ids: Optional[List[int]] = None,
    sentence_terminators: Tuple[str, ...] = (".", "?", "!", "\n"),
    length_norm: float = 1.0,
    verbose: bool = False,
) -> List[Beam]:
    """
    Run beam search; returns one Beam per batch row (the best finished one,
    falling back to the highest-scored live beam at termination).

    `per_batch_context` holds tensors of shape (batch_size, ...). The scorer
    is invoked with a context whose tensors have shape (num_live_beams, ...).
    """
    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id
    init_tokens = list(init_token_ids) if init_token_ids else []

    groups = [
        BeamGroup(
            beams=[Beam(token_ids=list(init_tokens))],
            context_b_idx=b,
        )
        for b in range(batch_size)
    ]

    for step in range(max_steps):
        # Collect all live beams across batch rows.
        flat_prefixes: List[List[int]] = []
        flat_owners: List[Tuple[int, int]] = []  # (group_idx, beam_idx)
        for gi, g in enumerate(groups):
            for bi, beam in enumerate(g.beams):
                if beam.finished:
                    continue
                flat_prefixes.append(beam.token_ids)
                flat_owners.append((gi, bi))
        if not flat_prefixes:
            break

        # LM expansion: per prefix, get up to top_k (token_id, logp) candidates.
        lm_candidates = next_token_fn(flat_prefixes)
        assert len(lm_candidates) == len(flat_prefixes), (
            f"next_token_fn returned {len(lm_candidates)} entries for "
            f"{len(flat_prefixes)} prefixes"
        )

        # Build expanded candidate beams.
        expanded: List[Tuple[int, Beam]] = []  # (group_idx, new_beam)
        expanded_rows: List[int] = []  # per-batch context row for each
        for (gi, bi), top_per_prefix in zip(flat_owners, lm_candidates):
            parent = groups[gi].beams[bi]
            for tok, logp in top_per_prefix:
                new_beam = Beam(
                    token_ids=parent.token_ids + [tok],
                    lm_logp_sum=parent.lm_logp_sum + logp,
                    lm_tokens=parent.lm_tokens + 1,
                    score=0.0,
                    finished=(tok == eos_token_id),
                )
                expanded.append((gi, new_beam))
                expanded_rows.append(groups[gi].context_b_idx)

        if not expanded:
            break

        # Score every expansion.
        texts = [b.text(tokenizer) for _, b in expanded]
        ctx = _gather_context_rows(per_batch_context, expanded_rows)
        # Provide an LM signal too — length-normalized log-prob of each beam.
        lm_seq_scores = torch.tensor(
            [b.lm_logp_sum / max(b.lm_tokens, 1) ** length_norm for _, b in expanded],
            dtype=torch.float32,
        )
        ctx["lm_sequence_scores"] = lm_seq_scores
        scores = scorer.score(texts, ctx)
        scores = scores.detach().cpu().tolist()
        for (gi, beam), s in zip(expanded, scores):
            beam.score = float(s)
            # Detect "natural sentence end" so we record finalists even pre-EOS.
            if not beam.finished and beam.token_ids:
                tail = tokenizer.decode(beam.token_ids[-1:], skip_special_tokens=True)
                if any(tail.endswith(t) for t in sentence_terminators):
                    beam.finished = True

        # Per group: track best finished, then prune live beams to top beam_width.
        group_to_expansions: Dict[int, List[Beam]] = {}
        for gi, beam in expanded:
            group_to_expansions.setdefault(gi, []).append(beam)

        for gi, exps in group_to_expansions.items():
            exps.sort(key=lambda b: b.score, reverse=True)
            for b in exps:
                if b.finished:
                    cur = groups[gi].best_finished
                    if cur is None or b.score > cur.score:
                        groups[gi].best_finished = b
            # Keep only live (unfinished) beams in the active set, but always
            # keep at least one beam so the loop can terminate cleanly.
            live = [b for b in exps if not b.finished][:beam_width]
            if not live:
                live = exps[:1]
            groups[gi].beams = live

        if verbose and step % 4 == 0:
            print(f"[adv-beam step {step}] best_finished[0]="
                  f"{groups[0].best_finished and groups[0].best_finished.text(tokenizer)!r} "
                  f"top_live[0]={groups[0].beams[0].text(tokenizer)!r}")

    # Choose the output for each group.
    out: List[Beam] = []
    for g in groups:
        if g.best_finished is not None:
            out.append(g.best_finished)
        else:
            g.beams.sort(key=lambda b: b.score, reverse=True)
            out.append(g.beams[0])
    return out


# ---------------------------------------------------------------------------
# next_token_fn factories
# ---------------------------------------------------------------------------


def make_t5_next_token_fn(
    t5_model,
    encoder_outputs,                    # ModelOutput from t5.encoder(...)
    encoder_attention_mask: torch.Tensor,
    decoder_start_token_id: int,
    top_k: int = 10,
    top_p: float = 1.0,
    exclude_ids: Optional[List[int]] = None,
    repetition_penalty: float = 1.0,
):
    """
    Build a NextTokenFn for a T5 model whose encoder outputs are fixed (the
    image-projected sequence). Each call decodes a single step from given
    prefixes (which become the decoder input ids).
    """
    device = encoder_outputs.last_hidden_state.device
    enc_hidden = encoder_outputs.last_hidden_state           # (B_total, S, D)
    enc_mask = encoder_attention_mask                        # (B_total, S)

    @torch.no_grad()
    def fn(prefixes: List[List[int]]) -> List[List[Tuple[int, float]]]:
        if not prefixes:
            return []
        bsz = len(prefixes)
        if enc_hidden.size(0) != bsz:
            # Caller must have already aligned encoder outputs to live beams.
            raise ValueError(
                f"encoder_outputs batch ({enc_hidden.size(0)}) does not match "
                f"prefix batch ({bsz})"
            )
        # Decoder input = decoder_start_token + previously generated tokens.
        max_len = max(len(p) for p in prefixes) + 1
        dec_ids = torch.full((bsz, max_len), 0, dtype=torch.long, device=device)
        for i, p in enumerate(prefixes):
            dec_ids[i, 0] = decoder_start_token_id
            for j, t in enumerate(p):
                dec_ids[i, j + 1] = t
        # Pad-mask: T5 decoder uses causal mask internally; we just feed a
        # contiguous prefix of decoder_input_ids (no padding, since all live
        # beams have the same step count).
        outputs = t5_model(
            encoder_outputs=encoder_outputs,
            attention_mask=enc_mask,
            decoder_input_ids=dec_ids,
            use_cache=False,
        )
        logits = outputs.logits[:, -1, :]                    # (B, V)
        if repetition_penalty != 1.0:
            for i, p in enumerate(prefixes):
                if not p:
                    continue
                idx = torch.tensor(p, device=device)
                logits[i, idx] = logits[i, idx] / repetition_penalty
        return [_select_top_k(logits[i], top_k=top_k, top_p=top_p,
                              exclude_ids=exclude_ids)
                for i in range(bsz)]

    return fn


def make_causal_next_token_fn(
    causal_lm,
    tokenizer,
    prompt_token_ids: List[List[int]],   # one per batch row
    top_k: int = 10,
    top_p: float = 1.0,
    exclude_ids: Optional[List[int]] = None,
    repetition_penalty: float = 1.0,
):
    """
    Build a NextTokenFn for a causal LM. `prompt_token_ids[r]` is the prompt
    prefix for batch row r; live beams append their own generated tokens to it.
    """
    device = next(causal_lm.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    # Map each beam to its row's prompt via index lookup. Caller is expected
    # to interleave prompts already if there are multiple beams per row.
    @torch.no_grad()
    def fn(prefixes: List[List[int]]) -> List[List[Tuple[int, float]]]:
        if not prefixes:
            return []
        bsz = len(prefixes)
        full = [list(prompt_token_ids[i]) + list(prefixes[i]) for i in range(bsz)]
        max_len = max(len(s) for s in full)
        ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for i, s in enumerate(full):
            # Left-pad so the last position is the most-recent token.
            offset = max_len - len(s)
            ids[i, offset:] = torch.tensor(s, dtype=torch.long, device=device)
            attn[i, offset:] = 1
        outputs = causal_lm(input_ids=ids, attention_mask=attn, use_cache=False)
        logits = outputs.logits[:, -1, :]
        if repetition_penalty != 1.0:
            for i in range(bsz):
                seen = full[i]
                if not seen:
                    continue
                idx = torch.tensor(seen, device=device)
                logits[i, idx] = logits[i, idx] / repetition_penalty
        return [_select_top_k(logits[i], top_k=top_k, top_p=top_p,
                              exclude_ids=exclude_ids)
                for i in range(bsz)]

    return fn
