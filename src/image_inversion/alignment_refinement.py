from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F


ConfidenceMode = Literal["max_prob", "margin", "expected_cos"]


@dataclass
class SparseEStepResult:
    weights: torch.Tensor
    targets_tilde: torch.Tensor
    confidence: torch.Tensor
    selected_cosine: torch.Tensor


def pad_target_sets(target_sets: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a variable-size target set per example.

    Args:
        target_sets: length-N list of tensors shaped (K_i, D).

    Returns:
        targets: (N, K_max, D)
        mask:    (N, K_max), True where a target is real.
    """
    if not target_sets:
        raise ValueError("target_sets must not be empty")
    dim = target_sets[0].shape[-1]
    max_k = max(int(t.shape[0]) for t in target_sets)
    if max_k <= 0:
        raise ValueError("each example needs at least one target")

    dtype = target_sets[0].dtype
    device = target_sets[0].device
    out = torch.zeros(len(target_sets), max_k, dim, dtype=dtype, device=device)
    mask = torch.zeros(len(target_sets), max_k, dtype=torch.bool, device=device)
    for i, targets in enumerate(target_sets):
        if targets.ndim != 2 or targets.shape[1] != dim:
            raise ValueError(
                f"target_sets[{i}] has shape {tuple(targets.shape)}; "
                f"expected (K, {dim})"
            )
        k = targets.shape[0]
        if k == 0:
            raise ValueError(f"target_sets[{i}] is empty")
        out[i, :k] = targets
        mask[i, :k] = True
    return out, mask


def _sparsemax_1d(scores: torch.Tensor) -> torch.Tensor:
    """Sparsemax over one vector. Returns nonnegative weights summing to one."""
    if scores.numel() == 0:
        raise ValueError("sparsemax received an empty score vector")
    z = scores - scores.max()
    zs = torch.sort(z, descending=True).values
    cssv = torch.cumsum(zs, dim=0)
    ks = torch.arange(1, z.numel() + 1, dtype=z.dtype, device=z.device)
    support = 1 + ks * zs > cssv
    k = int(support.sum().item())
    tau = (cssv[k - 1] - 1) / k
    probs = torch.clamp(z - tau, min=0)
    normalizer = probs.sum()
    if normalizer > 0:
        probs = probs / normalizer
    return probs


def masked_sparsemax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sparsemax over the valid entries of each row."""
    if scores.shape != mask.shape:
        raise ValueError(
            f"scores shape {tuple(scores.shape)} != mask shape {tuple(mask.shape)}"
        )
    out = torch.zeros_like(scores)
    for i in range(scores.shape[0]):
        valid = mask[i]
        out[i, valid] = _sparsemax_1d(scores[i, valid])
    return out


def sparse_e_step(
    sources: torch.Tensor,
    target_sets: torch.Tensor,
    target_mask: torch.Tensor,
    W: torch.Tensor,
    tau: float,
    confidence_mode: ConfidenceMode = "max_prob",
) -> SparseEStepResult:
    """Run the sparse target-selection E-step.

    q_ij = sparsemax(cos(v_i W, t_ij) / tau)
    t_tilde_i = sum_j q_ij t_ij
    """
    if tau <= 0:
        raise ValueError("tau must be positive")

    pred = sources @ W
    pred_n = F.normalize(pred.float(), p=2, dim=1, eps=1e-6)
    targets_n = F.normalize(target_sets.float(), p=2, dim=2, eps=1e-6)
    cosine = torch.einsum("bd,bkd->bk", pred_n, targets_n)
    scores = cosine / float(tau)
    q = masked_sparsemax(scores, target_mask)
    targets_tilde = torch.einsum("bk,bkd->bd", q, target_sets)
    selected_cosine = (q * cosine).sum(dim=1)

    if confidence_mode == "max_prob":
        confidence = q.max(dim=1).values
    elif confidence_mode == "margin":
        top2 = torch.topk(q, k=min(2, q.shape[1]), dim=1).values
        if top2.shape[1] == 1:
            confidence = top2[:, 0]
        else:
            confidence = top2[:, 0] - top2[:, 1]
    elif confidence_mode == "expected_cos":
        confidence = ((selected_cosine + 1.0) / 2.0).clamp(min=0.0, max=1.0)
    else:
        raise ValueError(f"Unknown confidence_mode: {confidence_mode}")

    return SparseEStepResult(
        weights=q,
        targets_tilde=targets_tilde,
        confidence=confidence.float(),
        selected_cosine=selected_cosine.float(),
    )


def anchored_weighted_normal_equation(
    sources: torch.Tensor,
    targets_tilde: torch.Tensor,
    confidence: torch.Tensor,
    lambda_reg: float,
    W0: torch.Tensor,
) -> torch.Tensor:
    """Solve the anchored weighted M-step.

    W = (V^T C V + lambda I)^-1 (V^T C T_tilde + lambda W0)

    `lambda_reg` must be > 0; the anchor term λ‖W − W0‖² is what keeps the
    iterates from drifting at small N. (Without it, V^T C V can be rank-
    deficient — passing 0 turns this into an underdetermined least-squares
    problem with no way to pick a sensible solution.)
    """
    if lambda_reg <= 0:
        raise ValueError(
            "lambda_reg must be > 0 for the anchored M-step. "
            "The λ‖W−W0‖² anchor is load-bearing — it pins refinement to the "
            "supervised init at small N. Use a small value (e.g. 1e-4) rather "
            "than 0 if you want a weak anchor."
        )
    if sources.ndim != 2 or targets_tilde.ndim != 2 or W0.ndim != 2:
        raise ValueError("sources, targets_tilde and W0 must be rank-2 tensors")
    if sources.shape[0] != targets_tilde.shape[0]:
        raise ValueError("sources and targets_tilde must have the same row count")
    if sources.shape[0] != confidence.shape[0]:
        raise ValueError("confidence length must match sources")
    if W0.shape != (sources.shape[1], targets_tilde.shape[1]):
        raise ValueError(
            f"W0 shape {tuple(W0.shape)} incompatible with "
            f"sources/targets {(sources.shape[1], targets_tilde.shape[1])}"
        )

    dtype = torch.float32
    V = sources.to(dtype=dtype)
    T = targets_tilde.to(dtype=dtype)
    C = confidence.to(dtype=dtype).clamp(min=0)
    W0 = W0.to(dtype=dtype)
    VtC = V.T * C.unsqueeze(0)
    eye = torch.eye(V.shape[1], dtype=dtype, device=V.device)
    lhs = VtC @ V + float(lambda_reg) * eye
    rhs = VtC @ T + float(lambda_reg) * W0
    return torch.linalg.solve(lhs, rhs)


def init_targets_from_sets(
    target_sets: torch.Tensor,
    target_mask: torch.Tensor,
    strategy: Literal["first", "mean"] = "first",
) -> torch.Tensor:
    if strategy == "first":
        return target_sets[:, 0, :]
    if strategy == "mean":
        denom = target_mask.sum(dim=1, keepdim=True).clamp(min=1).to(target_sets.dtype)
        return (target_sets * target_mask.unsqueeze(-1).to(target_sets.dtype)).sum(dim=1) / denom
    raise ValueError(f"Unknown init target strategy: {strategy}")


def set_alignment_metrics(
    sources: torch.Tensor,
    target_sets: torch.Tensor,
    target_mask: torch.Tensor,
    W: torch.Tensor,
    tau: float,
    confidence_mode: ConfidenceMode = "max_prob",
    image_slot_idx: int | None = None,
) -> dict[str, float]:
    """Compute diagnostic metrics for one (W, sparse-target) configuration.

    Args:
        image_slot_idx: when the target set was assembled with a known
            slot reserved for the image-tower target (A2 image_text mode
            uses slot 0), pass the index here so we can also report what
            fraction of sparsemax mass goes to the image target on
            average. Pass None when no image slot exists (A1, A2 text-only,
            A2 image-only).
    """
    with torch.no_grad():
        e = sparse_e_step(
            sources, target_sets, target_mask, W,
            tau=tau, confidence_mode=confidence_mode,
        )
        pred = sources @ W
        mse = F.mse_loss(pred, e.targets_tilde).item()
        cos = F.cosine_similarity(
            F.normalize(pred.float(), p=2, dim=1, eps=1e-6),
            F.normalize(e.targets_tilde.float(), p=2, dim=1, eps=1e-6),
            dim=1,
        )
        active = (e.weights > 1e-8).sum(dim=1).float()
        out = {
            "mse_to_sparse_target": round(float(mse), 6),
            "cos_to_sparse_target": round(float(cos.mean()), 4),
            "selected_ref_cos": round(float(e.selected_cosine.mean()), 4),
            "confidence_mean": round(float(e.confidence.mean()), 4),
            "confidence_min": round(float(e.confidence.min()), 4),
            "active_targets_mean": round(float(active.mean()), 4),
            "active_targets_std": round(float(active.std(unbiased=False)), 4),
            "active_targets_max": int(active.max().item()),
            "active_targets_p50": round(float(active.median()), 4),
            "fraction_one_active": round(float((active <= 1.0).float().mean()), 4),
        }
        if image_slot_idx is not None and 0 <= image_slot_idx < e.weights.shape[1]:
            mass_on_image = e.weights[:, image_slot_idx]
            out["image_target_share_mean"] = round(float(mass_on_image.mean()), 4)
            out["image_target_share_p50"] = round(float(mass_on_image.median()), 4)
            out["fraction_image_dominant"] = round(
                float((mass_on_image > 0.5).float().mean()), 4
            )
            out["fraction_image_zero"] = round(
                float((mass_on_image < 1e-8).float().mean()), 4
            )
        return out
