"""
Embedding-level defenses against few-shot linear alignment attacks (A2 / A3).

Four defense families are implemented as ablations. The framing of this section
in the paper is "what fails against few-shot linear alignment" — we measure how
much each defense degrades the A2 attack relative to its utility cost, NOT
which defense is best in absolute terms.

  1. spherical_dp        — additive isotropic Gaussian noise N(0, sigma^2 I).
                            Calibrated by sigma. The attacker's linear ridge W
                            averages out zero-mean training noise as 1/N, so
                            this is mostly an attack-quality floor at test
                            time rather than a calibration-breaking defense.

  2. nonlinear_bottleneck — fixed random Gaussian projection followed by ReLU.
                            Linear part is absorbed into the attacker's W;
                            the ReLU is what actually breaks recoverability.
                            keep_dim controls how aggressive the bottleneck is
                            (keep_dim < d_in compresses; equal preserves rank).

  3. lap                  — Laplace LDP for embeddings (Feyisetan et al. style).
                            Adds Gamma(d, eps)-scaled isotropic-direction noise
                            to an L2-normalized embedding. Implementation
                            reuses src.defenses.ldp.LapMech.

  4. pur                  — Purkayastha mechanism: LDP for directional data
                            (Weggenmann et al., CCS'21, Alg.1). Rotates the
                            L2-normalized embedding by a random angle drawn
                            from the LDP-calibrated angular density. Reuses
                            src.defenses.ldp.PurMech.

We deliberately do NOT port SPARSE (Tsai et al., concept-aware Mahalanobis DP):
its differentiable per-dim sensitivity mask is learned by backpropagating
through a trained inverter. A2's pipeline has no differentiable inverter to
backprop through — W is closed-form ridge, the captioner is frozen, the rerank
step is non-differentiable. Adapting SPARSE here would collapse the
concept-aware machinery into data-Mahalanobis DP, which the linear W absorbs.
SPARSE belongs to the trained-inverter defense family and is cited as such.

Defense spec is a short colon-delimited string, parsed by parse_defense_spec:

    "none"
    "spherical_dp:sigma=0.05"
    "spherical_dp:sigma=0.05:renorm=true"
    "nonlinear_bottleneck:seed=0"
    "nonlinear_bottleneck:seed=0:keep_dim=384"
    "lap:c=0.5"            # dimension-normalized: eps = 0.5 * d (preferred)
    "lap:c=0.5:renorm=true"
    "lap:eps=4"            # absolute eps (backward-compat; d-dependent regime)
    "pur:c=0.5"

Defended embeddings are L2-renormalized by default (renorm=true) because both
the downstream W fit and the ZeroCLIP-style scoring assume unit-norm CLIP-space
inputs. Set renorm=false to inspect the raw perturbation.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch
import torch.nn.functional as F

from src.defenses.ldp import LapMech, PurMech


@contextlib.contextmanager
def _seeded_global_rng(seed: int):
    """Temporarily set torch + numpy global RNGs to a known seed and restore
    on exit. Used for the LDP mechanisms in src.defenses.ldp, which sample
    from the default RNGs and don't accept a Generator argument."""
    torch_state = torch.random.get_rng_state()
    if torch.cuda.is_available():
        cuda_state = torch.cuda.random.get_rng_state_all()
    np_state = np.random.get_state()
    try:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        np.random.seed(int(seed) & 0xFFFFFFFF)
        yield
    finally:
        torch.random.set_rng_state(torch_state)
        if torch.cuda.is_available():
            torch.cuda.random.set_rng_state_all(cuda_state)
        np.random.set_state(np_state)


def parse_defense_spec(s: str | None) -> dict:
    """Parse 'type:k1=v1:k2=v2' into a dict with 'type' plus auto-cast kwargs.

    Empty / None / 'none' returns {"type": "none"}. Values are cast to bool
    ('true'/'false'), int, float, or str in that order.
    """
    if s is None:
        return {"type": "none"}
    s = s.strip()
    if not s or s.lower() == "none":
        return {"type": "none"}
    parts = s.split(":")
    out: dict = {"type": parts[0]}
    for p in parts[1:]:
        if "=" not in p:
            raise ValueError(
                f"Bad defense spec fragment {p!r} in {s!r}; expected k=v."
            )
        k, v = p.split("=", 1)
        v_low = v.lower()
        if v_low in ("true", "false"):
            out[k] = v_low == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def _ldp_eps(spec: dict, d: int) -> float:
    """Resolve the LDP epsilon for lap/pur from a spec.

    Both LapMech and PurMech have dimension-dependent noise: the retained
    cosine with the clean embedding is ~ c / sqrt(1 + c^2) where c = eps / d.
    A fixed absolute eps therefore lands in different privacy regimes across
    victims of different embedding dim (clip/nomic d=768, cohere 1536, nvidia
    2048, gemini2 3072). Prefer 'c=' (dimension-normalized: eps = c * d) so a
    single grid means the same privacy/utility point on every victim; 'eps='
    is kept for backward compatibility.
    """
    if "c" in spec:
        return float(spec["c"]) * d
    if "eps" in spec:
        return float(spec["eps"])
    raise ValueError("lap/pur defense spec needs 'c=' (preferred) or 'eps='.")


def apply_defense(
    V: torch.Tensor,
    spec: dict,
    *,
    noise_seed: int = 0,
) -> torch.Tensor:
    """Transform a (N, D) embedding tensor by the given defense spec.

    Returns a new tensor; never mutates V. For spherical_dp, noise_seed
    controls the per-call noise draw — callers should pass DIFFERENT noise
    seeds for calibration vs. target embeddings to get independent noise
    (otherwise the attacker's W absorbs the deterministic shift). For
    nonlinear_bottleneck the projection matrix is determined entirely by
    spec['seed'] and noise_seed is ignored.
    """
    t = spec.get("type", "none")
    if t == "none":
        return V

    if t == "spherical_dp":
        sigma = float(spec["sigma"])
        g = torch.Generator(device=V.device).manual_seed(int(noise_seed))
        noise = torch.randn(
            V.shape, generator=g, device=V.device, dtype=V.dtype,
        ) * sigma
        out = V + noise
        if spec.get("renorm", True):
            out = F.normalize(out, p=2, dim=-1, eps=1e-6)
        return out

    if t == "nonlinear_bottleneck":
        proj_seed = int(spec.get("seed", 0))
        d_in = V.shape[-1]
        d_out = int(spec.get("keep_dim", d_in))
        gP = torch.Generator(device=V.device).manual_seed(proj_seed)
        # 1/sqrt(d_in) scaling keeps the pre-ReLU activations unit-variance,
        # so the post-ReLU L2 norm is comparable to V's.
        P = torch.randn(
            d_in, d_out, generator=gP, device=V.device, dtype=V.dtype,
        ) / (d_in ** 0.5)
        out = F.relu(V @ P)
        if spec.get("renorm", True):
            out = F.normalize(out, p=2, dim=-1, eps=1e-6)
        return out

    if t == "lap":
        eps = _ldp_eps(spec, V.shape[-1])
        with _seeded_global_rng(noise_seed):
            out = LapMech(V, eps)
        if spec.get("renorm", True):
            out = F.normalize(out, p=2, dim=-1, eps=1e-6)
        return out

    if t == "pur":
        eps = _ldp_eps(spec, V.shape[-1])
        with _seeded_global_rng(noise_seed):
            out = PurMech(V, eps)
        # PurMech already lives on the unit sphere by construction, but we
        # re-normalize for numerical safety (matches spherical_dp behavior).
        if spec.get("renorm", True):
            out = F.normalize(out, p=2, dim=-1, eps=1e-6)
        return out

    raise ValueError(f"Unknown defense type: {t!r}")


def defense_tag(spec: dict) -> str:
    """Filesystem-safe short slug for naming per-defense output dirs."""
    t = spec.get("type", "none")
    if t == "none":
        return "def-none"
    if t == "spherical_dp":
        s = str(spec["sigma"]).replace(".", "p").replace("-", "m")
        return f"def-sphdp-s{s}"
    if t == "nonlinear_bottleneck":
        seed = spec.get("seed", 0)
        kd = spec.get("keep_dim", "full")
        return f"def-nlb-s{seed}-d{kd}"
    if t in ("lap", "pur"):
        if "c" in spec:
            v = "c" + str(spec["c"]).replace(".", "p").replace("-", "m")
        else:
            v = "e" + str(spec["eps"]).replace(".", "p").replace("-", "m")
        return f"def-{t}-{v}"
    return f"def-{t}"


def defense_spec_str(spec: dict) -> str:
    """Round-trippable spec string for CSV / metrics output. Inverse of
    parse_defense_spec for the canonical defense shapes."""
    if spec.get("type", "none") == "none":
        return "none"
    parts = [spec["type"]]
    for k, v in spec.items():
        if k == "type":
            continue
        if isinstance(v, bool):
            parts.append(f"{k}={'true' if v else 'false'}")
        else:
            parts.append(f"{k}={v}")
    return ":".join(parts)
