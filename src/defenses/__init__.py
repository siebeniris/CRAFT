"""Modular embedding defenses for the inversion-attack evaluation pipeline.

Each defense takes a (N, D) tensor and returns a defended (N, D) tensor.
Stateful defenses (shuffle, WET) cache state on the Defense object so the
same transform is reused across alignment-fit and inversion calls.

Usage in the eval pipeline:

    from src.defenses import Defense

    defense = Defense.from_args(
        name="gaussian", dim=512, noise_level=0.05, seed=42
    )
    defended = defense.apply(embeddings)        # (N, D) -> (N, D)

The Defense object is constructed once per run and passed into the inverter
(see CrossImageAlignedInverter / AlignedDecoderInverter); it is then applied
to the embedding right before the decoder consumes it. Stateful defenses
(shuffle, WET) initialize their cached state in `from_args` so the same
permutation / circulant matrix is applied every call.
"""

from __future__ import annotations

from typing import Optional

import torch

from .gaussian_noise import dp_guassian_embeddings, insert_gaussian_noise
from .ldp import LapMech, PurMech
from .WET import get_transformation_matrix_cyclic, transform_X


DEFENSE_NAMES = (
    "none",
    "gaussian",
    "dp_gaussian",
    "lap",
    "pur",
    "shuffle",
    "wet",
)


class Defense:
    """Stateful embedding-space defense.

    Build via ``Defense.from_args(name, dim, **params)`` so any one-shot
    state (a permutation for ``shuffle``; a circulant matrix for ``wet``)
    is initialized once and reused every time ``apply`` is called.

    Parameters per defense:
      - ``none``                            : (no params)
      - ``gaussian``    noise_level=0.05    : isotropic additive + L2-normalize
      - ``dp_gaussian`` epsilon=1.0,
                        delta=1e-5,
                        sensitivity=2      : (eps,delta)-DP Gaussian mechanism
      - ``lap``         epsilon=1.0         : Laplace LDP on the unit sphere
      - ``pur``         epsilon=1.0         : PurMech LDP for directional data
      - ``shuffle``     (uses seed)         : fixed permutation of dims, L2-normalize
      - ``wet``         k=dim, w=dim        : Watermarking via Embedding Transformation
                                              (Shetty et al. 2024) circulant T
    """

    def __init__(self, name: str, params: Optional[dict] = None,
                 state: Optional[dict] = None, dim: Optional[int] = None,
                 seed: int = 42):
        if name not in DEFENSE_NAMES:
            raise ValueError(
                f"unknown defense {name!r}; options: {DEFENSE_NAMES}"
            )
        self.name = name
        self.params = dict(params or {})
        self.state = dict(state or {})
        self.dim = dim
        self.seed = seed

    @classmethod
    def from_args(cls, name: str, dim: Optional[int] = None,
                  *, seed: int = 42, **params) -> "Defense":
        d = cls(name=name, params=params, state={}, dim=dim, seed=seed)
        d._init_state()
        return d

    def _init_state(self):
        if self.name == "shuffle":
            if self.dim is None:
                raise ValueError("shuffle defense requires `dim` to initialize the permutation")
            g = torch.Generator().manual_seed(self.seed)
            self.state["perm"] = torch.randperm(self.dim, generator=g)
        elif self.name == "wet":
            if self.dim is None:
                raise ValueError("wet defense requires `dim` to build the transform matrix")
            n = self.dim
            k = self.params.get("k", n)
            w = self.params.get("w", n)
            self.state["T"] = get_transformation_matrix_cyclic(w, n, k)

    def __repr__(self):
        return (f"Defense(name={self.name!r}, dim={self.dim}, "
                f"params={self.params}, seed={self.seed})")

    def is_noop(self) -> bool:
        return self.name == "none"

    def apply(self, emb: torch.Tensor) -> torch.Tensor:
        """Apply the defense to a (N, D) tensor and return (N, D)."""
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
            squeeze_back = True
        else:
            squeeze_back = False

        if self.name == "none":
            out = emb
        elif self.name == "gaussian":
            out = insert_gaussian_noise(
                emb.clone(), noise_level=float(self.params.get("noise_level", 0.05))
            )
        elif self.name == "dp_gaussian":
            out = dp_guassian_embeddings(
                emb,
                epsilon=float(self.params.get("epsilon", 1.0)),
                delta=float(self.params.get("delta", 1e-5)),
                sensitivity=float(self.params.get("sensitivity", 2.0)),
            )
        elif self.name == "lap":
            out = LapMech(emb, eps=float(self.params.get("epsilon", 1.0)))
        elif self.name == "pur":
            out = PurMech(emb, eps=float(self.params.get("epsilon", 1.0)))
        elif self.name == "shuffle":
            perm = self.state["perm"].to(emb.device)
            shuffled = emb[:, perm]
            out = shuffled / torch.norm(shuffled, p=2, dim=1, keepdim=True)
        elif self.name == "wet":
            T = self.state["T"].to(emb.device, dtype=emb.dtype)
            out = transform_X(emb, T)
        else:
            raise RuntimeError(f"defense {self.name!r} not implemented")

        return out.squeeze(0) if squeeze_back else out


def build_defense_from_cli(args, dim: Optional[int]) -> Optional[Defense]:
    """Construct a Defense from argparse-style CLI args, or return None.

    Looks for the following attributes on `args`:
      defense, defense_seed, defense_noise, defense_epsilon, defense_delta,
      defense_sensitivity, defense_wet_k, defense_wet_w
    """
    name = getattr(args, "defense", None) or "none"
    if name == "none":
        return None
    seed = int(getattr(args, "defense_seed", 42))
    params = {}
    if name == "gaussian":
        params["noise_level"] = float(getattr(args, "defense_noise", 0.05))
    elif name == "dp_gaussian":
        params["epsilon"] = float(getattr(args, "defense_epsilon", 1.0))
        params["delta"] = float(getattr(args, "defense_delta", 1e-5))
        params["sensitivity"] = float(getattr(args, "defense_sensitivity", 2.0))
    elif name in ("lap", "pur"):
        params["epsilon"] = float(getattr(args, "defense_epsilon", 1.0))
    elif name == "wet":
        if getattr(args, "defense_wet_k", None) is not None:
            params["k"] = int(args.defense_wet_k)
        if getattr(args, "defense_wet_w", None) is not None:
            params["w"] = int(args.defense_wet_w)
    return Defense.from_args(name, dim=dim, seed=seed, **params)
