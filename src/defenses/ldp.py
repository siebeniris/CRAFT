import math

import numpy as np
import torch
from scipy import integrate


# Log of the angular density f(x) = e^(-eps*x) * sin(x)^(d-2). Working in log
# space lets us factor out the (constant in x) f(x*) from the numerator and
# denominator of PurArc's CDF ratio — which is what makes the original linear
# implementation underflow when eps = c*d is large at high d (e.g. c >= 1 at
# d >= 768 puts log f(x*) below -800; the raw exponent returns 0 and the
# bisection sees 0/0 = NaN). The ratio is unchanged by this rescaling.
def _log_f(x: float, d: int, eps: float) -> float:
    s = math.sin(x)
    if s <= 0.0:
        return -math.inf
    return -eps * x + (d - 2) * math.log(s)


# Alg.1 of CCS21 "DP for Directional Data" (Weggenmann et al.), reformulated
# in log space so it survives the eps >> 1 / high-d regime used here (eps = c*d
# with c in {0.1, ..., 8}, d in 768..3072). For eps == 0 the density reduces to
# sin^(d-2) and the mode sits at pi/2.
def PurArc(d, eps):
    x_star = math.atan((d - 2) / eps) if eps > 0 else math.pi / 2
    log_fmax = _log_f(x_star, d, eps)

    def g(x):
        lf = _log_f(x, d, eps) - log_fmax
        # exp underflows below ~-745; clamp so quad sees a clean 0 in the tails.
        return math.exp(lf) if lf > -700.0 else 0.0

    denom, _ = integrate.quad(g, 0, math.pi, limit=200)
    if denom <= 0.0:
        # numerically degenerate — fall back to the mode (cos~1 -> near-clean)
        return x_star

    u = np.random.uniform(0, 1)
    a, b = 0.0, math.pi
    for _ in range(40):
        theta = 0.5 * (a + b)
        num, _ = integrate.quad(g, 0, theta, limit=200)
        y = num / denom
        if y < u:
            a = theta
        else:
            b = theta
    return theta


def PurMech(sentence_embeddings, eps):
    sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, dim=-1)
    n = sentence_embeddings.size(0)
    d = sentence_embeddings.size(1)
    direct = torch.randn((n, d), device=sentence_embeddings.device, requires_grad=False)
    direct_update = direct - torch.sum(direct * sentence_embeddings, dim=-1, keepdim=True) * sentence_embeddings
    direct_update = torch.nn.functional.normalize(direct_update, dim=-1)
    theta = torch.tensor([[PurArc(d, eps)] * d for _ in range(n)], dtype=torch.float, device=sentence_embeddings.device,
                         requires_grad=False)
    noisy_embedd = torch.cos(theta) * sentence_embeddings + torch.sin(theta) * direct_update
    return noisy_embedd


def LapMech(sentence_embeddings, eps):
    sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, dim=-1)
    n = sentence_embeddings.size(0)
    d = sentence_embeddings.size(1)
    scale = torch.distributions.gamma.Gamma(d, eps).sample((n,)).to(sentence_embeddings.device)
    noise = torch.randn((n, d), device=sentence_embeddings.device, requires_grad=False)
    noise = torch.nn.functional.normalize(noise, dim=-1)
    sentence_embeddings = sentence_embeddings + scale.unsqueeze(-1) * noise
    return sentence_embeddings