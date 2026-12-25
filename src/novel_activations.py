"""Activation functions explored and adopted in this project.

Final adopted activation: DNLW-PReLU++ (class ``DNRawEnergyLinearSkip``) --
global divisive normalization over beta-sharpened SiLU whose energy pool also
includes raw channel energy, plus a learnable PReLU skip and a learnable
per-channel linear residual.  See README.md and docs/new-activation-research.md.

Layout:
  * sections 1-12: high-dimensional / prior-driven exploratory candidates
  * sections 13-14: v1 DNLW-SiLU+ (DNLWPlusReLU) and its controls/ablations
  * sections 15-18: v2 candidates (PReLU skip / beta sharpness); v2 final is
    DNLWBetaPReLUSkip (section 17), v1.5 is DNLWPlusPReLUSkip05 (section 16)
  * sections 19-20: v3 candidates; final model DNRawEnergyLinearSkip
    (section 20, alias DNLW-PReLU++)

All modules operate on NCHW tensors (channel dim = 1) and can be dropped
into standard CNN blocks in place of ReLU.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. GroupSort(2): vector-valued activation, a.k.a. MaxMin
#    For every pair of channels (a, b) -> (max(a, b), min(a, b)).
#    High-dimensional generalisation of ReLU / Maxout with no parameters.
# ---------------------------------------------------------------------------
class GroupSort2(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        if c % 2 == 1:  # fall back to identity on the leftover channel
            y = x[:, : c - 1].reshape(n, c // 2, 2, h, w).sort(dim=2, descending=True).values
            y = y.reshape(n, c - 1, h, w)
            return torch.cat([y, x[:, -1:]], dim=1)
        return x.reshape(n, c // 2, 2, h, w).sort(dim=2, descending=True).values.reshape(n, c, h, w)


# ---------------------------------------------------------------------------
# 2. Walsh-Hadamard orthogonal mixing + scalar non-linearity
#    Mixes channels inside groups of g by an orthogonal Hadamard transform,
#    applies the scalar activation, then mixes back.  Zero extra parameters.
# ---------------------------------------------------------------------------
def fwht_group(x: torch.Tensor, g: int = 8) -> torch.Tensor:
    n, c, h, w = x.shape
    if c % g != 0 or (g & (g - 1)) != 0:
        raise ValueError(f"channels={c} must be divisible by power-of-two group size g={g}")
    y = x.reshape(n, c // g, g, h, w)
    step = 1
    while step < g:
        y = y.reshape(n, c // g, g // (2 * step), 2, step, h, w)
        a, b = y[:, :, :, 0], y[:, :, :, 1]
        y = torch.stack((a + b, a - b), dim=3).reshape(n, c // g, g, h, w)
        step *= 2
    return y.reshape(n, c, h, w) / math.sqrt(g)


def hadamard_matrix(g: int) -> torch.Tensor:
    if g < 1 or (g & (g - 1)) != 0:
        raise ValueError("group size must be a power of two")
    h = torch.tensor([[1.0]])
    while h.shape[0] < g:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(g)


class OrthoMixActivation(nn.Module):
    """Hadamard orthogonal mixing -> scalar activation -> inverse mixing."""

    def __init__(self, scalar: str = "gelu", group_size: int = 8):
        super().__init__()
        self.scalar_name = scalar.lower()
        self.group_size = group_size
        self.register_buffer("H", hadamard_matrix(group_size), persistent=False)

    def _scalar(self, x: torch.Tensor) -> torch.Tensor:
        if self.scalar_name == "gelu":
            return F.gelu(x)
        if self.scalar_name == "relu":
            return F.relu(x)
        if self.scalar_name == "silu":
            return F.silu(x)
        raise ValueError(self.scalar_name)

    def _mix(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        g = self.group_size
        z = x.reshape(n, c // g, g, h * w)
        z = torch.matmul(self.H, z)
        return z.reshape(n, c, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self._mix(x)
        z = self._scalar(z)
        return self._mix(z)


# ---------------------------------------------------------------------------
# 3. Divisive Normalization Activation (DNA)
#    f_i(x) = gamma_i * phi(x_i) / sqrt(eps + mean_j phi(x_j)^2)
#    Cross-channel competition inspired by cortical divisive normalization.
# ---------------------------------------------------------------------------
class DivisiveNormActivation(nn.Module):
    def __init__(
        self,
        num_channels: int,
        kind: str = "relu",
        eps: float = 1e-5,
        norm: str = "l2",
    ):
        super().__init__()
        self.kind = kind.lower()
        self.norm = norm.lower()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def _phi(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "relu":
            return F.relu(x)
        if self.kind == "silu":
            return F.silu(x)
        if self.kind == "energy":
            return F.relu(x).pow(2)
        if self.kind in ("cauchy", "laplace", "gumbel"):
            return PriorGLU(self.kind)(x)
        raise ValueError(self.kind)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = self._phi(x)
        if self.norm == "l2":
            denom = torch.sqrt(phi.pow(2).mean(dim=1, keepdim=True) + self.eps)
        elif self.norm == "l1":
            denom = phi.abs().mean(dim=1, keepdim=True) + self.eps
        else:
            raise ValueError(self.norm)
        return self.gamma * phi / denom


# ---------------------------------------------------------------------------
# 4. Adaptive Soft-Shrinkage (ASS)
#    Proximal operator of an L1 prior with learnable per-channel thresholds
#    and biases: f_c(x) = sign(x) * max(|x| - lambda_c, 0) + beta_c,
#    lambda_c = softplus(raw_c).
# ---------------------------------------------------------------------------
class AdaptiveShrinkage(nn.Module):
    def __init__(self, num_channels: int, init_lambda: float = 0.05):
        super().__init__()
        raw = math.log(math.expm1(init_lambda))
        self.raw = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lam = F.softplus(self.raw)
        return torch.sign(x) * F.relu(torch.abs(x) - lam) + self.bias


# ---------------------------------------------------------------------------
# 5. Mixture of Activations (MoA)
#    Per-channel learnable convex combination of several established
#    activations: f_c(x) = sum_k softmax(theta_c)_k * phi_k(x).
# ---------------------------------------------------------------------------
class MixtureOfActivations(nn.Module):
    BASIS = ("relu", "gelu", "silu", "mish")

    def __init__(self, num_channels: int, init: str = "uniform"):
        super().__init__()
        logits = torch.zeros(1, num_channels, len(self.BASIS))  # [1,C,K]
        if init == "silu":
            logits[:, :, self.BASIS.index("silu")] = 2.0
        elif init != "uniform":
            raise ValueError(init)
        self.logits = nn.Parameter(logits)

    @staticmethod
    def _basis_fn(name: str, x: torch.Tensor) -> torch.Tensor:
        if name == "relu":
            return F.relu(x)
        if name == "gelu":
            return F.gelu(x)
        if name == "silu":
            return F.silu(x)
        if name == "mish":
            return x * torch.tanh(F.softplus(x))
        raise ValueError(name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        wts = torch.softmax(self.logits, dim=-1).view(1, c, len(self.BASIS), 1, 1)
        out = None
        for k, name in enumerate(self.BASIS):
            term = wts[:, :, k] * self._basis_fn(name, x)
            out = term if out is None else out + term
        return out


# ---------------------------------------------------------------------------
# 6. Group Soft-Thresholding (GST): proximal operator of group-lasso prior
#    Over groups of g channels: x_g * max(0, 1 - lambda_g / ||x_g||_2).
# ---------------------------------------------------------------------------
class GroupShrink(nn.Module):
    def __init__(self, num_channels: int, group_size: int = 4, init_lambda: float = 0.5):
        super().__init__()
        if num_channels % group_size != 0:
            raise ValueError("num_channels must be divisible by group_size")
        self.group_size = group_size
        self.lam = nn.Parameter(torch.full((1, num_channels // group_size, 1, 1), init_lambda))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        g = self.group_size
        xg = x.reshape(n, c // g, g, h * w)
        norm = torch.sqrt(xg.pow(2).sum(dim=2, keepdim=True) + 1e-8)  # [n,c/g,1,hw]
        scale = F.relu(1.0 - self.lam / norm)
        return (xg * scale).reshape(n, c, h, w)


# ---------------------------------------------------------------------------
# 7. Polar ReLU (modReLU-style complex radial activation)
#    Treat channel pairs as complex numbers z = a + ib; preserve phase and
#    rectify magnitude: f(z) = ReLU(|z| + b) * z / |z|.
# ---------------------------------------------------------------------------
class PolarReLU(nn.Module):
    def __init__(self, num_channels: int, init_bias: float = -0.5):
        super().__init__()
        if num_channels % 2 != 0:
            raise ValueError("num_channels must be even")
        self.bias = nn.Parameter(torch.full((1, num_channels // 2, 1, 1), init_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        z = x.reshape(n, c // 2, 2, h, w)
        a, b = z[:, :, 0], z[:, :, 1]
        r = torch.sqrt(a * a + b * b + 1e-8)
        r_out = F.relu(r + self.bias)
        scale = r_out / r
        out = torch.stack((a * scale, b * scale), dim=2)
        return out.reshape(n, c, h, w)


# ---------------------------------------------------------------------------
# 8. Statistical-prior gated linear units: f(x) = x * F(x)
#    F is the CDF of a heavy-tailed/Laplace prior instead of logistic/Gaussian.
# ---------------------------------------------------------------------------
class PriorGLU(nn.Module):
    def __init__(self, prior: str = "cauchy"):
        super().__init__()
        self.prior = prior.lower()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.prior == "cauchy":
            cdf = 0.5 + torch.atan(x) / math.pi
        elif self.prior == "laplace":
            cdf = 0.5 + 0.5 * torch.sign(x) * (1.0 - torch.exp(-torch.abs(x)))
        elif self.prior == "gumbel":
            cdf = torch.exp(-torch.exp(-x))
        else:
            raise ValueError(self.prior)
        return x * cdf


# ---------------------------------------------------------------------------
# 9. Channel-normalized SiLU (CN-SiLU): LayerNorm across channels at each
#    spatial location followed by SiLU.  Lateral-inhibition / whitening prior.
# ---------------------------------------------------------------------------
class ChannelNormSiLU(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        z = (x - mu) / torch.sqrt(var + self.eps)
        return F.silu(self.gamma * z + self.beta)


# ---------------------------------------------------------------------------
# 10. Spherical SiLU: L2-normalise channel vectors to the unit sphere (times
#     sqrt(C)), then apply SiLU with a learnable channel gain.
# ---------------------------------------------------------------------------
class SphericalSiLU(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.c = num_channels
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps)
        z = x / rms
        return self.gamma * F.silu(z)


# ---------------------------------------------------------------------------
# 11. Divisive-normalization SiLU variants
#     DNSiLUBeta  : per-channel learnable gate slope beta.
#     DNGroupSiLU : normalization within channel groups (local competition).
#     DNLWSiLU    : learnable lateral weights in the normalization pool.
# ---------------------------------------------------------------------------
class DNSiLUBeta(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        denom = torch.sqrt(phi.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * phi / denom


class DNGroupSiLU(nn.Module):
    def __init__(self, num_channels: int, group_size: int = 8, eps: float = 1e-5):
        super().__init__()
        if num_channels % group_size != 0:
            raise ValueError("channels must be divisible by group_size")
        self.g = group_size
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        phi = F.silu(x)
        pg = phi.reshape(n, c // self.g, self.g, h, w)
        denom = torch.sqrt(pg.pow(2).mean(dim=2, keepdim=True) + self.eps)
        out = (pg / denom).reshape(n, c, h, w)
        return self.gamma * out


class DNLWActivation(nn.Module):
    """Divisive normalization with learnable lateral pool weights.

    f_i(x) = gamma_i * phi(x_i) / sqrt(eps + (1/C) * sum_j softplus(w_j) * phi(x_j)^2)
    """

    def __init__(self, num_channels: int, kind: str = "silu", eps: float = 1e-5):
        super().__init__()
        self.kind = kind.lower()
        self.eps = eps
        raw = math.log(math.expm1(1.0))  # softplus(raw) = 1.0
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def _phi(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "relu":
            return F.relu(x)
        if self.kind == "silu":
            return F.silu(x)
        if self.kind in ("cauchy", "laplace", "gumbel"):
            return PriorGLU(self.kind)(x)
        raise ValueError(self.kind)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = self._phi(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * phi / denom


class DNLWSiLU(DNLWActivation):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__(num_channels, kind="silu", eps=eps)


# ---------------------------------------------------------------------------
# 12. DNLW with residual gate: blend normalised and raw SiLU per channel
#     f_i = (1 - g_i) * DN_i + g_i * SiLU(x_i),  g_i = sigmoid(theta_i)
# ---------------------------------------------------------------------------
class DNLWResSiLU(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.theta = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        dn = self.gamma * phi / denom
        g = torch.sigmoid(self.theta)
        return (1.0 - g) * dn + g * phi


# ---------------------------------------------------------------------------
# 13. DNLW-SiLU with learnable ReLU skip (for fine-grained stability):
#     f_i = gamma_i * SiLU(x_i)/d + alpha_i * ReLU(x_i)
# ---------------------------------------------------------------------------
class DNLWPlusReLU(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-5, init_alpha: float = 1.0):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.full((1, num_channels, 1, 1), init_alpha))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        dn = self.gamma * phi / denom
        return dn + self.alpha * F.relu(x)


# ---------------------------------------------------------------------------
# 14. Controls / ablations for DNLW-SiLU+
# ---------------------------------------------------------------------------
class SiLUPlusReLU(nn.Module):
    """Skip-only control (no divisive normalisation, 2C params)."""

    def __init__(self, num_channels: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gamma * F.silu(x) + self.alpha * F.relu(x)


class DNPlusReLU(nn.Module):
    """Divisive normalisation with fixed pool weights w=1 + learnable ReLU skip."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        denom = torch.sqrt(phi.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * phi / denom + self.alpha * F.relu(x)


class DNLWPlusNoGamma(nn.Module):
    """Ablation: fixed gamma=1 (only w and alpha learnable)."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        return phi / denom + self.alpha * F.relu(x)


class DNLWPlusFixAlpha(nn.Module):
    """Ablation: fixed ReLU skip coefficient alpha=1 (w and gamma learnable)."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * phi / denom + F.relu(x)


class DNLWPlusL1(nn.Module):
    """Ablation: L1 denominator instead of L2."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        w = F.softplus(self.raw_w)
        denom = (w * phi.abs()).mean(dim=1, keepdim=True) + self.eps
        return self.gamma * phi / denom + self.alpha * F.relu(x)


class DNLWPlusGroup(nn.Module):
    """Ablation: normalise inside channel groups of size 8 instead of all channels."""

    def __init__(self, num_channels: int, group_size: int = 8, eps: float = 1e-5):
        super().__init__()
        if num_channels % group_size != 0:
            raise ValueError("channels must be divisible by group_size")
        self.g = group_size
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        phi = F.silu(x)
        phig = phi.reshape(n, c // self.g, self.g, h, w)
        wg = F.softplus(self.raw_w).reshape(1, c // self.g, self.g, 1, 1)
        denom = torch.sqrt((wg * phig.pow(2)).mean(dim=2, keepdim=True) + self.eps)
        dn = (phig / denom).reshape(n, c, h, w)
        return self.gamma * dn + self.alpha * F.relu(x)


# ---------------------------------------------------------------------------
# 15. Round-2 candidates: combine global divisive normalisation with stronger
#     skip / base functions (Mish, GELU, PReLU, learnable mixture)
# ---------------------------------------------------------------------------
def _mish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.tanh(F.softplus(x))


class DNBasePlusReLU(nn.Module):
    """Divisive normalization over a smooth base phi, plus learnable ReLU skip."""

    def __init__(self, num_channels: int, base: str = "mish", eps: float = 1e-5):
        super().__init__()
        self.base = base.lower()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def _phi(self, x: torch.Tensor) -> torch.Tensor:
        if self.base == "mish":
            return _mish(x)
        if self.base == "gelu":
            return F.gelu(x)
        if self.base == "silu":
            return F.silu(x)
        raise ValueError(self.base)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = self._phi(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * phi / denom + self.alpha * F.relu(x)


class DNMishPlusReLU(DNBasePlusReLU):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__(num_channels, base="mish", eps=eps)


class DNGELUPlusReLU(DNBasePlusReLU):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__(num_channels, base="gelu", eps=eps)


class DNLWPlusMishSkip(nn.Module):
    """DNLW-SiLU + learnable ReLU skip + learnable Mish skip."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_beta: float = 0.5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.beta = nn.Parameter(torch.full((1, num_channels, 1, 1), init_beta))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * phi / denom + self.alpha * F.relu(x) + self.beta * _mish(x)


class DNLWPlusPReLUSkip(nn.Module):
    """DNLW-SiLU + PReLU-style learnable skip (per-channel positive weight and negative slope)."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.25):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip


class DNLWMixSkip(nn.Module):
    """DNLW-SiLU + learnable global mixture of {ReLU, Mish, GELU, SiLU} skips."""

    BASIS = ("relu", "mish", "gelu", "silu")

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.mix_logits = nn.Parameter(torch.tensor([2.0, 0.0, 0.0, 0.0]))

    @staticmethod
    def _basis(name: str, x: torch.Tensor) -> torch.Tensor:
        if name == "relu":
            return F.relu(x)
        if name == "mish":
            return _mish(x)
        if name == "gelu":
            return F.gelu(x)
        if name == "silu":
            return F.silu(x)
        raise ValueError(name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        dn = self.gamma * phi / denom
        weights = torch.softmax(self.mix_logits, dim=0)
        mix = None
        for k, name in enumerate(self.BASIS):
            term = weights[k] * self._basis(name, x)
            mix = term if mix is None else mix + term
        return dn + self.alpha * mix


# ---------------------------------------------------------------------------
# 16. Round-3: PReLU-skip initializations/combinations and PReLU-normalised residuals
# ---------------------------------------------------------------------------
class DNLWPlusPReLUMishSkip(nn.Module):
    """DNLW-SiLU + learnable PReLU skip + learnable Mish skip."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.25, init_beta: float = 0.5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.beta = nn.Parameter(torch.full((1, num_channels, 1, 1), init_beta))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip + self.beta * _mish(x)


class DNMishPlusPReLUSkip(nn.Module):
    """DN over Mish + learnable PReLU skip."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.25):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = _mish(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip


class DNPReLUResidual(nn.Module):
    """Divisive normalization over PReLU + unnormalized PReLU residual (shared slope)."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.25):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = torch.where(x >= 0, x, self.slope * x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * phi / denom + self.alpha * phi


class DNLWPlusPReLUSkip05(DNLWPlusPReLUSkip):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__(num_channels, eps=eps, init_slope=0.5)


class DNLWPlusPReLUSkip075(DNLWPlusPReLUSkip):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__(num_channels, eps=eps, init_slope=0.75)


class DNLWPlusPReLUSkip10(DNLWPlusPReLUSkip):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__(num_channels, eps=eps, init_slope=1.0)


# ---------------------------------------------------------------------------
# 17. Round-4: decoupled skip weights, learnable SiLU sharpness, mixture base
# ---------------------------------------------------------------------------
class DNLWPlusSplitSkip(nn.Module):
    """DNLW-SiLU + independent learnable positive/negative skip weights."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_neg: float = 0.5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha_pos = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha_neg = nn.Parameter(torch.full((1, num_channels, 1, 1), init_neg))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = F.silu(x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * phi / denom + self.alpha_pos * F.relu(x) - self.alpha_neg * F.relu(-x)


class DNLWBetaPReLUSkip(nn.Module):
    """DNLW with per-channel learnable SiLU sharpness beta + PReLU skip."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip


class DNMixBasePReLUSkip(nn.Module):
    """Divisive normalization over a learnable mix of {SiLU, Mish, GELU} + PReLU skip."""

    BASIS = ("silu", "mish", "gelu")

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.base_logits = nn.Parameter(torch.tensor([2.0, 0.0, 0.0]))

    @staticmethod
    def _basis(name: str, x: torch.Tensor) -> torch.Tensor:
        if name == "silu":
            return F.silu(x)
        if name == "mish":
            return _mish(x)
        if name == "gelu":
            return F.gelu(x)
        raise ValueError(name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bw = torch.softmax(self.base_logits, dim=0)
        phi = None
        for k, name in enumerate(self.BASIS):
            term = bw[k] * self._basis(name, x)
            phi = term if phi is None else phi + term
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip


# ---------------------------------------------------------------------------
# 18. Round-5: fine-grained skip refinements for Food101 margin
# ---------------------------------------------------------------------------
class DNLWBetaSplitSkip(nn.Module):
    """Beta-sharpened SiLU DN + independent learnable positive/negative skips."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_neg: float = 0.5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha_pos = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha_neg = nn.Parameter(torch.full((1, num_channels, 1, 1), init_neg))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * phi / denom + self.alpha_pos * F.relu(x) - self.alpha_neg * F.relu(-x)


class DNLWBetaPReLUMishGate(nn.Module):
    """Beta-PReLU-skip + per-channel gated Mish residual (gate init 0.1)."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.5, init_gate: float = 0.1):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        g = math.log(init_gate / (1.0 - init_gate))
        self.gate_raw = nn.Parameter(torch.full((1, num_channels, 1, 1), g))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        gate = torch.sigmoid(self.gate_raw)
        return self.gamma * phi / denom + self.alpha * skip + gate * _mish(x)


class DoubleDN(nn.Module):
    """Two DN branches (beta-SiLU and PReLU) + PReLU skip."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.5, init_gamma2: float = 0.5):
        super().__init__()
        self.eps = eps
        raw = math.log(math.expm1(1.0))
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), raw))
        self.gamma1 = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.gamma2 = nn.Parameter(torch.full((1, num_channels, 1, 1), init_gamma2))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softplus(self.raw_w)
        phi1 = x * torch.sigmoid(self.beta * x)
        d1 = torch.sqrt((w * phi1.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        phi2 = torch.where(x >= 0, x, self.slope * x)
        d2 = torch.sqrt((w * phi2.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma1 * phi1 / d1 + self.gamma2 * phi2 / d2 + self.alpha * skip


# ---------------------------------------------------------------------------
# 19. Round-6 candidates: local spatial pooling, raw-energy pool, power norm,
#     linear residual skip
# ---------------------------------------------------------------------------
def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


class DNLocalBetaPReLU(nn.Module):
    """Global divisive normalisation whose energy is locally pooled in space.

    e_k = mean_{3x3 neighborhood} phi_k^2   (replicate padding, per position)
    d(x) = sqrt(eps + (1/C) * sum_j softplus(w_j) * e_j)
    f_i(x) = gamma_i * phi_i(x) / d(x) + alpha_i * PReLU_{s_i}(x_i)
    """

    def __init__(self, num_channels: int, eps: float = 1e-5, pool: int = 3,
                 init_slope: float = 0.5):
        super().__init__()
        self.eps = eps
        self.pool = pool
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), _inv_softplus(1.0)))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        pad = self.pool // 2
        p2 = F.pad(phi.pow(2), (pad, pad, pad, pad), mode="replicate")
        pooled = F.avg_pool2d(p2, kernel_size=self.pool, stride=1)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * pooled).mean(dim=1, keepdim=True) + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip


class DNLocal5BetaPReLU(DNLocalBetaPReLU):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__(num_channels, eps=eps, pool=5)


class DNRawEnergyPReLU(nn.Module):
    """Divisive normalisation pooling both phi^2 and raw x^2 energies."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.5,
                 init_v: float = 0.25):
        super().__init__()
        self.eps = eps
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), _inv_softplus(1.0)))
        self.raw_v = nn.Parameter(torch.full((1, num_channels, 1, 1), _inv_softplus(init_v)))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        w = F.softplus(self.raw_w)
        v = F.softplus(self.raw_v)
        energy = (w * phi.pow(2) + v * x.pow(2)).mean(dim=1, keepdim=True)
        denom = torch.sqrt(energy + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip


class DNPowBetaPReLU(nn.Module):
    """Divisive normalisation with non-square-root power p (default 0.25)."""

    def __init__(self, num_channels: int, eps: float = 1e-5, power: float = 0.25,
                 init_slope: float = 0.5):
        super().__init__()
        self.eps = eps
        self.power = power
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), _inv_softplus(1.0)))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        w = F.softplus(self.raw_w)
        energy = (w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps
        denom = energy.pow(self.power)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip


class DNPowLearnPReLU(DNPowBetaPReLU):
    """Same as DNPowBetaPReLU but the power p is a learnable scalar in (0, 1)."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.5):
        super().__init__(num_channels, eps=eps, power=0.5, init_slope=init_slope)
        self.raw_p = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        w = F.softplus(self.raw_w)
        energy = (w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps
        denom = energy.pow(torch.sigmoid(self.raw_p))
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip


class DNLinearSkip(nn.Module):
    """DNLW-PReLU+ plus a learnable per-channel linear residual rho_i * x_i."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.5):
        super().__init__()
        self.eps = eps
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), _inv_softplus(1.0)))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.rho = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        w = F.softplus(self.raw_w)
        denom = torch.sqrt((w * phi.pow(2)).mean(dim=1, keepdim=True) + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip + self.rho * x


# ---------------------------------------------------------------------------
# 20. Round-7 refinements around raw-energy divisive normalisation
# ---------------------------------------------------------------------------
class DNRawEnergySplitSkip(nn.Module):
    """Raw-energy DN + independent learnable positive/negative skip weights."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_neg: float = 0.5,
                 init_v: float = 0.25):
        super().__init__()
        self.eps = eps
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), _inv_softplus(1.0)))
        self.raw_v = nn.Parameter(torch.full((1, num_channels, 1, 1), _inv_softplus(init_v)))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha_pos = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha_neg = nn.Parameter(torch.full((1, num_channels, 1, 1), init_neg))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        w = F.softplus(self.raw_w)
        v = F.softplus(self.raw_v)
        energy = (w * phi.pow(2) + v * x.pow(2)).mean(dim=1, keepdim=True)
        denom = torch.sqrt(energy + self.eps)
        return self.gamma * phi / denom + self.alpha_pos * F.relu(x) - self.alpha_neg * F.relu(-x)


class DNRawEnergyLinearSkip(nn.Module):
    """Raw-energy DN + PReLU skip + learnable linear residual rho_i * x_i."""

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.5,
                 init_v: float = 0.25):
        super().__init__()
        self.eps = eps
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), _inv_softplus(1.0)))
        self.raw_v = nn.Parameter(torch.full((1, num_channels, 1, 1), _inv_softplus(init_v)))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.rho = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        w = F.softplus(self.raw_w)
        v = F.softplus(self.raw_v)
        energy = (w * phi.pow(2) + v * x.pow(2)).mean(dim=1, keepdim=True)
        denom = torch.sqrt(energy + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip + self.rho * x


class DNRawEnergyV2(nn.Module):
    """Raw-energy DN with denominator also including sqrt(mean x^2) scaling form:

    energy = mean(w_j phi_j^2) * (1 + s) + v_j x_j^2 ... kept simple:
    denominator^2 = eps + mean(w phi^2) + v * mean(x^2)  (global v scalar).
    """

    def __init__(self, num_channels: int, eps: float = 1e-5, init_slope: float = 0.5,
                 init_v: float = 0.25):
        super().__init__()
        self.eps = eps
        self.raw_w = nn.Parameter(torch.full((1, num_channels, 1, 1), _inv_softplus(1.0)))
        self.raw_v = nn.Parameter(torch.tensor(_inv_softplus(init_v)))
        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.slope = nn.Parameter(torch.full((1, num_channels, 1, 1), init_slope))
        self.beta = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = x * torch.sigmoid(self.beta * x)
        w = F.softplus(self.raw_w)
        v = F.softplus(self.raw_v)
        energy = (w * phi.pow(2)).mean(dim=1, keepdim=True) + v * x.pow(2).mean(dim=1, keepdim=True)
        denom = torch.sqrt(energy + self.eps)
        skip = torch.where(x >= 0, x, self.slope * x)
        return self.gamma * phi / denom + self.alpha * skip


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
NOVEL_ACTIVATIONS = (
    "GroupSort2",
    "WHTGELU",
    "WHTReLU",
    "DNReLU",
    "DNSiLU",
    "Shrink",
    "MoA",
    "GroupShrink",
    "PolarReLU",
    "CauchyGLU",
    "LaplaceGLU",
    "GumbelGLU",
    "WHTSiLU",
    "CNSiLU",
    "SphericalSiLU",
    "MoASilu",
    "DNL1ReLU",
    "DNCauchy",
    "DNLaplace",
    "DNGumbel",
    "DNSiLUBeta",
    "DNGroupSiLU",
    "DNLWSiLU",
    "DNLWReLU",
    "DNLWCauchy",
    "DNLWLaplace",
    "DNLWGumbel",
    "DNLWResSiLU",
    "DNLWPlusReLU",
    "SiLUPlusReLU",
    "DNPlusReLU",
    "DNLWPlusNoGamma",
    "DNLWPlusFixAlpha",
    "DNLWPlusL1",
    "DNLWPlusGroup",
    "PReLU",
    "DNMishPlusReLU",
    "DNGELUPlusReLU",
    "DNLWPlusMishSkip",
    "DNLWPlusPReLUSkip",
    "DNLWMixSkip",
    "DNLWPlusPReLUMishSkip",
    "DNMishPlusPReLUSkip",
    "DNPReLUResidual",
    "DNLWPlusPReLUSkip05",
    "DNLWPlusPReLUSkip075",
    "DNLWPlusPReLUSkip10",
    "DNLWPlusSplitSkip",
    "DNLWBetaPReLUSkip",
    "DNMixBasePReLUSkip",
    "DNLWBetaSplitSkip",
    "DNLWBetaPReLUMishGate",
    "DoubleDN",
    "DNLocalBetaPReLU",
    "DNLocal5BetaPReLU",
    "DNRawEnergyPReLU",
    "DNPowBetaPReLU",
    "DNPowLearnPReLU",
    "DNLinearSkip",
    "DNRawEnergySplitSkip",
    "DNRawEnergyLinearSkip",
    "DNRawEnergyV2",
)


def make_activation(name: str, num_channels: int | None = None) -> nn.Module:
    key = name.lower()
    if key in ("relu", "none"):
        return nn.ReLU(inplace=True)
    if key == "gelu":
        return nn.GELU()
    if key == "silu":
        return nn.SiLU()
    if key == "swish":
        return nn.SiLU()
    if key == "mish":
        class Mish(nn.Module):
            def forward(self, x):
                return x * torch.tanh(F.softplus(x))
        return Mish()
    if key == "groupsort2":
        return GroupSort2()
    if key == "whtgelu":
        return OrthoMixActivation("gelu", group_size=8)
    if key == "whtrelu":
        return OrthoMixActivation("relu", group_size=8)
    if key == "dnsilu":
        return DivisiveNormActivation(num_channels, kind="silu")
    if key == "dnrelu":
        return DivisiveNormActivation(num_channels, kind="relu")
    if key == "shrink":
        return AdaptiveShrinkage(num_channels)
    if key == "moa":
        return MixtureOfActivations(num_channels, init="uniform")
    if key == "moasilu":
        return MixtureOfActivations(num_channels, init="silu")
    if key == "groupshrink":
        return GroupShrink(num_channels, group_size=4)
    if key == "polarrelu":
        return PolarReLU(num_channels)
    if key == "cauchyglu":
        return PriorGLU("cauchy")
    if key == "laplaceglu":
        return PriorGLU("laplace")
    if key == "gumbelglu":
        return PriorGLU("gumbel")
    if key == "whtsilu":
        return OrthoMixActivation("silu", group_size=8)
    if key == "cnsilu":
        return ChannelNormSiLU(num_channels)
    if key == "sphericalsilu":
        return SphericalSiLU(num_channels)
    if key == "dnl1relu":
        return DivisiveNormActivation(num_channels, kind="relu", norm="l1")
    if key == "dncauchy":
        return DivisiveNormActivation(num_channels, kind="cauchy")
    if key == "dnlaplace":
        return DivisiveNormActivation(num_channels, kind="laplace")
    if key == "dngumbel":
        return DivisiveNormActivation(num_channels, kind="gumbel")
    if key == "dnsilubeta":
        return DNSiLUBeta(num_channels)
    if key == "dngroupsilu":
        return DNGroupSiLU(num_channels, group_size=8)
    if key == "dnlwsilu":
        return DNLWSiLU(num_channels)
    if key == "dnlwrelu":
        return DNLWActivation(num_channels, kind="relu")
    if key == "dnlwcauchy":
        return DNLWActivation(num_channels, kind="cauchy")
    if key == "dnlwlaplace":
        return DNLWActivation(num_channels, kind="laplace")
    if key == "dnlwgumbel":
        return DNLWActivation(num_channels, kind="gumbel")
    if key == "dnlwressilu":
        return DNLWResSiLU(num_channels)
    if key in ("dnlwplusrelu", "dnlw-silu+"):
        return DNLWPlusReLU(num_channels)
    if key == "siluplusrelu":
        return SiLUPlusReLU(num_channels)
    if key == "dnplusrelu":
        return DNPlusReLU(num_channels)
    if key == "dnlwplusnogamma":
        return DNLWPlusNoGamma(num_channels)
    if key == "dnlwplusfixalpha":
        return DNLWPlusFixAlpha(num_channels)
    if key == "dnlwplusl1":
        return DNLWPlusL1(num_channels)
    if key == "dnlwplusgroup":
        return DNLWPlusGroup(num_channels)
    if key == "prelu":
        return nn.PReLU(num_channels)
    if key == "dnmishplusrelu":
        return DNMishPlusReLU(num_channels)
    if key == "dngeluplusrelu":
        return DNGELUPlusReLU(num_channels)
    if key == "dnlwplusmishskip":
        return DNLWPlusMishSkip(num_channels)
    if key == "dnlwpluspreluskip":
        return DNLWPlusPReLUSkip(num_channels)
    if key == "dnlwmixskip":
        return DNLWMixSkip(num_channels)
    if key == "dnlwplusprelumishskip":
        return DNLWPlusPReLUMishSkip(num_channels)
    if key == "dnmishpluspreluskip":
        return DNMishPlusPReLUSkip(num_channels)
    if key == "dnpreluresidual":
        return DNPReLUResidual(num_channels)
    if key in ("dnlwpluspreluskip05", "dnlwprelu", "dnlw-prelu"):
        return DNLWPlusPReLUSkip05(num_channels)
    if key == "dnlwpluspreluskip075":
        return DNLWPlusPReLUSkip075(num_channels)
    if key == "dnlwpluspreluskip10":
        return DNLWPlusPReLUSkip10(num_channels)
    if key == "dnlwplussplitskip":
        return DNLWPlusSplitSkip(num_channels)
    if key in ("dnlwbetapreluskip", "dnlwpreluplus", "dnlw-prelu+"):
        return DNLWBetaPReLUSkip(num_channels)
    if key in ("dnrawenergylinearskip", "dnlwpreluplusplus", "dnlw-prelu++"):
        return DNRawEnergyLinearSkip(num_channels)
    if key == "dnmixbasepreluskip":
        return DNMixBasePReLUSkip(num_channels)
    if key == "dnlwbetasplitskip":
        return DNLWBetaSplitSkip(num_channels)
    if key == "dnlwbetaprelumishgate":
        return DNLWBetaPReLUMishGate(num_channels)
    if key == "doubledn":
        return DoubleDN(num_channels)
    if key == "dnlocalbetaprelu":
        return DNLocalBetaPReLU(num_channels, pool=3)
    if key == "dnlocal5betaprelu":
        return DNLocal5BetaPReLU(num_channels)
    if key == "dnrawenergyprelu":
        return DNRawEnergyPReLU(num_channels)
    if key == "dnpowbetaprelu":
        return DNPowBetaPReLU(num_channels, power=0.25)
    if key == "dnpowlearnprelu":
        return DNPowLearnPReLU(num_channels)
    if key == "dnlinearskip":
        return DNLinearSkip(num_channels)
    if key == "dnrawenergysplitskip":
        return DNRawEnergySplitSkip(num_channels)
    if key == "dnrawenergylinearskip":
        return DNRawEnergyLinearSkip(num_channels)
    if key == "dnrawenergyv2":
        return DNRawEnergyV2(num_channels)
    raise ValueError(f"Unknown activation: {name}")
