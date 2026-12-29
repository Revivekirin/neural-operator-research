"""Bounded deformations of a training POD frame. Query times are in [0,1]."""

import torch
from torch import nn
from nor.operators.token_preserving_operator import Branch


def warp(u, a):
    return u + 0.8 * a.tanh() * u * (1 - u)


def cubic(P, t):
    # Cubic Hermite with central differences and one-sided endpoint slopes.
    x = 7 * t
    i = x.long().clamp(0, 6)
    h = (x - i).unsqueeze(-1)
    slope = torch.cat((P[1:2] - P[:1], (P[2:] - P[:-2]) * 0.5, P[-1:] - P[-2:-1]))
    return P[i] + h * (
        slope[i]
        + h
        * (
            (3 - 2 * h) * (P[i + 1] - P[i])
            + (h - 2) * slope[i]
            + (h - 1) * slope[i + 1]
        )
    )


def deform(P, z, conditioned):
    # Delta = a b^T, P^T a = 0, ||Delta||_F < 0.6.
    a, b = z[:, :8], z[:, 8:]
    a = a - (a @ P) @ P.T
    a = 0.6 * a * torch.rsqrt(1 + a.square().sum(-1, keepdim=True))
    b = b * torch.rsqrt(1 + b.square().sum(-1, keepdim=True))
    delta = a[:, :, None] * b[:, None, :]
    raw = P + delta
    if not conditioned:
        return raw, delta
    # Positive-diagonal thin QR via analytic inverse Cholesky of I+||a||²bbᵀ.
    # No factorization depends on the query grid.
    scale = a.square().sum(-1, keepdim=True)
    d = 1 + scale * b.square().cumsum(-1)
    prev = torch.cat((torch.ones_like(d[:, :1]), d[:, :-1]), 1)
    upper = -scale[:, None] * b[:, :, None] * (b * torch.rsqrt(prev * d))[:, None]
    invR = torch.diag_embed((prev / d).sqrt()) + upper.triu(1)
    return raw @ invR, delta


class Adaptive(nn.Module):
    def __init__(self, enc, dec, k, seed):
        super().__init__()
        self.config = enc, dec, k, seed
        self.dec, self.k = dec, k
        torch.manual_seed(seed)
        self.enc = Branch(enc)
        torch.manual_seed(seed + 1000)
        self.register_buffer("fixed", torch.eye(8)[:, :k])
        self.register_buffer("u", torch.arange(8) / 7.0)
        budget = 129 * (7 * k + 8 + k)
        if dec in ("mlp", "coord"):
            width = (
                round((budget - 56) / 185)
                if dec == "mlp"
                else round((budget - 7) / 137)
            )
            self.out = nn.Sequential(
                nn.Linear(128 + (dec == "coord"), width),
                nn.SiLU(),
                nn.Linear(width, 56 if dec == "mlp" else 7),
            )
        else:
            self.out = nn.Linear(128, k * 7)
            if dec in ("warp", "identity"):
                self.adapt = nn.Linear(128, 1)
                nn.init.zeros_(self.adapt.weight)
                nn.init.zeros_(self.adapt.bias)
            else:
                assert dec in ("raw", "conditioned")
                self.adapt = nn.Linear(128, 8 + k)
                with torch.no_grad():
                    self.adapt.weight[:8].zero_()
                    self.adapt.bias[:8].zero_()

    def forward(self, x, t=None):
        h = self.enc(x, self.fixed)
        u = self.u if t is None else t.flatten()
        if self.dec == "mlp":
            if t is not None:
                raise ValueError("Direct MLP has a fixed output grid")
            return self.out(h).reshape(-1, 8, 7)
        if self.dec == "coord":
            return self.out(
                torch.cat(
                    [
                        h[:, None].expand(-1, len(u), -1),
                        (2 * u - 1)[None, :, None].expand(len(x), -1, -1),
                    ],
                    -1,
                )
            )
        self.coeff = self.out(h).reshape(-1, self.k, 7)
        self.z = self.adapt(h)
        if self.dec in ("warp", "identity"):
            if self.dec == "identity":
                self.z = 0 * self.z
            self.T = cubic(self.fixed, warp(u, self.z))
        else:
            self.T, _ = deform(self.fixed, self.z, self.dec == "conditioned")
            if t is not None:
                # Piecewise linear evaluation commutes with the reference R inverse.
                r = 7 * u
                i = r.long().clamp(0, 6)
                self.T = torch.lerp(
                    self.T[:, i], self.T[:, i + 1], (r - i)[None, :, None]
                )
        return self.T @ self.coeff

    def predict_action(self, h):
        return self(h.reshape(-1, 8, 7, 4096))


def load_head(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    dec = ck["config"][1]
    if dec in ("standard", "qr", "pod", "tuned", "direct"):
        from nor.operators.conditioned_operator import load_head as existing

        return existing(path, device)
    net = Adaptive(*ck["config"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval()
