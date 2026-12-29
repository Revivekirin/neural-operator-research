"""Analytic cosine command measures on [0, 0.4] seconds. Only XYZ is integrated."""

import math
import torch
from torch import nn
from nor.operators.token_preserving_operator import Branch
from nor.operators.adaptive_operator import deform

DT = 0.05
H = 8 * DT


def rate(t):
    """Rate of native normalized command units per second, before OSC clipping."""
    j = torch.arange(8, device=t.device, dtype=t.dtype)
    weights = torch.where(
        j == 0, j.new_tensor(1 / math.sqrt(8)), j.new_tensor(0.5)
    ) / torch.sinc(j / 16)
    return torch.cos(t[..., None] * j * (math.pi / H)) * weights / DT


def integral(edges):
    """Integral matrix in native command units. Native cells form the DCT-II frame."""
    mid = (edges[1:] + edges[:-1]) / 2
    width = edges.diff()[:, None]
    j = torch.arange(8, device=edges.device, dtype=edges.dtype)
    return rate(mid) * width * torch.sinc(width * j / (2 * H))


def physical(integrated, edges, lo, hi):
    # The quantile offset is a rate offset, so it accrues in proportion to duration.
    scale = (hi - lo + 1e-8) / 2
    return 0.05 * (integrated * scale + edges.diff()[:, None] / DT * (lo + scale))


class Integrated(nn.Module):
    def __init__(self, kind, k, seed):
        super().__init__()
        self.config = kind, k, seed
        self.kind, self.k = kind, k
        torch.manual_seed(seed)
        self.enc = Branch("step")
        torch.manual_seed(seed + 1000)
        self.aux = nn.Linear(128, 32)
        self.register_buffer(
            "ref", integral(torch.arange(9, dtype=torch.double) * DT).float()
        )
        self.register_buffer("time", torch.linspace(-1, 1, 8))
        if kind == "coord":
            self.out = nn.Sequential(nn.Linear(129, 48), nn.SiLU(), nn.Linear(48, 3))
        elif kind == "direct":
            self.out = nn.Linear(128, 24)
        else:
            assert kind in ("fixed", "adaptive", "pod", "raw")
            self.out = nn.Linear(128, 3 * k)
            self.register_buffer("base", self.ref[:, :k].clone())
            if kind in ("adaptive", "raw"):
                self.mod = nn.Linear(128, 8 + k)
                with torch.no_grad():
                    self.mod.weight[:8].zero_()
                    self.mod.bias[:8].zero_()

    def forward(self, x):
        h = self.enc(x, self.ref)
        aux = self.aux(h).reshape(-1, 8, 4)
        if self.kind == "coord":
            xyz = self.out(
                torch.cat(
                    [
                        h[:, None].expand(-1, 8, -1),
                        self.time[None, :, None].expand(len(h), -1, -1),
                    ],
                    2,
                )
            )
        elif self.kind == "direct":
            xyz = self.out(h).reshape(-1, 8, 3)
        else:
            self.coeff = self.out(h).reshape(-1, self.k, 3)
            self.T = self.base
            if hasattr(self, "mod"):
                self.T = deform(self.base, self.mod(h), False)[0]
            xyz = self.T @ self.coeff
        return torch.cat((xyz, aux), 2)

    def query_basis(self, edges):
        # T and the coefficient coordinates come from the same reference prediction.
        if self.kind == "fixed":
            return integral(edges)[:, : self.k]
        if self.kind != "adaptive":
            raise ValueError("continuous queries require an integrated head")
        return integral(edges) @ (self.ref.to(edges).T @ self.T.to(edges))

    def command_rate(self, t, lo, hi):
        """Continuous XYZ command rate in m/s for the most recent forward pass.

        t is a vector of seconds from the observation. lo and hi contain the
        suite's three translation quantiles. This is pre-clipping OSC demand.
        """
        if self.kind not in ("fixed", "adaptive"):
            raise ValueError("continuous queries require an integrated head")
        basis = rate(t)
        if self.kind == "fixed":
            basis = basis[:, : self.k]
        else:
            basis = basis @ (self.ref.to(t).T @ self.T.to(t))
        s = (hi - lo + 1e-8) / 2
        return 0.05 * (s * (basis @ self.coeff.to(t)) + (lo + s) / DT)

    def intervals(self, edges):
        return self.query_basis(edges) @ self.coeff.to(edges)

    def predict_action(self, h):
        return self(h.reshape(-1, 8, 7, 4096))


def load_head(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = Integrated(*ck["config"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval()
