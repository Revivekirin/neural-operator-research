"""Action heads with a shared eight-point reference grid."""

import torch
from torch import nn
from nor.operators.token_preserving_operator import Branch


def interpolate(x, values):
    p = ((x.flatten() + 1) * 3.5).clamp(0, 7)
    i = p.long().clamp(max=6)
    return torch.lerp(values[i], values[i + 1], (p - i)[:, None])


def reference_qr(raw):
    # Stop-gradient polar correction only below the absolute singular-value floor.
    # The resulting reference matrix has sigma_min >= .002, even at zero.
    a = raw.double()
    with torch.no_grad():
        u, s, v = torch.linalg.svd(a, full_matrices=False)
        correction = (u * (0.002 - s).clamp_min(0)) @ v
    q, r = torch.linalg.qr(a + correction)
    sign = torch.sign(r.diagonal())
    return (q * sign).float(), sign[:, None] * r, correction


class Operator(nn.Module):
    def __init__(self, encoder, decoder, rank, seed):
        super().__init__()
        self.config = (encoder, decoder, rank, seed)
        self.decoder = decoder
        self.k = 8 if decoder == "direct" else rank
        torch.manual_seed(seed)
        self.enc = Branch(encoder)
        torch.manual_seed(seed + 1000)
        self.out = nn.Linear(128, self.k * 7)
        self.register_buffer("grid", torch.linspace(-1, 1, 8)[:, None])
        self.register_buffer("fixed", torch.eye(8)[:, : self.k])
        if decoder in ("standard", "norm", "reg", "qr", "hybrid"):
            self.trunk = nn.Sequential(
                nn.Linear(1, 32),
                nn.Tanh(),
                nn.Linear(32, 32),
                nn.Tanh(),
                nn.Linear(32, self.k),
            )
        elif decoder == "tuned":
            self.delta = nn.Parameter(torch.zeros(8, self.k))
        else:
            assert decoder in ("pod", "direct", "frozen")

    def basis(self, t=None):
        d = self.decoder
        if d in ("direct", "pod", "frozen", "tuned"):
            T = self.fixed + self.delta if d == "tuned" else self.fixed
            return T if t is None else interpolate(t, T)
        raw = self.trunk(self.grid)
        z = raw if t is None else self.trunk(t.reshape(-1, 1))
        if d == "qr":
            q, r, correction = reference_qr(raw)
            self.repair = correction.norm().float()
            if t is None:
                return q
            return torch.linalg.solve_triangular(
                r.T, (z.double() + interpolate(t.double(), correction)).T, upper=False
            ).T.float()
        if d == "norm":
            return z / raw.norm(dim=0).clamp_min(1e-6)
        if d == "hybrid":
            P = self.fixed if t is None else interpolate(t, self.fixed)
            return P + z - P @ (self.fixed.T @ raw)
        return z

    def forward(self, x, t=None):
        self.T = self.basis()
        self.coeff = self.out(self.enc(x, self.T)).reshape(-1, self.k, 7)
        return (self.T if t is None else self.basis(t)) @ self.coeff

    def predict_action(self, h):
        return self(h.reshape(-1, 8, 7, 4096))


def load_head(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = Operator(*ck["config"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval()
