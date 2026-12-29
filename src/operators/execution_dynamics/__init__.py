import torch
from torch import nn
from nor.operators.adaptive_operator import deform


def mlp(d, o, w=64):
    return nn.Sequential(
        nn.Linear(d, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, o)
    )


class Dynamics(nn.Module):
    def __init__(self, name, k, n, pod):
        super().__init__()
        self.name, self.k = name, k
        self.register_buffer("t", torch.arange(1, 9).float()[:, None] * 0.05)
        self.register_buffer("P", pod[:, :k])
        self.register_buffer("mask", torch.ones(8, 8).tril()[:, :, None])
        if name in ("one", "ar"):
            self.head = mlp(n + 16 + 23, 23)
        elif name == "gru":
            self.cell = nn.GRU(n + 16, 48, batch_first=True)
            self.head = nn.Linear(48, 23)
        elif name == "full":
            self.head = mlp(n + 128, 184)
        elif name in ("coord", "masked"):
            self.head = mlp(n + 129, 23)
        else:
            self.head = mlp(n + 128, k * 23)
            if name in ("deep", "qr", "causal"):
                self.trunk = mlp(5, k, 24)
            if name in ("raw", "conditioned"):
                self.adapt = mlp(n + 128, 8 + k)

    def forward(self, x, u, teacher=None):
        b = len(x)
        s = x[:, None].expand(-1, 8, -1)
        if self.name in ("one", "ar"):
            if teacher is not None:
                prev = torch.cat([torch.zeros_like(teacher[:, :1]), teacher[:, :-1]], 1)
                return prev + self.head(torch.cat([s, u, prev], 2))
            y = x.new_zeros(b, 23)
            out = []
            for a in u.unbind(1):
                y = y + self.head(torch.cat([x, a, y], 1))
                out.append(y)
            return torch.stack(out, 1)
        if self.name == "gru":
            return self.head(self.cell(torch.cat([s, u], 2))[0])
        h = torch.cat([x, u.flatten(1)], 1)
        if self.name == "full":
            return self.head(h).view(b, 8, 23)
        if self.name == "masked":
            return self.head(
                torch.cat(
                    [s, (u[:, None] * self.mask).flatten(2), self.t.expand(b, -1, -1)],
                    2,
                )
            )
        if self.name == "coord":
            return self.head(
                torch.cat([h[:, None].expand(-1, 8, -1), self.t.expand(b, -1, -1)], 2)
            )
        if self.name in ("deep", "qr", "causal"):
            a = self.t * torch.pi / 0.4
            T = self.trunk(
                torch.cat([self.t, a.sin(), a.cos(), (2 * a).sin(), (2 * a).cos()], 1)
            )
            if self.name == "qr":
                Q, R = torch.linalg.qr(T)
                T = Q * R.diag().sign()
            T = T.expand(b, -1, -1)
        elif self.name == "pod":
            T = self.P.expand(b, -1, -1)
        else:
            T = deform(self.P, self.adapt(h), self.name == "conditioned")[0]
        self.basis = T
        if self.name == "causal":
            prefix = torch.cat([s, (u[:, None] * self.mask).flatten(2)], 2)
            return (T[:, :, :, None] * self.head(prefix).view(b, 8, self.k, 23)).sum(2)
        return T @ self.head(h).view(b, self.k, 23)
