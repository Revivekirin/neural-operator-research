"""10 ms grid. x contains only reset information. a contains commands and a known clock."""

import torch
from torch import nn


def mlp(d, n, w=64):
    return nn.Sequential(
        nn.Linear(d, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, n)
    )


def time_features(t):
    return torch.cat(
        [t, torch.sin(t * 4), torch.cos(t * 4), torch.sin(12 * t), torch.cos(12 * t)],
        -1,
    )


class Operator(nn.Module):
    def __init__(self, name, pod, scale):
        super().__init__()
        self.name = name
        self.register_buffer("t", 0.01 * torch.arange(1, 161).float()[:, None])
        self.register_buffer("pod", pod)
        self.register_buffer("scale", scale)
        self.hybrid = "+" in name
        self.mode = k = name.split("+")[-1]
        if k == "ar":
            self.out = mlp(51 + 16 + 23, 23, 48)
        elif k == "gru":
            self.cell = nn.GRU(67, 48, batch_first=True)
            self.out = nn.Linear(48, 23)
        elif k in ("kernel", "nonlinear", "kinematic"):
            # Matrix-valued kernel via separable input and output factors.
            self.initial = nn.Linear(51, 32)
            self.left = mlp(37, 32, 48)
            self.right = mlp(37, 32, 48)
            self.project = nn.Linear(14, 32, bias=False)
            self.drift = mlp(37, 23, 40)
            self.read = nn.Linear(32, 23, bias=False)
            if k != "kernel":
                self.extension = mlp(37 + 32 + 14, 23, 48)
        elif k == "mlp":
            self.out = mlp(51 + 16 + 14 + 5, 23, 80)
        else:
            self.enc = nn.Linear(16, 32, bias=False)
            self.out = mlp(51 + 32 + 16, 4 * 23)
            if k == "adaptive":
                self.adapt = nn.Linear(99, 164)
            if k not in ("pod", "adaptive"):
                self.trunk = mlp(5, 4, 32)
        if self.hybrid:
            last = self.out if isinstance(self.out, nn.Linear) else self.out[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x, a, v0):
        B, N, _ = a.shape
        t = self.t[:N]
        phi = time_features(t)
        expand = lambda v: v[:, None].expand(-1, N, -1)
        k = self.mode
        if k == "ar":
            z = x.new_zeros(B, 23)
            ys = []
            for step in a.unbind(1):
                z = z + self.out(torch.cat([x, step, z], 1))
                ys.append(z)
            return torch.stack(ys, 1)
        if k == "gru":
            return self.out(self.cell(torch.cat([expand(x), a], 2))[0])
        if k == "mlp":
            return self.out(
                torch.cat(
                    [
                        expand(x),
                        a,
                        a[:, :, :14].cumsum(1) * 0.01,
                        phi.expand(B, -1, -1),
                    ],
                    2,
                )
            )
        if k in ("kernel", "nonlinear", "kinematic"):
            context = expand(self.initial(x))
            ts = torch.cat([context, phi.expand(B, -1, -1)], 2)
            ss = torch.cat([context, time_features(t - 0.005).expand(B, -1, -1)], 2)
            # Interval midpoint quadrature, known pulse and held command channels.
            mem = (self.right(ss) * self.project(a[:, :, :14])).cumsum(1) * 0.01
            y = self.drift(ts) + self.read(self.left(ts) * mem)
            if k != "kernel":
                y = y + self.extension(torch.cat([ts, mem, a[:, :, :14]], 2))
            if k == "kinematic":
                dv = y[:, :, 7:14] * self.scale[7:14]
                q = (dv.cumsum(1) - 0.5 * dv) * 0.01 + v0[:, None] * t
                y = torch.cat([q / self.scale[:7], y[:, :, 7:]], 2)
            return y
        # Prefix coefficients use signed linear time features, reset and current command.
        history = (
            self.enc(a) * (1 + torch.sin(t * torch.arange(1, 33, device=x.device)))
        ).cumsum(1) * 0.04
        if k in ("causal", "unclipped"):
            h = torch.cat([expand(x), history, a], 2)
            return (
                self.out(h).view(B, N, 4, 23) * self.trunk(phi)[None, :, :, None]
            ).sum(2)
        h = torch.cat([x, history[:, -1], a.sum(1) * 0.04], 1)
        coeff = self.out(h).reshape(B, 4, 23)
        if k == "deep":
            return self.trunk(phi) @ coeff
        P = self.pod
        if k == "adaptive":
            a0, b = self.adapt(h).split([160, 4], 1)
            a0 = a0 - (a0 @ P) @ P.T
            a0 = 0.6 * a0 / (1 + a0.square().sum(1, keepdim=True)).sqrt()
            b = b / (1 + b.square().sum(1, keepdim=True)).sqrt()
            P = P + a0[:, :, None] * b[:, None, :]
        return P[..., :N, :] @ coeff
