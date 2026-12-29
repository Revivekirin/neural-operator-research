"""Residual placements. Constant initial matrices, torque updated every 2 ms."""

import torch, numpy as np
from nor.operators.physics_causal_operator import Operator
from .physics import factors


def coeffs(file):
    a = np.load(file)
    M, J, b, damp = (a[k] for k in ("M", "J", "b", "damp"))
    A, G, P = factors(M, J)
    return tuple(torch.FloatTensor(v) for v in (A, G, P, J, b, damp))


def mv(A, v):
    return (A @ v.unsqueeze(-1)).squeeze(-1)


def torque(z, x, u, c):
    A, G, P, J, b, damp = c
    q = torch.zeros_like(x[:, :7])
    v = x[:, 9:16]
    goal = x[:, 38:44]
    null = x[:, 44:51] - x[:, :7]
    lim = x.new_tensor([80] * 5 + [12] * 2)
    # Seven latent torque corrections in Nm, before saturation.
    tau = z[:, :, :7].tanh() * x.new_tensor([4] * 5 + [0.6] * 2)
    F = 150 * G
    K = F @ J + 10 * P
    B = 2 * np.sqrt(150) * G @ J + 2 * np.sqrt(10) * P
    offset = b + 10 * mv(P, null)
    out = []
    flags = []
    for a, r in zip(u.unbind(1), tau.unbind(1)):
        mask = a[:, 14:15] == 0
        update = torch.cat(
            [
                mask.expand(-1, 3),
                (mask & (a[:, 3:6] != 0).any(1, keepdim=True)).expand(-1, 3),
            ],
            1,
        )
        goal = torch.where(
            update, mv(J, q) + a[:, :6] * x.new_tensor([0.05] * 3 + [0.5] * 3), goal
        )
        drive = offset + mv(F, goal) + r
        over = []
        for _ in range(5):
            raw = drive - mv(K, q) - mv(B, v)
            over.append((raw.abs() > lim).any(1))
            v = v + 0.002 * mv(A, raw.clamp(-lim, lim) - b - v * damp)
            q = q + 0.002 * v
        flags.append(torch.stack(over).any(0))
        out.append(
            torch.cat([q, v - x[:, 9:16], mv(J, q), mv(J, v - x[:, 9:16])[:, :3]], 1)
        )
    return torch.stack(out, 1), torch.stack(flags, 1)


def place(mode, z, base, x, u, c, scale):
    if mode == "force":
        physical, flag = torque(z, x, u, c)
        return physical / scale, flag
    if mode in ("velocity", "accel"):
        correction = z[:, :, 7:14] * scale[7:14]
        if mode == "accel":
            correction = (correction * 10).cumsum(1) * 0.01
        dq = base[:, :, 7:14] * scale[7:14] + correction
        q = 0.01 * (
            dq.cumsum(1)
            - 0.5 * dq
            + x[:, None, 9:16]
            * torch.arange(1, z.size(1) + 1, device=z.device)[None, :, None]
        )
        pose = q @ c[3].transpose(1, 2)
        speed = dq @ c[3][:, :3].transpose(1, 2)
        return torch.cat([q, dq, pose, speed], 2) / scale, None
    return base + z, None
