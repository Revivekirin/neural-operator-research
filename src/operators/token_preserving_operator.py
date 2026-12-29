"""Finite eight-slot branch, with an optional mixer before token aggregation."""

import torch
from torch import nn
from nor.operators.s2 import Head


class Branch(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.project = Head("step").enc.project
        if name == "gru":
            self.context = nn.GRU(128, 128, batch_first=True)
        elif name == "chunk":
            self.context = nn.Sequential(nn.Flatten(), nn.Linear(1024, 128), nn.SiLU())
        else:
            assert name in ("step", "token", "pool", "attn", "aware")
            self.reduce = nn.Linear(128, 16)
            if name != "step":
                self.mix = nn.Conv1d(32, 32, 3, padding=1, groups=32)
            if name == "pool":
                self.logits = nn.Parameter(torch.eye(8) * 2)
            elif name == "attn":
                self.query = nn.Parameter(torch.eye(8, 16))
            elif name == "aware":
                self.gate = nn.Parameter(torch.zeros(4))

    def forward(self, x, T):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            z = self.project[:3](x)
            if hasattr(self, "mix"):
                h = z.transpose(1, 2).reshape(-1, 8, 32).transpose(1, 2)
                z = z + self.mix(h).transpose(1, 2).reshape(-1, 7, 8, 32).transpose(
                    1, 2
                )
            z = self.project[3:](z).float()
        if self.name == "gru":
            return self.context(z)[1][0]
        if self.name == "chunk":
            return self.context(z)
        h = self.reduce(z)
        if self.name == "pool":
            h = self.logits.softmax(-1) @ h
        elif self.name == "attn":
            h = h + ((self.query @ h.transpose(1, 2)) * 0.25).softmax(-1) @ h
        elif self.name == "aware":
            # Four quadrature summaries plus the complementary time signal.
            a = T.T @ h
            h = torch.cat(
                (
                    a * (1 + self.gate.tanh()[:, None]),
                    (h - T @ a).reshape(-1, 4, 2, 16).mean(2),
                ),
                1,
            )
        return h.flatten(1)
