import torch
from torch import nn
from models.conditioned_operator import Operator
from models.adaptive_operator import Adaptive, deform


class Compact(nn.Module):
    """Temporal synthesis with independent output-channel factors."""

    def __init__(self, name):
        super().__init__()
        self.path, kind = name.split("_")
        if kind == "budget":
            kind = "direct"
        self.base = (
            Adaptive("step", "conditioned", 4, 42)
            if kind == "adaptive"
            else Operator("step", kind, 4, 42)
        )
        if self.path != "act":
            k = self.base.k
            self.base.out = nn.Linear(128, k * 7 * 16)
            if name.endswith("_budget"):
                self.base.out = nn.Sequential(
                    nn.Linear(128, 57), nn.SiLU(), nn.Linear(57, k * 7 * 16)
                )
            if self.path == "latent":
                self.register_buffer("U", torch.zeros(16, 4096))
                self.register_buffer("W", torch.zeros(256, 4096))
                nn.init.zeros_(self.base.out.weight)
                nn.init.zeros_(self.base.out.bias)
            else:
                self.readout = nn.Linear(16, 256)

    def forward(self, h, hidden=False):
        x = h.reshape(-1, 8, 7, 4096)
        if self.path == "act":
            return self.base(x)
        b = self.base
        if isinstance(b, Adaptive):
            ctx = b.enc(x, b.fixed)
            T, _ = deform(b.fixed, b.adapt(ctx), True)
        else:
            T = b.basis()
            ctx = b.enc(x, T)
        c = (T @ b.out(ctx).reshape(-1, b.k, 7 * 16)).reshape(-1, 56, 16)
        if self.path == "latent":
            if hidden:
                return h.float() + c @ self.U
            return h.float() @ self.W.T + c @ (self.U @ self.W.T)
        return self.readout(c)

    def set_basis(self, target):
        a = target.reshape(len(target), 8, -1).transpose(1, 2).reshape(-1, 8).double()
        self.base.fixed.copy_(
            torch.linalg.eigh(a.T @ a).eigenvectors.flip(1)[:, : self.base.k].float()
            if self.base.k < 8
            else torch.eye(8, device=a.device)
        )


def sample_logits(z, temperature=1.0, sample=False, top_p=1.0):
    assert 0 < top_p <= 1 and temperature > 0 and z.shape[-1] == 256
    scores = z.float() / temperature
    if top_p < 1:
        v, i = scores.sort(-1, descending=True)
        prob = v.softmax(-1)
        scores = scores.scatter(
            -1, i, v.masked_fill(prob.cumsum(-1) - prob >= top_p, -torch.inf)
        )
    lp = scores.log_softmax(-1)
    idx = (
        torch.multinomial(lp.exp().reshape(-1, 256), 1).reshape(*lp.shape[:-1], 1)
        if sample
        else scores.argmax(-1, keepdim=True)
    )
    return idx.squeeze(-1) + 31744, lp.gather(-1, idx).squeeze(-1)
