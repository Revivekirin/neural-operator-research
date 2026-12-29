import torch
from torch import nn
from pathlib import Path

names = ["gru", "deep4", "step", "chunk", "coord", "pod", "deep2", "deep8", "matched"]


def pod(y, m):
    a = y[m.all(1)].transpose(1, 2).reshape(-1, 8).double()
    return torch.linalg.eigh(a.T @ a).eigenvectors.flip(1).float()


class Head(nn.Module):
    def __init__(self, name):
        super().__init__()
        assert name in names
        self.name = name
        self.rank = int(name[-1]) if name.startswith("deep") else 4
        self.enc = nn.ModuleDict(
            dict(
                project=nn.Sequential(
                    nn.LayerNorm(4096),
                    nn.Linear(4096, 32),
                    nn.SiLU(),
                    nn.Flatten(2),
                    nn.Linear(224, 128),
                    nn.LayerNorm(128),
                    nn.SiLU(),
                )
            )
        )
        if name == "chunk":
            self.enc["context"] = nn.Sequential(
                nn.Flatten(), nn.Linear(1024, 128), nn.SiLU()
            )
        elif name != "step":
            self.enc["context"] = nn.GRU(128, 128, batch_first=True)
        self.register_buffer("tau", torch.linspace(-1, 1, 8)[:, None])
        if name == "step":
            self.out = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 7))
        elif name == "coord":
            self.out = nn.Sequential(
                nn.Linear(129, 128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, 7),
            )
        elif name == "matched":
            self.out = nn.Sequential(nn.Linear(128, 26), nn.SiLU(), nn.Linear(26, 56))
        elif name == "pod":
            self.register_buffer("basis", torch.zeros(8, 4))
            self.out = nn.Linear(128, 28)
        elif name.startswith("deep"):
            self.trunk = nn.Sequential(
                nn.Linear(1, 32),
                nn.Tanh(),
                nn.Linear(32, 32),
                nn.Tanh(),
                nn.Linear(32, self.rank),
            )
            self.out = nn.Linear(128, self.rank * 7)
        else:
            self.out = nn.Linear(128, 56)

    def forward(self, x):
        n = len(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            z = self.enc.project(x)
        z = z.float()
        if self.name == "step":
            return self.out(z)
        if self.name == "chunk":
            z = self.enc.context(z)
        else:
            z = self.enc.context(z)[1][0]
        if self.name == "coord":
            return self.out(
                torch.cat(
                    [z[:, None].expand(-1, 8, -1), self.tau.expand(n, -1, -1)], -1
                )
            )
        if self.name == "pod" or hasattr(self, "trunk"):
            self.coeff = self.out(z).view(n, self.rank, 7)
            self.T = self.trunk(self.tau) if hasattr(self, "trunk") else self.basis
            return self.T @ self.coeff
        return self.out(z).reshape(n, 8, 7)

    def predict_action(self, actions_hidden_states):
        return self(actions_hidden_states.reshape(-1, 8, 7, 4096))


def restore(path, device="cuda"):
    d = torch.load(Path(path), map_location="cpu", weights_only=True)
    net = Head(d["name"])
    net.load_state_dict(d["state"])
    return net.to(device).eval()
