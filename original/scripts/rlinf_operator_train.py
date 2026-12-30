import time
import json
import sys
import os
import hashlib
import math
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from safetensors import safe_open

R = Path(os.environ["AO_ROOT"])
sys.path.insert(0, str(R))
from models.rlinf_operator.heads import Compact, sample_logits

d = R / "experiments/rlinf_operator"
dest = d / "trained"
dest.mkdir(exist_ok=True)
m = json.loads((R / "manifests/rlinf_operator_dataset.json").read_text())["records"]
tr, va = [
    torch.tensor([i for i, r in enumerate(m) if r["split"] == s], device="cuda")
    for s in ("train", "val")
]
assert (
    len(tr) == 2000
    and len(va) == 400
    and not {r["id"] for r in m if r["split"] == "train"}
    & {r["id"] for r in m if r["split"] == "val"}
)


def read(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def atom(p, x):
    t = p.with_suffix(".tmp")
    torch.save(x, t)
    t.replace(p)


if not (d / "compact.pt").exists():
    for name in ["sft", "grpo"]:
        assert (d / f"features/{name}.json").exists()
        store = []
        for p in sorted((d / "features" / name).glob("*.pt")):
            x = read(p)
            assert (
                torch.equal(x["valid"], x["raw"][:, :, 31744:32000].float())
                and x["h"].isfinite().all()
            )
            store.append((x["h"], x["valid"].bfloat16()))
        assert len(store) == 200
        atom(
            d / (name + "_xy.pt"),
            (torch.cat([a for a, b in store]), torch.cat([b for a, b in store])),
        )
    atom(d / "compact.pt", True)
h, z = read(d / "sft_xy.pt")
h = h.cuda()
z = z.float().cuda()
target = np.load(d / "panel.npz")
y = torch.tensor(target["y"], device="cuda")
labels = torch.tensor(target["tokens"], device="cuda").reshape(-1, 56) - 31744
teacher = z.softmax(-1)


def objective(path, out, i):
    if path == "act":
        return F.l1_loss(out, y[i])
    if path == "kd":
        return -(teacher[i] * out.log_softmax(-1)).sum(-1).mean()
    return F.cross_entropy(out.flatten(0, 1), labels[i].flatten())


for name in sys.argv[1:]:
    path, kind = name.split("_")
    if kind not in ["adaptive", "direct"]:
        assert (d / "deployment_pass.json").exists()
    f = dest / (name + ".pt")
    if f.exists():
        continue
    torch.manual_seed(42)
    net = Compact(name).cuda()
    if path == "latent":
        index = json.load(open(d / "sft/model.safetensors.index.json"))["weight_map"]
        key = "language_model.lm_head.weight"
        with safe_open(d / "sft" / index[key], framework="pt") as sf:
            w = sf.get_tensor(key)[31744:32000].cuda().float()
        net.W.copy_(w)
        net.U.copy_(torch.linalg.svd(w - w.mean(0), full_matrices=False).Vh[:16])
    basis = {
        "act": y,
        "kd": z - z.mean(-1, keepdim=True),
        "ce": F.one_hot(labels, 256).float() - 1 / 256,
        "latent": z - z.mean(-1, keepdim=True),
    }[path]
    net.set_basis(basis[tr])
    del basis
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
    gen = torch.Generator(device="cuda").manual_seed(880)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    history = []
    for epoch in range(16):
        losses = []
        for ids in tr[torch.randperm(len(tr), device="cuda", generator=gen)].split(64):
            opt.zero_grad(set_to_none=True)
            loss = objective(path, net(h[ids]), ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.detach())
        with torch.no_grad():
            val = torch.cat([net(h[i]) for i in va.split(64)])
            history.append(
                [float(torch.stack(losses).mean()), float(objective(path, val, va))]
            )
    torch.cuda.synchronize()
    secs = time.perf_counter() - begin
    with torch.no_grad():
        if path == "act":
            pred = val
            acc = None
            kl = None
        else:
            ids, lp = sample_logits(val)
            pred = torch.linspace(-1 + 1 / 255, 1 - 1 / 255, 255, device="cuda")[
                (31999 - ids).clamp(0, 254)
            ].reshape(-1, 8, 7)
            acc = float((ids - 31744 == labels[va]).float().mean())
            kl = float(
                (teacher[va] * (z[va].log_softmax(-1) - val.log_softmax(-1)))
                .sum(-1)
                .mean()
            )
        assert val.isfinite().all()
        row = dict(
            model=name,
            trainable=sum(p.numel() for p in net.parameters()),
            epochs=16,
            steps=512,
            train_loss=history[-1][0],
            val_loss=history[-1][1],
            val_mae=float((pred - y[va]).abs().mean()),
            expert_accuracy=acc,
            teacher_kl=kl,
            seconds=secs,
            chunks_s=32000 / secs,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        atom(
            f,
            dict(
                row=row,
                state=net.state_dict(),
                history=history,
                parent="a4ea91b3897648f3c1395e5221edb40b8f53d1a4",
            ),
        )
        other = Compact(name).cuda()
        other.load_state_dict(read(f)["state"])
        assert torch.equal(other(h[va[:64]]), net(h[va[:64]]))
        print(row, flush=True)
