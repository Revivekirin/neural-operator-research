"""Reload all selected neural weights and check variable-length predictions and split isolation."""

from s46b_common import *
from models.physics_causal_operator import Operator
import torch, hashlib

torch.set_num_threads(1)
for line in (D / "checkpoint.sha256").read_text().splitlines():
    h, p = line.split()
    assert hashlib.sha256((R / p).read_bytes()).hexdigest() == h
for s in ["train", "validation", "test"]:
    assert all(int(rows[i]["source"]) not in (46, 47) for i in idx(s))
    assert all(
        r["split"] == s or r.get("task") not in {rows[i]["task"] for i in idx(s)}
        for r in rows
        if r["dataset"] == "v2"
    )
assert not any(
    rows[i]["amp_hold"]
    or rows[i]["family_hold"]
    or rows[i]["shift"] != "nominal"
    or int(rows[i]["hz"]) in (5, 25)
    for i in idx("train")
)
verified = 0
worst = 0
for f in sorted(C.glob("*_fit.npz")):
    tag = f.name[:-8]
    name, budget, seed = tag.split("_")
    weights = torch.load(C / f"{tag}.pt", weights_only=True, map_location="cpu")
    net = Operator(name, weights["pod"], weights["scale"])
    net.load_state_dict(weights)
    net.eval()
    cfg = np.load(f)
    scale = cfg["scale"]
    assert set(cfg["train_ids"]) <= set(idx("train"))
    stored = np.load(D / "pred" / f"{tag}.npy", mmap_mode="r")
    for n in (40, 80, 160):
        ids = np.array([i for i in idx("test") if L[i] == n])[:16]
        cmd = commands(
            U[ids, :n], H[ids], name not in ("unclipped", "linear+unclipped")
        )
        x = torch.FloatTensor((X[ids] - cfg["mu"]) / cfg["sd"])
        with torch.no_grad():
            p = net(x, torch.FloatTensor(cmd), torch.FloatTensor(X[ids, 9:16]))
        if "+" in name:
            p = p + torch.FloatTensor(
                np.load(
                    D / "pred" / f"{name.split('+')[0]}_{budget}_0.npy", mmap_mode="r"
                )[ids, :n]
                / scale
            )
        d = abs(p.numpy() * scale - stored[ids, :n])
        worst = max(worst, d.max())
        np.testing.assert_allclose(
            p.numpy() * scale, stored[ids, :n], rtol=2e-4, atol=2e-5
        )
    verified += 1
assert verified == 78
print("neural reload count, max absolute difference", verified, worst)
