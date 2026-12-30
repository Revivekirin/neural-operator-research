"""Independent native-bin evaluation of serialized weights. Preserve parameters."""

import torch
import os
import sys
import json
import csv
import numpy as np
from pathlib import Path

R = Path(os.environ["AO_ROOT"])
sys.path.insert(0, str(R))
from models.rlinf_operator.heads import Compact, sample_logits

d = R / "experiments/rlinf_operator"
meta = json.load(open(R / "manifests/rlinf_operator_dataset.json"))
va = [i for i, r in enumerate(meta["records"]) if r["split"] == "val"]
h, z = torch.load(d / "sft_xy.pt", weights_only=True, map_location="cpu")
h = h[va].cuda()
z = z[va].cuda().float()
data = np.load(d / "panel.npz")
y = data["y"][va]
lab = data["tokens"][va].reshape(-1, 56)
edges = np.linspace(-1.0, 1.0, 256)
centers = (edges[1:] + edges[:-1]) * 0.5


def decode(ids):
    assert ids.min() >= 31744 and ids.max() < 32000
    return centers[np.clip(31999 - ids, 0, 254)].reshape(-1, 8, 7)


assert np.max(np.abs(decode(lab) - y)) < 1 / 255 + 1e-6


def binary(a):
    return -np.sign(2 * a[..., 6] - 1)


rows = []
with torch.no_grad():
    for path in sorted((d / "trained").glob("*.pt")):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = Compact(path.stem).eval().cuda()
        model.load_state_dict(ck["state"])
        row = dict(ck["row"])
        out = torch.cat([model(b) for b in h.split(64)])
        if model.path == "act":
            pred = out.cpu().numpy()
        else:
            if model.path == "latent":
                out = torch.cat(
                    [
                        (
                            model(b, hidden=True).bfloat16() @ model.W.bfloat16().T
                        ).float()
                        for b in h.split(64)
                    ]
                )
            ids = out.argmax(-1).cpu().numpy() + 31744
            pred = decode(ids)
            row["expert_accuracy"] = float((ids == lab).mean())
            row["teacher_kl"] = float(
                (z.softmax(-1) * (z.log_softmax(-1) - out.log_softmax(-1)))
                .sum(-1)
                .mean()
            )
            if model.path == "latent":
                row["val_loss"] = float(
                    torch.nn.functional.cross_entropy(
                        out.flatten(0, 1),
                        torch.tensor(lab - 31744, device="cuda").flatten(),
                    )
                )
            for temp, top in [(1.0, 1.0), (1.6, 1.0), (1.6, 0.9)]:
                value, lp = sample_logits(out, temp, temp > 1, top)
                ref = out / temp
                if top < 1:
                    v, ix = ref.sort(-1, descending=True)
                    probs = v.softmax(-1)
                    excluded = probs.cumsum(-1) - probs >= top
                    ref = ref.scatter(-1, ix, v.masked_fill(excluded, -torch.inf))
                expected = torch.distributions.Categorical(logits=ref).log_prob(
                    value - 31744
                )
                assert torch.allclose(expected, lp, atol=5e-6)
        row["val_mae"] = float(np.abs(pred - y).mean())
        row["arm_mae_normalized"] = float(np.abs(pred[:, :, :6] - y[:, :, :6]).mean())
        row["gripper_accuracy"] = float((binary(pred) == binary(y)).mean())
        row["validation_chunks"] = len(va)
        rows.append(row)
        if ck["row"] != row:
            ck["row"] = row
            temp = path.with_suffix(".tmp")
            torch.save(ck, temp)
            again = torch.load(temp, weights_only=True, map_location="cpu")
            assert all(
                torch.equal(v, again["state"][k]) for k, v in ck["state"].items()
            )
            temp.replace(path)
assert len(rows) == 17
p = R / "tables/rlinf_operator_training.csv"
with p.with_suffix(".tmp").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
p.with_suffix(".tmp").replace(p)
print("validated", len(rows))
