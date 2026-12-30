"""Train-only POD bases, held-out projections and per-chunk oracles."""

import json
import os
import csv
import torch
import numpy as np
from pathlib import Path

R = Path(os.environ["AO_ROOT"])
D = R / "experiments/rlinf_operator"
meta = json.load(open(R / "manifests/rlinf_operator_dataset.json"))
idx = torch.tensor([x["split"] == "train" for x in meta["records"]], device="cuda")
st = meta["stats"]["libero_130_no_noops_trajall"]["action"]
lo, hi = [torch.tensor(st[k][:6], device="cuda") for k in ("q01", "q99")]


def read(k):
    h, z = torch.load(D / (k + "_xy.pt"), weights_only=True, map_location="cpu")
    return z.cuda().float().reshape(-1, 8, 7, 256)


def decode(q):
    ids = q.argmax(-1)
    y = -1 + ((255 - ids).clamp(0, 254).float() + 0.5) * 2 / 255
    a = (y[..., :6] + 1) * 0.5 * (hi - lo + 1e-8) + lo
    return y, a, -torch.sign(2 * y[..., 6] - 1)


def distance(p, q):
    h = lambda x: x.clamp_min(1e-30).log()
    kl = lambda a, b: float((a * (h(a) - h(b))).sum(-1).mean())
    m = 0.5 * (p + q)
    y, a, g = decode(p)
    z, b, r = decode(q)
    return dict(
        kl=kl(p, q),
        reverse_kl=kl(q, p),
        js=0.5 * (kl(p, m) + kl(q, m)),
        entropy_source=float(-(p * h(p)).sum(-1).mean()),
        entropy_target=float(-(q * h(q)).sum(-1).mean()),
        agreement=float((p.argmax(-1) == q.argmax(-1)).float().mean()),
        normalized_mae=float((y - z).abs().mean()),
        arm_mae=float((a - b).abs().mean()),
        grip_disagreement=float((r != g).float().mean()),
    )


def gram(x):
    a = x.flatten(2).double()
    return a @ a.transpose(1, 2)


def spectrum(g):
    w, u = torch.linalg.eigh(g)
    w = w.flip(-1).clamp_min(0)
    s = w.sqrt()
    p = s / s.sum(-1, keepdim=True)
    return w, u.flip(-1), (-(p * p.clamp_min(1e-20).log()).sum(-1)).exp()


rows = []
spec = {}
probs = []
for key in ["sft", "grpo"]:
    z = read(key)
    z -= z.mean(-1, keepdim=True)
    truth = z[~idx].softmax(-1)
    probs.append(truth)
    for space in ["logit", "prob"]:
        x = z if space == "logit" else z.softmax(-1)
        train_basis = spectrum(gram(x[idx]).sum(0))[1].float()
        a = x[~idx]
        w, u, rank = spectrum(gram(a))
        spec[key + "_" + space] = dict(
            mean_singular=w.sqrt().mean(0).tolist(),
            effective_rank=float(rank.mean()),
            median_rank=float(rank.median()),
            energy_share=(w / w.sum(-1, keepdim=True)).mean(0).tolist(),
        )
        for kind, b in [("train_pod", train_basis), ("oracle", u.float())]:
            for k in [1, 2, 4, 6, 8]:
                t = b[..., :k]
                rec = (t @ (t.transpose(-1, -2) @ a.flatten(2))).reshape_as(a)
                rel = float((rec - a).norm() / a.norm())
                if space == "logit":
                    q = rec.softmax(-1)
                else:
                    q = rec.clamp_min(1e-12)
                    q /= q.sum(-1, keepdim=True)
                rows.append(
                    dict(
                        model=key,
                        space=space,
                        basis=kind,
                        rank=k,
                        relative_error=rel,
                        prob_rmse=float((q - truth).square().mean().sqrt()),
                        **distance(truth, q),
                    )
                )
spec["sft_to_grpo"] = distance(*probs)
(R / "tables/rlinf_operator_spectra.json").write_text(json.dumps(spec, indent=2))
with (R / "tables/rlinf_operator_reconstruction.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(spec["sft_to_grpo"])
