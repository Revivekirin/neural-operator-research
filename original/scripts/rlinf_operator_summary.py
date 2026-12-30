"""Every reported episode must have the same post-warmup state and first camera hash across arms."""

from pathlib import Path
import numpy as np
import pandas as pd
import hashlib
import json
import sys

d = Path("experiments/rlinf_operator")
arms = "sft grpo act_direct act_adaptive kd_direct kd_adaptive ce_direct ce_adaptive latent_adaptive".split()


def save(x, name):
    p = Path("tables/rlinf_operator_" + name + ".csv")
    x.to_csv(p.with_suffix(".tmp"), index=False)
    p.with_suffix(".tmp").replace(p)


for bench, split in [("base", "nominal"), ("plus", "ood")]:
    panel = json.load(open("configs/rlinf_operator/" + bench + ".json"))
    rows = []
    for i, r in enumerate(panel):
        post = set()
        first = set()
        for arm in arms:
            path = d / "evaluation" / bench / arm / f"{i:02}.npz"
            if "--partial" in sys.argv and not path.exists():
                continue
            x = np.load(path)
            assert json.loads(str(x["scene"])) == r and str(x["name"]) == arm
            post.add(str(x["post"]))
            first.add(str(x["first"]))
            n = len(x["sent"])
            q = len(x["ms"])
            assert (
                n <= r["horizon"]
                and (x["success"] or n == r["horizon"])
                and len(x["states"]) == n
            )
            assert q == (n + 7) // 8 == len(x["planned"]) == len(x["images"])
            np.testing.assert_array_equal(x["sent"], x["planned"].reshape(-1, 7)[:n])
            assert np.isfinite(x["sent"]).all() and np.isfinite(x["lp"]).all()
            if arm.startswith("act"):
                assert x["tokens"].size == 0
            else:
                tok = x["tokens"].reshape(-1, 8, 7)
                assert (
                    tok.min() >= 31744 and tok.max() <= 31999 and x["lp"].size == q * 56
                )
                st = json.load(open(d / "sft/dataset_statistics.json"))[
                    "libero_130_no_noops_trajall"
                ]["action"]
                lo, hi = [np.array(st[k][:6]) for k in ["q01", "q99"]]
                edges = np.linspace(-1, 1, 256)
                u = ((edges[1:] + edges[:-1]) / 2)[np.clip(31999 - tok, 0, 254)]
                u[:, :, :6] = (u[:, :, :6] + 1) * 0.5 * (hi - lo + 1e-8) + lo
                u[:, :, 6] = -np.sign(2 * u[:, :, 6] - 1)
                np.testing.assert_allclose(u, x["planned"], atol=1e-8)
            rows.append(
                dict(
                    arm=arm,
                    scene=i,
                    suite=r["suite"],
                    category=r["category"],
                    task=r["task"],
                    state=r["state"],
                    instruction=r["instruction"],
                    horizon=r["horizon"],
                    success=int(x["success"]),
                    steps=n,
                    backbone_calls=q,
                    mean_ms=x["ms"].mean(),
                    seconds=float(x["seconds"]),
                    initial=r["hash"],
                    post=str(x["post"]),
                    first=str(x["first"]),
                    path=str(path),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        assert len(post) <= 1 and len(first) <= 1, (i, r["category"], post, first)
    if not rows:
        continue
    f = pd.DataFrame(rows)
    print(
        split,
        f.groupby("arm").agg(
            {"success": ["sum", "size"], "steps": "sum", "backbone_calls": "sum"}
        ),
    )
    if "--partial" in sys.argv:
        continue
    assert len(f) == len(panel) * len(arms)
    save(f, split)
    pairs = []
    pivot = f.pivot(index="scene", columns="arm", values="success")
    for lhs, rhs in [
        ("grpo", "sft"),
        ("act_adaptive", "sft"),
        ("act_adaptive", "grpo"),
        ("act_adaptive", "act_direct"),
        ("ce_adaptive", "ce_direct"),
        ("kd_adaptive", "kd_direct"),
        ("ce_adaptive", "kd_adaptive"),
        ("ce_direct", "kd_direct"),
        ("ce_adaptive", "act_adaptive"),
        ("latent_adaptive", "ce_adaptive"),
        ("latent_adaptive", "sft"),
    ]:
        delta = (pivot[lhs] - pivot[rhs]).to_numpy()
        low, high = np.quantile(
            np.random.default_rng(42).choice(delta, (20000, len(delta))).mean(1),
            [0.025, 0.975],
        )
        pairs.append(
            dict(
                lhs=lhs,
                rhs=rhs,
                n=len(delta),
                wins=(delta > 0).sum(),
                losses=(delta < 0).sum(),
                ties=(delta == 0).sum(),
                difference=delta.mean(),
                bootstrap_low=low,
                bootstrap_high=high,
            )
        )
    save(pd.DataFrame(pairs), split + "_paired")
