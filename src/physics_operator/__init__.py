"""Replay Stage 46 models with training-only scales and physical coordinates."""

import numpy as np
import torch
from nor.common.data import PROJECT, require
from nor.evaluation import consistency
from nor.forward_dynamics import rms
from nor.loaders import execution, arrays, weights
from nor.operators.mechanical_causal_operator import Operator, place, factors
from nor.operators.mechanical_causal_operator.physics import simulate

F = "diagnostics/stage46c/confirm/"
C = "checkpoints/stage46c/"


def commands(raw, h):
    age = np.arange(raw.shape[1])[None, :] % h[:, None]
    u = raw.clip(-1, 1)
    return np.concatenate(
        [
            u,
            u * (age == 0)[:, :, None],
            age[:, :, None] * 0.1,
            np.broadcast_to(h[:, None, None] * 0.1, age.shape + (1,)),
        ],
        2,
    )


def fit_scales(z, rows):
    ids = np.array([i for i, r in enumerate(rows) if r["protocol"] == "train"])
    require(len(ids) == 2768, "Expected 2768 v2 training rows")
    x = z["X"][ids]
    return x.mean(0), x.std(0).clip(0.015), rms(z["Y"][ids][z["valid"][ids]])


def osc(x, a, w, scale):
    goal = np.zeros((len(x), 3))
    z = np.zeros((len(x), 23))
    out = []
    for u in a.transpose(1, 0, 2):
        pos = z[:, 14:17] * scale[14:17] / 0.05
        goal = np.where(u[:, 14:15] == 0, pos + u[:, :3], goal)
        z = z + np.c_[z, x, u, goal - pos, np.ones(len(x))] @ w
        out.append(z)
    return np.stack(out, 1) * scale


def predict(net, name, x, u, h, coef, norm, device, osc_w=None):
    phys, mode = name.split("+")
    mu, sd, scale = norm

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    a = commands(u, h)
    xt = (x - mu) / sd
    if phys == "osc":
        base = osc(xt, a, osc_w, scale)
    elif phys == "mech" and mode != "force":
        base = simulate(x, u, h, coef)[0]
    else:
        base = np.zeros((*u.shape[:2], 23))
    z = net(tensor(xt), tensor(a), tensor(x[:, 9:16]))
    args = ()
    if mode in ("velocity", "accel", "force"):
        M, J, b, damp = coef
        args = tuple(map(tensor, (*factors(M, J), J, b, damp)))
    result, _ = place(
        mode, z, tensor(base / scale), tensor(x), tensor(a), args, tensor(scale)
    )
    return result.cpu().numpy() * scale


@torch.no_grad()
def replay(store, device, methods, run=None):
    spec = store.json("manifests/stage46c_confirmation.json")
    for p, h in spec["lock"].items():
        require(store.record(PROJECT + p)[3] == h, "Frozen protocol mismatch: " + p)
    norm = fit_scales(*execution(store, "v2"))
    z, rows = execution(store, "confirmation")
    coef = arrays(store, F + "coeff.npz")
    table = store.rows("tables/stage46c_means.csv")
    ids = np.array([i for i, r in enumerate(rows) if r["protocol"] == "test"])
    require(len(ids) == 180, "Confirmation panel mismatch")
    results = {}
    for method in methods:
        osc_w = (
            arrays(store, "checkpoints/stage46b/osc_full_0.npz")["W"]
            if method.startswith("osc+")
            else None
        )
        tcp = []
        kin = []
        diff = []
        for seed in (42, 43, 44):
            tag = f"{method}_{seed}"
            require(tag in spec["models"], "Unknown frozen model " + tag)
            cfg = arrays(store, C + tag + ".npz")
            for k, v in zip(("mu", "sd", "scale"), norm):
                np.testing.assert_allclose(v, cfg[k], rtol=1e-10, atol=1e-12)
            state = weights(store, C + tag + ".pt")
            phys, mode = method.split("+")
            arch = (
                "mech+causal"
                if mode in ("velocity", "accel", "force")
                else mode if phys == "pure" else method
            )
            net = Operator(arch, state["pod"], state["scale"])
            net.load_state_dict(state)
            net.to(device).eval()
            ref = np.load(store.read(F + "pred/" + tag + ".npy"), allow_pickle=False)
            p = np.zeros_like(ref, dtype=float)
            for n in (40, 80, 160):
                ix = np.where(z["L"] == n)[0]
                c = tuple(coef[k][ix] for k in ("M", "J", "b")) + (coef["damp"],)
                p[ix, :n] = predict(
                    net,
                    method,
                    z["X"][ix],
                    z["U"][ix, :n],
                    z["H"][ix],
                    c,
                    norm,
                    device,
                    osc_w,
                )
            diff.append(float(abs(p - ref).max()))
            np.testing.assert_allclose(p, ref, rtol=1e-4, atol=1e-5)
            if run:
                np.save(run / (tag + ".npy"), p)
            delta = (p[ids, :, 14:17] - z["Y"][ids, :, 14:17]) * z["valid"][
                ids, :, None
            ]
            tcp.extend(np.sqrt((delta**2).sum((1, 2)) / z["L"][ids]) * 1000)
            kin.extend(consistency(z, p[ids], ids))
        row = next(
            r
            for r in table
            if (r["partition"], r["model"], r["group"]) == ("confirm", method, "test")
        )
        metrics = dict(tcp_mm=float(np.mean(tcp)), kin_mrad=float(np.mean(kin)))
        for k, v in metrics.items():
            np.testing.assert_allclose(v, float(row[k]), atol=1e-5, rtol=1e-5)
        results[method] = dict(**metrics, max_abs=max(diff), paths_per_seed=len(rows))
    return results


@torch.no_grad()
def kernel(store, device):
    z, rows = execution(store, "v2")
    mu, sd, scale = fit_scales(z, rows)
    state = weights(store, "checkpoints/stage46b/kernel_full_42.pt")
    op = Operator("kernel", state["pod"], state["scale"])
    op.load_state_dict(state)
    op.to(device).eval()

    def t(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    x = z["X"][:8]
    u = commands(z["U"][:8, :40], z["H"][:8])
    out = op(t((x - mu) / sd), t(u), t(x[:, 9:16])).cpu().numpy() * scale
    ref = np.load(
        store.read("diagnostics/stage46b/pred/kernel_full_42.npy"), allow_pickle=False
    )[:8, :40]
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-5)
    return {"max_abs": float(abs(out - ref).max())}
