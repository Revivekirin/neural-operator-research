import numpy as np
from nor.loaders import arrays, execution
from nor.common.data import require

BLOCKS = [slice(a, b) for a, b in ((0, 7), (7, 14), (14, 17), (17, 20), (20, 23))]


def rms(y):
    return np.concatenate(
        [np.full(k.stop - k.start, np.mean(y[..., k] ** 2) ** 0.5) for k in BLOCKS]
    )


def normalized(store):
    z, rows = execution(store, "v1")
    tr = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])[:96]
    va = np.array([i for i, r in enumerate(rows) if r["split"] == "validation"])
    require(len(tr) == 96 and len(va) == 48, "Unexpected v1 split")
    x, u, y = z["X"], z["U"], z["Y"]
    us = u[tr].std((0, 1)).clip(0.1)
    us[-2:] = 1
    norm = dict(mu=x[tr].mean(0), sd=x[tr].std(0).clip(0.02), us=us, scale=rms(y[tr]))
    return (x - norm["mu"]) / norm["sd"], u / us, y / norm["scale"], norm, tr, va


def classical(store, method="arx"):
    require(method in ("linear", "arx"), "Unsupported recurrence")
    tag = method + "-0-0-96.npz"
    w = arrays(store, "checkpoints/stage45/" + tag)
    x, u, y, norm, _, _ = normalized(store)
    for k in norm:
        np.testing.assert_allclose(norm[k], w[k], rtol=1e-10, atol=1e-12)
    prev = lag = np.zeros((len(x), 23))
    out = []
    for j in range(8):
        features = np.c_[prev, x, u[:, j], np.ones(len(x))]
        if method == "arx":
            features = np.c_[features, lag]
        lag, prev = prev, prev + features @ w["W"]
        out.append(prev)
    pred = np.stack(out, 1) * w["scale"]
    ref = arrays(store, "diagnostics/stage45/pred/" + tag)["pred"]
    np.testing.assert_allclose(pred, ref, atol=1e-7, rtol=0)
    return {
        "method": method,
        "max_abs": float(abs(pred - ref).max()),
        "shape": list(pred.shape),
    }


def train(store, device, run, name, steps):
    import torch
    from nor.operators.execution_dynamics import Dynamics

    require(
        name
        in (
            "causal",
            "deep",
            "qr",
            "pod",
            "gru",
            "ar",
            "full",
            "masked",
            "coord",
            "raw",
            "conditioned",
            "one",
        )
        and steps > 0,
        "Invalid dynamics run",
    )
    x, u, y, norm, tr, va = normalized(store)
    x, u, y = [torch.as_tensor(t, dtype=torch.float32) for t in (x, u, y)]
    pod = torch.linalg.svd(
        y[tr].transpose(1, 2).reshape(-1, 8).double(), full_matrices=False
    ).Vh.T.float()
    net = Dynamics(name, 4, 51, pod).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    x, u, y = (v.to(device) for v in (x, u, y))
    best = float("inf")
    history = []
    for ep in range(1, steps + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        loss = (
            (net(x[tr], u[tr], y[tr] if name == "one" else None) - y[tr])
            .square()
            .mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if ep == 1 or ep % 5 == 0:
            net.eval()
            with torch.no_grad():
                score = (net(x[va], u[va]) - y[va]).square().mean().item()
            history.append([ep, loss.item(), score])
            if score < best:
                best = score
                torch.save(net.state_dict(), run / "dynamics.pt")
    np.savez(run / "normalization.npz", **norm)
    return dict(name=name, validation=history, selected_mse=best)
